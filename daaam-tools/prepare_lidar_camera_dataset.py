"""Reuse RGB-D while deriving camera poses from body odometry, estimated extrinsics and measured floor."""
import argparse,csv,json,shutil
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
p=argparse.ArgumentParser();p.add_argument('--session',required=True);p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--calibration',type=Path);args=p.parse_args()
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');s=Path('/home/jialianzheng/demo-l3')/args.session;rows=list(csv.DictReader((s/'lidar/trajectory.csv').open()));bt=np.array([float(x['pose_host_time_s']) for x in rows]);bxyz=np.array([[float(x[k]) for k in ['x','y','z']] for x in rows]);q=np.array([[float(x[k]) for k in ['qx','qy','qz','qw']] for x in rows]);good=np.r_[True,np.diff(bt)>1e-6]
calibration_path=args.calibration or R/'calibration/handeye-report.json';cal=json.loads(calibration_path.read_text());X=np.array(cal['T_body_camera']);lag=cal['time_offset_s'];gt=np.load(R/'lidar-reference'/args.session/'ground-reference.npz');C=gt['ground_corrections'];times=np.array(json.loads((args.base/'timestamps.json').read_text()));bodytimes=times+lag;indices=np.where((bodytimes>=bt[0])&(bodytimes<=bt[-1]))[0];tt=bodytimes[indices]
B=np.repeat(np.eye(4)[None],len(tt),axis=0);B[:,:3,:3]=Slerp(bt[good],Rotation.from_quat(q[good]))(tt).as_matrix()
for k in range(3):B[:,k,3]=np.interp(tt,bt,bxyz[:,k])
L=np.repeat(np.eye(4)[None],len(tt),axis=0);L[:,:3,:3]=Slerp(bt[good],Rotation.from_matrix(C[good,:3,:3]))(tt).as_matrix()
for k in range(3):L[:,k,3]=np.interp(tt,bt,C[:,k,3])
reg=json.loads((R/'session-registration.json').read_text());T=np.array(next(x['T_reference_session'] for x in reg['sessions'] if x['session']==args.session));poses=T@L@B@X;uncorrected=T@B@X
args.output.mkdir(parents=True,exist_ok=False)
for part in ['rgb','depth','pose']:(args.output/part).mkdir()
for j,i in enumerate(indices):
 for part,ext in [('rgb','png'),('depth','npy')]:(args.output/part/f'{j:06d}.{ext}').symlink_to((args.base/part/f'{i:06d}.{ext}').resolve())
shutil.copy2(args.base/'camera_info.json',args.output/'camera_info.json');(args.output/'timestamps.json').write_text(json.dumps(times[indices].tolist()));np.savetxt(args.output/'pose/poses.txt',poses.reshape(-1,16))
manifest=dict(session_id=args.session,source=str(s),rgbd_source=str(args.base),frames=len(indices),excluded_no_body_time_support=len(times)-len(indices),timestamp_start_s=float(times[indices[0]]),timestamp_end_s=float(times[indices[-1]]),duration_s=float(np.ptp(times[indices])),nominal_fps=1/float(np.median(np.diff(times[indices]))),depth_units='metres',uses_lidar=True,uses_body_trajectory=True,pose_source='Saved FastLIO body odometry + motion-estimated camera extrinsic + independently checked local floor correction + rigid multi-session ICP',pose_limitations='Estimated calibration, flat-ground prior and map registration are not surveyed ground truth; camera is not equated with body',calibration=str(calibration_path),ground_reference=str(R/'lidar-reference'/args.session/'ground-report.json'),session_registration=str(R/'session-registration.json'),camera_body_time_offset_s=lag,camera_z_before_floor_span_m=float(np.ptp(uncorrected[:,2,3])),camera_z_after_floor_span_m=float(np.ptp(poses[:,2,3])),camera_height_median_m=float(np.median(poses[:,2,3])),camera_height_p05_p95_m=np.percentile(poses[:,2,3],[5,95]).tolist(),camera_endpoint_distance_m=float(np.linalg.norm(poses[-1,:3,3]-poses[0,:3,3])),loops_used=0,loop_constraints_used=0)
(args.output/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
