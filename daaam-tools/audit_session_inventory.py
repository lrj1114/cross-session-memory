"""Audit recording metadata, all trajectory rows, and sampled NPZ clouds."""
import json,csv
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031')
inv=json.loads((R/'remote-inventory.json').read_text());reports=[]
for item in inv['sessions']:
 if not item['session'][:8].isdigit():continue
 d=R/'inventory'/item['session'];out=dict(session=item['session'],lidar_frames=item.get('lidar_frames',0),lidar_bytes=item.get('lidar_frame_bytes',0),bag_bytes=next((x['size'] for x in item['files'] if x['path']=='realsense.bag'),0))
 for k,f in [('lidar_metadata','lidar/metadata.json'),('camera_metadata','realsense.metadata.json')]:
  if (d/f).exists():out[k]=json.loads((d/f).read_text())
 p=d/'lidar/trajectory.csv'
 if p.exists():
  rows=list(csv.DictReader(p.open()));valid=[r for r in rows if r.get('pose_valid','').lower()=='true']
  out['trajectory_rows']=len(rows);out['valid_pose_rows']=len(valid)
  if valid:
   xyz=np.array([[float(r[k]) for k in ['x','y','z']] for r in valid]);q=np.array([[float(r[k]) for k in ['qx','qy','qz','qw']] for r in valid]);t=np.array([float(r['pose_host_time_s']) for r in valid]);dt=np.diff(t);step=np.linalg.norm(np.diff(xyz,axis=0),axis=1);age=np.array([float(r.get('pose_age_s','nan')) for r in valid]);rot=Rotation.from_quat(q);angle=np.linalg.norm((rot[:-1].inv()*rot[1:]).as_rotvec(),axis=1)
   out['trajectory']=dict(finite=bool(np.isfinite(xyz).all() and np.isfinite(q).all()),duration_s=float(t[-1]-t[0]),start_time_s=float(t[0]),end_time_s=float(t[-1]),endpoint_distance_m=float(np.linalg.norm(xyz[-1]-xyz[0])),path_length_m=float(step.sum()),xyz_min=xyz.min(0).tolist(),xyz_max=xyz.max(0).tolist(),z_range_m=float(np.ptp(xyz[:,2])),z_p95_range_m=float(np.percentile(xyz[:,2],97.5)-np.percentile(xyz[:,2],2.5)),step_max_m=float(step.max()),speed_p99_mps=float(np.percentile(step[dt>0]/dt[dt>0],99)),speed_max_mps=float(np.max(step[dt>0]/dt[dt>0])),nonincreasing_pose_times=int((dt<=0).sum()),quaternion_norm_max_error=float(np.abs(np.linalg.norm(q,axis=1)-1).max()),rotation_step_p99_deg=float(np.percentile(angle,99)*180/np.pi),pose_age_p95_s=float(np.nanpercentile(age,95)),pose_frame_ids=sorted({r['odom_frame_id'] for r in valid}),child_frame_ids=sorted({r['child_frame_id'] for r in valid}))
 samples=[]
 for p in sorted((d/'lidar/frames').glob('*.npz')):
  try:
   z=np.load(p,allow_pickle=False);pts=z['points'];finite=np.isfinite(pts).all(1);pp=pts[finite]
   samples.append(dict(file=p.name,points=len(pts),finite_fraction=float(finite.mean()),unique_fraction=float(len(np.unique(pp,axis=0))/max(1,len(pp))),xyz_p05=np.percentile(pp,5,axis=0).tolist(),xyz_p95=np.percentile(pp,95,axis=0).tolist(),frame_id=str(z['frame_id'][0]) if 'frame_id' in z else None,pose_position=z['pose_position'].tolist() if 'pose_position' in z else None))
  except Exception as e:samples.append(dict(file=p.name,error=str(e)))
 out['cloud_samples']=samples
 warnings=[]
 tr=out.get('trajectory',{})
 if out.get('valid_pose_rows',0)!=out.get('trajectory_rows',0):warnings.append('missing_pose_rows')
 if tr.get('speed_max_mps',0)>5:warnings.append('pose_speed_jump_over_5mps')
 if tr.get('z_range_m',0)>3:warnings.append('large_height_range_over_3m')
 if any(x.get('finite_fraction',0)<.99 or x.get('points',0)<100 for x in samples):warnings.append('invalid_or_sparse_sample')
 out['automatic_warnings']=warnings;out['assessment']='requires geometric registration validation' if not warnings else 'needs investigation; not automatically broken'
 reports.append(out)
(R/'session-audit.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))
with (R/'session-audit.csv').open('w') as f:
 writer=csv.writer(f);writer.writerow(['session','lidar_frames','valid_pose_rows','z_range_m','endpoint_m','max_speed_mps','warnings'])
 for x in reports:
  t=x.get('trajectory',{});row=[x['session'],x['lidar_frames'],x.get('valid_pose_rows'),t.get('z_range_m'),t.get('endpoint_distance_m'),t.get('speed_max_mps'),';'.join(x['automatic_warnings'])];writer.writerow(row);print(row)
