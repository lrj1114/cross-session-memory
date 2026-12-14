"""Independent depth-to-LiDAR nearest-surface check for estimated camera extrinsics."""
import csv,json,argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation,Slerp
p=argparse.ArgumentParser();p.add_argument('--session',default='20260827_151638');p.add_argument('--data',type=Path,default=Path('/home/jialianzheng/daaam-runtime/full-recording-20261029/data'));args=p.parse_args()
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');source=Path('/home/jialianzheng/demo-l3')/args.session;data=args.data
rows=list(csv.DictReader((source/'lidar/trajectory.csv').open()));t=np.array([float(x['pose_host_time_s']) for x in rows]);xyz=np.array([[float(x[k]) for k in ['x','y','z']] for x in rows]);q=np.array([[float(x[k]) for k in ['qx','qy','qz','qw']] for x in rows]);keep=np.r_[True,np.diff(t)>1e-6];inter=Slerp(t[keep],Rotation.from_quat(q[keep]));cal=json.loads((R/'calibration/handeye-report.json').read_text());X=np.array(cal['T_body_camera']);lag=cal['time_offset_s'];ts=np.array(json.loads((data/'timestamps.json').read_text()));camera=json.loads((data/'camera_info.json').read_text());K=np.array(camera['intrinsics']);reports=[]
eligible=np.where((ts+lag>=t[0])&(ts+lag<=t[-1]))[0]
for idx in np.unique(np.linspace(eligible[0],eligible[-1],min(32,len(eligible)),dtype=int)):
 now=ts[idx]+lag;near=int(np.argmin(np.abs(t-now)));cloud=[]
 for k in range(max(0,near-2),min(len(rows),near+3)):
  cloud.append(np.load(source/'lidar/frames'/rows[k]['frame_file'])['points'])
 cloud=np.concatenate(cloud);tree=cKDTree(cloud)
 depth=np.load(data/'depth'/f'{idx:06d}.npy')[::12,::12];vv,uu=np.mgrid[0:camera['height']:12,0:camera['width']:12];mask=(depth>.5)&(depth<7);z=depth[mask];pts=np.column_stack(((uu[mask]-K[0,2])/K[0,0]*z,(vv[mask]-K[1,2])/K[1,1]*z,z))
 T=np.eye(4);T[:3,:3]=inter([now]).as_matrix()[0];T[:3,3]=[np.interp(now,t,xyz[:,k]) for k in range(3)]
 stats={}
 for label,E in [('estimated_extrinsic',X),('camera_equals_body',np.eye(4))]:
  pred=T@E;world=pts@pred[:3,:3].T+pred[:3,3];d,_=tree.query(world,workers=2)
  stats[label]=dict(median_nn_m=float(np.median(d)),p90_nn_m=float(np.percentile(d,90)),fraction_within_20cm=float(np.mean(d<.2)))
 reports.append(dict(frame=int(idx),timestamp=float(ts[idx]),**stats))
 print(idx,stats['estimated_extrinsic'],flush=True)
summary={label:dict(median_of_frame_medians_m=float(np.median([x[label]['median_nn_m'] for x in reports])),median_fraction_within_20cm=float(np.median([x[label]['fraction_within_20cm'] for x in reports]))) for label in ['estimated_extrinsic','camera_equals_body']}
report=dict(summary=summary,frames=reports,metric='Nearest neighbor distance depth points to nearby LiDAR scans; not ground-truth calibration accuracy',independent_of_vo_fit=True)
output=R/'calibration'/('depth-lidar-validation.json' if args.session=='20260827_151638' else 'depth-lidar-validation-'+args.session+'.json')
output.write_text(json.dumps(report,indent=2));print(json.dumps(summary,indent=2))
