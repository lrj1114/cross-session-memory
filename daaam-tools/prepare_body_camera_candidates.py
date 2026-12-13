"""Explicitly calibrated measured-body camera candidates; no planar-ground or endpoint prior."""
from pathlib import Path
import csv,json,numpy as np
from scipy.spatial.transform import Rotation,Slerp
import argparse
p=argparse.ArgumentParser(description="Reconstruct camera poses from measured body poses without ground correction")
p.add_argument('--source',type=Path,required=True);p.add_argument('--rgbd',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
args=p.parse_args();source=args.source;rgbd=args.rgbd;out=args.output;out.mkdir(parents=True,exist_ok=True)
r=list(csv.DictReader((source/'lidar/trajectory.csv').open())); assert r and all(x['pose_valid'].lower()=='true' for x in r), 'Invalid body trajectory'; t=np.array([float(x['pose_host_time_s']) for x in r]); xyz=np.array([[float(x[k]) for k in ['x','y','z']] for x in r]); q=np.array([[float(x[k]) for k in ['qx','qy','qz','qw']] for x in r]); keep=np.r_[True,np.diff(t)>1e-6]; t,xyz,q=t[keep],xyz[keep],q[keep]; interp=Slerp(t,Rotation.from_quat(q))
a=json.loads(args.calibration.read_text()); ts=np.array(json.loads((rgbd/'timestamps.json').read_text()))
for name,c in [('body-motion',a['motion_candidate']),('body-geometry',a)]:
 assert c is not None and c.get('eligible',c.get('sensor_consistency_gate_passed',False)), 'Calibration gate failed'
 lag=c['time_offset_s']; ids=np.flatnonzero((ts+lag>=t[0])&(ts+lag<=t[-1])); ct=ts[ids]+lag; P=np.repeat(np.eye(4)[None],len(ids),axis=0); P[:,:3,:3]=interp(ct).as_matrix()
 for k in range(3): P[:,k,3]=np.interp(ct,t,xyz[:,k])
 P=P@np.array(c['T_body_camera']); dest=out/name; dest.mkdir(exist_ok=False); (dest/'pose').mkdir()
 for part,ext in [('rgb','png'),('depth','npy')]:
  (dest/part).mkdir()
  for j,i in enumerate(ids): (dest/part/f'{j:06d}.{ext}').symlink_to((rgbd/part/f'{i:06d}.{ext}').resolve())
 (dest/'camera_info.json').symlink_to((rgbd/'camera_info.json').resolve()); (dest/'timestamps.json').write_text(json.dumps(ts[ids].tolist())); np.savetxt(dest/'pose/poses.txt',P.reshape(-1,16))
 (dest/'manifest.json').write_text(json.dumps({'frames':len(ids),'nominal_fps':float(1/np.median(np.diff(ts[ids]))),'source':str(source),'time_offset_s':lag,'calibration':name,'ground_constraint':False,'source_frame_indices':ids.tolist()},indent=2))
 print(name,'gap',np.linalg.norm(P[-1,:3,3]-P[0,:3,3]),'height',np.ptp(P[:,2,3]))
