"""Build a LiDAR reference and validate a flat-ground drift correction on held-out scans.
The user's flat-ground prior is explicit. Object heights are preserved, not clamped.
"""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('--session',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--fit-stride',type=int,default=5);p.add_argument('--map-stride',type=int,default=4);args=p.parse_args();args.output.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(2411)
def fit_ground(points,body):
 delta=points-body;mask=(np.linalg.norm(delta[:,:2],axis=1)<5)&(delta[:,2]<-.55)&(delta[:,2]>-2.2);P=points[mask].astype(float)
 if len(P)<100:return None
 S=P[rng.choice(len(P),min(800,len(P)),replace=False)];idx=rng.integers(0,len(S),(128,3));v=S[idx];n=np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0]);norm=np.linalg.norm(n,axis=1);ok=norm>1e-6;n[ok]/=norm[ok,None];n[n[:,2]<0]*=-1;ok&=n[:,2]>.94
 n=n[ok];v=v[ok]
 if not len(n):return None
 d=-np.einsum('ij,ij->i',n,v[:,0]);dist=np.abs(S@n.T+d);score=(dist<.06).sum(0);best=int(score.argmax());inliers=np.abs(P@n[best]+d[best])<.06
 if inliers.sum()<100 or inliers.mean()<.35:return None
 for _ in range(3):
  pts=P[inliers];center=pts.mean(0);_,_,vh=np.linalg.svd(pts-center,full_matrices=False);normal=vh[-1];normal*=np.sign(normal[2]);offset=-normal@center;inliers=np.abs(P@normal+offset)<.06
 height=float(normal@body+offset)
 if not .6<height<1.9 or normal[2]<.94:return None
 return dict(normal=normal,offset=float(offset),body_height_m=height,inliers=int(inliers.sum()),fraction=float(inliers.mean()),residual_p95_m=float(np.percentile(np.abs(P[inliers]@normal+offset),95)))
def voxel(points,size=.12):
 g=np.floor(points/size).astype(np.int64);g-=g.min(0);span=g.max(0)+1;key=(g[:,0]*span[1]+g[:,1])*span[2]+g[:,2];unique,inv=np.unique(key,return_inverse=True);counts=np.bincount(inv)
 return np.column_stack([np.bincount(inv,weights=points[:,k])/counts for k in range(3)]).astype(np.float32)
rows=list(csv.DictReader((args.session/'lidar/trajectory.csv').open()));t=np.array([float(r['pose_host_time_s']) for r in rows]);b=np.array([[float(r[k]) for k in ['x','y','z']] for r in rows]);fits=[]
for i in range(0,len(rows),args.fit_stride):
 P=np.load(args.session/'lidar/frames'/rows[i]['frame_file'])['points'];f=fit_ground(P,b[i])
 if f:fits.append(dict(index=i,time=t[i],**f))
 if i%500==0:print('Ground fit',i,'/',len(rows),'accepted',len(fits),flush=True)
if len(fits)<len(rows)/args.fit_stride*.5:raise RuntimeError('Insufficient ground support; do not flatten this sequence')
ft=np.array([f['time'] for f in fits]);normal=np.array([f['normal'] for f in fits]);height=np.array([f['body_height_m'] for f in fits]);offset=np.array([f['offset'] for f in fits])
# Smooth only measured local ground orientation and height; retain actual camera/body motion.
for k in range(3):normal[:,k]=gaussian_filter1d(normal[:,k],2)
normal/=np.linalg.norm(normal,axis=1,keepdims=True)
floor_under_body=np.array([-f['offset']/f['normal'][2]-(f['normal'][0]*b[f['index'],0]+f['normal'][1]*b[f['index'],1])/f['normal'][2] for f in fits]);floor_under_body=gaussian_filter1d(floor_under_body,2)
full_normal=np.column_stack([np.interp(t,ft,normal[:,k]) for k in range(3)]);full_normal/=np.linalg.norm(full_normal,axis=1,keepdims=True);full_floor=np.interp(t,ft,floor_under_body)
axis=np.cross(full_normal,np.array([0.,0.,1.]));angle=np.arctan2(np.linalg.norm(axis,axis=1),full_normal[:,2]);axis/=np.maximum(np.linalg.norm(axis,axis=1,keepdims=True),1e-12);level=Rotation.from_rotvec(axis*angle[:,None]).as_matrix();C=np.repeat(np.eye(4)[None],len(rows),axis=0);C[:,:3,:3]=level;target=b.copy();target[:,2]=(b[:,2]-full_floor)*full_normal[:,2];C[:,:3,3]=target-np.einsum('nij,nj->ni',level,b)
validation=[];cloud=[]
for i in range(0,len(rows),args.map_stride):
 P=np.load(args.session/'lidar/frames'/rows[i]['frame_file'])['points'].astype(float);delta=P-b[i];mask=(np.linalg.norm(delta,axis=1)<18)&(np.linalg.norm(delta,axis=1)>.6);P=P[mask];corrected=P@C[i,:3,:3].T+C[i,:3,3];cloud.append(corrected.astype(np.float32))
 if i%args.fit_stride!=0 and i%40==4:
  f=fit_ground(P,b[i])
  if f:
   foot=np.array([b[i,0],b[i,1],-(f['normal'][0]*b[i,0]+f['normal'][1]*b[i,1]+f['offset'])/f['normal'][2]])
   new=foot@C[i,:3,:3].T+C[i,:3,3];validation.append(dict(index=i,ground_z_before_m=float(foot[2]),ground_z_after_m=float(new[2])))
 if i%800==0:print('Map',i,'/',len(rows),flush=True)
P=voxel(np.concatenate(cloud));np.savez_compressed(args.output/'ground-reference.npz',timestamps=t,body_positions=b,ground_corrections=C,ground_normals=full_normal,ground_z_under_body=full_floor,cloud=P)
report=dict(session=args.session.name,source_frame='odom; stored clouds already in world coordinates, not raw sensor points',assumption='Walking surface is approximately planar as stated by user; local measured planes remove drift. Curbs/stairs would require separate treatment.',trajectory_frames=len(rows),ground_fit_samples=len(fits),ground_attempted_samples=len(range(0,len(rows),args.fit_stride)),ground_reference_z_span_m=float(np.ptp(full_floor)),corrected_body_z_span_m=float(np.ptp(target[:,2])),reference_map_points=len(P),heldout_samples=len(validation),heldout_ground_z_before_span_m=float(np.ptp([v['ground_z_before_m'] for v in validation])),heldout_ground_abs_z_after_p95_m=float(np.percentile(np.abs([v['ground_z_after_m'] for v in validation]),95)),heldout_ground_abs_z_after_median_m=float(np.median(np.abs([v['ground_z_after_m'] for v in validation]))),heldout=validation,limitations=['Floor correction is a measured ground prior, not independent pose ground truth','Horizontal odometry drift remains before multi-session registration'])
(args.output/'ground-report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='heldout'},indent=2),flush=True)
