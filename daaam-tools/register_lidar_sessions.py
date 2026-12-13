"""Rigid SE(2) registration of ground-referenced LiDAR maps, preserving measured heights."""
import csv,json,time
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
ROOT=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');names=['20260827_151638','20260911_151539','20260914_111154'];rng=np.random.default_rng(32)
def voxel(P,size):
 g=np.floor(P/size).astype(np.int64);g-=g.min(0);s=g.max(0)+1;k=(g[:,0]*s[1]+g[:,1])*s[2]+g[:,2];_,i=np.unique(k,return_index=True);return P[i]
def yaw_matrix(a):return np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
def align2(A,B):
 ca=A.mean(0);cb=B.mean(0);u,_,vt=np.linalg.svd((A-ca).T@(B-cb));Q=vt.T@u.T
 if np.linalg.det(Q)<0:vt[-1]*=-1;Q=vt.T@u.T
 return Q,cb-Q@ca
def icp(src,target,tree,R,t,iterations=30,gate=2.):
 for _ in range(iterations):
  P=src@R.T+t;dist,idx=tree.query(P,workers=2);keep=dist<min(gate,np.percentile(dist,75))
  if keep.sum()<100:return R,t,0
  dR,dt=align2(P[keep],target[idx[keep]]);R=dR@R;t=dR@t+dt
  R=yaw_matrix(np.arctan2(R[1,0],R[0,0]))
  if np.linalg.norm(dt)<1e-4 and abs(np.arctan2(dR[1,0],dR[0,0]))<1e-5:break
 D,_=tree.query(src@R.T+t,workers=2);score=float(np.mean(D<.30));return R,t,score
maps={n:np.load(ROOT/'lidar-reference'/n/'ground-reference.npz')['cloud'] for n in names}
def features(P,size=.35):return voxel(P[(P[:,2]>.35)&(P[:,2]<3.5)],size)
base=names[0];target=features(maps[base]);target2=voxel(np.column_stack([target[:,:2],np.zeros(len(target))]),.35)[:,:2];tree2=cKDTree(target2);tree3=cKDTree(features(maps[base],.15));reports=[]
def initial(name):
 rows=list(csv.DictReader(open('/home/jialianzheng/demo-l3/'+name+'/lidar/trajectory.csv')));r=rows[0];R=Rotation.from_quat([float(r[k]) for k in ['qx','qy','qz','qw']]).as_matrix();return np.arctan2(R[1,0],R[0,0]),np.array([float(r['x']),float(r['y'])])
ba,bp=initial(base)
for name in names:
 if name==base:report=dict(session=name,T_reference_session=np.eye(4).tolist(),registration='reference identity')
 else:
  src=features(maps[name]);src2=voxel(np.column_stack([src[:,:2],np.zeros(len(src))]),.35)[:,:2]
  if len(src2)>22000:src2=src2[rng.choice(len(src2),22000,replace=False)]
  sa,sp=initial(name);candidates=[]
  for offset in [0,-10,10,-30,30,90,180,270]:
   a=ba-sa+np.deg2rad(offset);R=yaw_matrix(a);t=bp-R@sp;R,t,score=icp(src2,target2,tree2,R,t)
   candidates.append((score,R,t,offset));print(name,'candidate',offset,'score',score,'translation',t,flush=True)
  score,R,t,_=max(candidates,key=lambda x:x[0]);fine=features(maps[name],.18)
  if len(fine)>45000:fine=fine[rng.choice(len(fine),45000,replace=False)]
  targ=features(maps[base],.15);tree=cKDTree(targ)
  for _ in range(35):
   moved=fine.copy();moved[:,:2]=fine[:,:2]@R.T+t;dist,idx=tree.query(moved,workers=2);keep=dist<min(.8,np.percentile(dist,70));dR,dt=align2(moved[keep,:2],targ[idx[keep],:2]);R=dR@R;t=dR@t+dt
  R=yaw_matrix(np.arctan2(R[1,0],R[0,0]))
  T=np.eye(4);T[:2,:2]=R;T[:2,3]=t
  held=features(maps[name],.12)[::7].copy();held[:,:2]=held[:,:2]@R.T+t;dist,_=tree.query(held,workers=2)
  report=dict(session=name,T_reference_session=T.tolist(),registration='rigid yaw + XY only, no scale or vertical warping; coarse multi-start then trimmed ICP',coarse_score=score,heldout_median_nn_m=float(np.median(dist)),heldout_p90_nn_m=float(np.percentile(dist,90)),heldout_fraction_within_30cm=float(np.mean(dist<.3)),initial_yaw_difference_deg=float(np.degrees(ba-sa)),estimated_yaw_deg=float(np.degrees(np.arctan2(R[1,0],R[0,0]))),translation_xy_m=t.tolist(),candidate_scores=[dict(initial_offset_deg=x[3],score=x[0]) for x in candidates])
 reports.append(report)
 (ROOT/'session-registration.json').write_text(json.dumps(dict(reference_session=base,sessions=reports,limitations=['No surveyed registration ground truth','Static map overlap supports alignment but changed or occluded objects may differ']),indent=2))
 print(json.dumps(report,indent=2),flush=True)
