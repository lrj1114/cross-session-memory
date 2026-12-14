"""Private RGB-D motion, depth and blocked hand-eye checks. Never edits inputs."""
import json,csv,time,sys
from pathlib import Path
import cv2,numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scipy.optimize import least_squares
from rgbd_vo import estimate
import pyrealsense2 as rs
ROOT=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031')
OUT=Path('/home/jialianzheng/daaam-runtime/geometry-improvement-20261105');OUT.mkdir(exist_ok=True)
SESSIONS=['20260827_151638','20260911_151539','20260914_111154']
cv2.setNumThreads(4);cv2.setRNGSeed(17)

def load(sid):
 d=ROOT/'datasets'/sid;meta=json.loads((d/'camera_info.json').read_text());K=np.array(meta['intrinsics']);scale=min(1,640/meta['width']);w=round(meta['width']*scale);h=round(meta['height']*scale);K[:2]*=scale;K[0,2]+=(scale-1)/2;K[1,2]+=(scale-1)/2
 intr=rs.intrinsics();intr.width=w;intr.height=h;intr.fx=K[0,0];intr.fy=K[1,1];intr.ppx=K[0,2];intr.ppy=K[1,2];intr.model=rs.distortion.none;intr.coeffs=[0]*5
 return d,K,intr,np.array(json.loads((d/'timestamps.json').read_text())),np.loadtxt(d/'pose/poses.txt').reshape(-1,4,4)

def image(d,i,w=640):
 rgb=cv2.imread(str(d/'rgb'/f'{i:06d}.png'));dep=np.load(d/'depth'/f'{i:06d}.npy');assert rgb.shape[:2]==dep.shape
 if rgb.shape[1]>w:
  size=(w,round(rgb.shape[0]*w/rgb.shape[1]));rgb=cv2.resize(rgb,size,interpolation=cv2.INTER_AREA);dep=cv2.resize(dep,size,interpolation=cv2.INTER_NEAREST)
 return rgb,dep

def body_interp(sid):
 rows=list(csv.DictReader((Path('/home/jialianzheng/demo-l3')/sid/'lidar/trajectory.csv').open()));bt=np.array([float(r['pose_host_time_s']) for r in rows]);xyz=np.array([[float(r[k]) for k in ['x','y','z']] for r in rows]);q=np.array([[float(r[k]) for k in ['qx','qy','qz','qw']] for r in rows]);keep=np.r_[True,np.diff(bt)>1e-6];inter=Slerp(bt[keep],Rotation.from_quat(q[keep]))
 def body(t):
  t=np.atleast_1d(t);T=np.repeat(np.eye(4)[None],len(t),axis=0);T[:,:3,:3]=inter(t).as_matrix()
  for k in range(3):T[:,k,3]=np.interp(t,bt,xyz[:,k])
  return T
 return body,bt,rows

def proj_stats(d,K,T):
 v,u=np.mgrid[0:d.shape[0]:4,0:d.shape[1]:4];z=d[::4,::4];mask=np.isfinite(z)&(z>.3)&(z<8);z=z[mask];P=np.column_stack(((u[mask]-K[0,2])*z/K[0,0],(v[mask]-K[1,2])*z/K[1,1],z));return P@T[:3,:3].T+T[:3,3]

def run():
 base=json.loads((ROOT/'calibration/handeye-report.json').read_text());X0=np.array(base['T_body_camera']);reports={};start=time.monotonic()
 for sid in SESSIONS:
  d,K,intr,ts,poses=load(sid);body,bt,rows=body_interp(sid);ids=np.unique(np.linspace(10,len(ts)-20,90,dtype=int));motions=[];depthrows=[]
  # Whole separated motion intervals; no endpoint of a fit interval crosses holdout blocks.
  for n,i in enumerate(ids):
   j=i+5;a,da=image(d,i);b,db=image(d,j);z=da[np.isfinite(da)&(da>0)];depthrows.append(dict(frame=int(i),nonzero_fraction=float(np.mean(da>0)),usable_025_8_fraction=float(np.mean((da>=.25)&(da<=8))),within_4m_fraction=float(np.mean((da>=.25)&(da<=4))),p50_valid_depth_m=float(np.median(z)) if len(z) else None))
   if ts[i]-.4<bt[0] or ts[j]+.4>bt[-1]:continue
   try:
    delta,stats=estimate(cv2.cvtColor(a,cv2.COLOR_BGR2GRAY),cv2.cvtColor(b,cv2.COLOR_BGR2GRAY),da,intr,float(ts[j]-ts[i]));B=np.linalg.inv(delta);part='holdout' if n%4==3 else 'train';motions.append(dict(i=int(i),j=int(j),t0=float(ts[i]),t1=float(ts[j]),B=B.tolist(),partition=part,**stats))
   except RuntimeError:pass
   if n%20==0:print(sid,'motion',n,'accepted',len(motions),flush=True)
  (OUT/(sid+'-motions.json')).write_text(json.dumps(motions,indent=2));B=np.array([m['B'] for m in motions]);t0=np.array([m['t0'] for m in motions]);t1=np.array([m['t1'] for m in motions]);train=np.array([m['partition']=='train' for m in motions]);bvec=Rotation.from_matrix(B[:,:3,:3]).as_rotvec();scan=[]
  for lag in np.arange(-.3,.301,.02):
   A=np.linalg.inv(body(t0+lag))@body(t1+lag);avec=Rotation.from_matrix(A[:,:3,:3]).as_rotvec();valid=train&(np.linalg.norm(avec,axis=1)>.01)&(np.linalg.norm(bvec,axis=1)>.01)
   if valid.sum()<8:continue
   weights=np.ones(len(B))
   for _ in range(5):
    rot,_=Rotation.align_vectors(avec[valid],bvec[valid],weights=weights[valid]);err=np.linalg.norm(avec-rot.apply(bvec),axis=1);weights=np.minimum(1,.025/np.maximum(err,1e-9))
   scan.append(dict(offset_s=float(lag),score=float(np.mean(np.minimum(err[valid],.08)**2)),rotation=rot.as_matrix().tolist()))
  if not scan:reports[sid]={'calibration_rejected':'insufficient_rotational_excitation','depth':depthrows};continue
  best=min(scan,key=lambda x:x['score']);lag=best['offset_s'];rot=np.array(best['rotation']);A=np.linalg.inv(body(t0+lag))@body(t1+lag);M=A[:,:3,:3]-np.eye(3);rhs=B[:,:3,3]@rot.T-A[:,:3,3]
  fit=least_squares(lambda v:(np.einsum('nij,j->ni',M[train],v)-rhs[train]).ravel(),X0[:3,3],loss='soft_l1',f_scale=.03);X=np.eye(4);X[:3,:3]=rot;X[:3,3]=fit.x;sing=np.linalg.svd(M[train].reshape(-1,3),compute_uv=False)
  def residual(E,dt):
   AA=np.linalg.inv(body(t0+dt))@body(t1+dt);L=AA@E;RR=E@B;re=np.degrees(Rotation.from_matrix(L[:,:3,:3]@RR[:,:3,:3].transpose(0,2,1)).magnitude());te=np.linalg.norm(L[:,:3,3]-RR[:,:3,3],axis=1)
   return {p:dict(n=int(mask.sum()),rotation_median_deg=float(np.median(re[mask])),translation_median_m=float(np.median(te[mask])),translation_p95_m=float(np.percentile(te[mask],95))) for p,mask in [('train',train),('holdout',~train)]}
  before=residual(X0,.1);after=residual(X,lag);atbound=abs(lag)>.29;gate=not atbound and np.linalg.norm(X[:3,3])<.5 and after['holdout']['rotation_median_deg']<before['holdout']['rotation_median_deg'] and after['holdout']['translation_median_m']<=before['holdout']['translation_median_m']*1.03
  reports[sid]=dict(motion_pairs=len(motions),depth=depthrows,baseline=before,candidate=after,candidate_offset_s=lag,T_body_camera_candidate=X.tolist(),translation_condition_number=float(sing[0]/max(sing[-1],1e-12)),translation_norm_m=float(np.linalg.norm(X[:3,3])),motion_only_gate=bool(gate),applied=False,lag_scan=scan)
  (OUT/'input-audit.json').write_text(json.dumps(dict(sessions=reports,elapsed_s=time.monotonic()-start,limits=['Sensor/motion consistency only, not surveyed GT','Single fixed offset per session; hardware frame convention unconfirmed','Independent image-based motion may fail or have correlated errors']),indent=2));print(sid,'offset',lag,'before',before['holdout'],'after',after['holdout'],'gate',gate,flush=True)
if __name__=='__main__':run()
