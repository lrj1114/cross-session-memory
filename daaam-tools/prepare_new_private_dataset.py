"""Estimate/check a new date's camera/body calibration and prepare its independent map input.
No source overwrite, forced closure or automatic cross-date identity/registration.
"""
from pathlib import Path
import argparse,json,csv,shutil
import numpy as np,cv2,pyrealsense2 as rs
from scipy.spatial.transform import Rotation,Slerp
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
from rgbd_vo import estimate
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--rgbd',type=Path,required=True);p.add_argument('--ground',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);a=p.parse_args();a.audit.mkdir(parents=True,exist_ok=True)
cv2.setNumThreads(4);cv2.setRNGSeed(17)
rows=list(csv.DictReader((a.source/'lidar/trajectory.csv').open()));assert all(r['pose_valid'].lower()=='true' for r in rows)
bt=np.array([float(r['pose_host_time_s']) for r in rows]);xyz=np.array([[float(r[k]) for k in ['x','y','z']] for r in rows]);q=np.array([[float(r[k]) for k in ['qx','qy','qz','qw']] for r in rows]);keep=np.r_[True,np.diff(bt)>1e-6];inter=Slerp(bt[keep],Rotation.from_quat(q[keep]))
def body(t):
 t=np.atleast_1d(t);T=np.repeat(np.eye(4)[None],len(t),axis=0);T[:,:3,:3]=inter(t).as_matrix()
 for k in range(3):T[:,k,3]=np.interp(t,bt[keep],xyz[keep,k])
 return T
meta=json.loads((a.rgbd/'camera_info.json').read_text());K=np.array(meta['intrinsics']);ts=np.array(json.loads((a.rgbd/'timestamps.json').read_text()));intr=rs.intrinsics();intr.width=meta['width'];intr.height=meta['height'];intr.fx=K[0,0];intr.fy=K[1,1];intr.ppx=K[0,2];intr.ppy=K[1,2];intr.model=rs.distortion.none;intr.coeffs=[0.]*5
valid=np.flatnonzero((ts>bt[0]+.6)&(ts<bt[-1]-.6));assert len(valid)>100
old=json.loads(Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/calibration/handeye-report.json').read_text());seed=np.array(old['T_body_camera']);seed_lag=float(old['time_offset_s']);motions=[]
for n,i in enumerate(np.unique(np.linspace(valid[0],valid[-1]-7,100,dtype=int))):
 j=i+5
 try:
  im=cv2.imread(str(a.rgbd/'rgb'/f'{i:06d}.png'),0);other=cv2.imread(str(a.rgbd/'rgb'/f'{j:06d}.png'),0);d=np.load(a.rgbd/'depth'/f'{i:06d}.npy');delta,stats=estimate(im,other,d,intr,float(ts[j]-ts[i]));motions.append({'i':int(i),'j':int(j),'B':np.linalg.inv(delta).tolist(),'holdout':n%4==3,**stats})
 except RuntimeError:pass
print('Accepted independent local RGB-D motions:',len(motions),flush=True);(a.audit/'motions.json').write_text(json.dumps(motions,indent=2));scan=[];motion_candidate=None
if len(motions)>=25:
 B=np.array([m['B'] for m in motions]);t0=ts[[m['i'] for m in motions]];t1=ts[[m['j'] for m in motions]];train=np.array([not m['holdout'] for m in motions]);bv=Rotation.from_matrix(B[:,:3,:3]).as_rotvec()
 for lag in np.arange(-.4,.401,.02):
  A=np.linalg.inv(body(t0+lag))@body(t1+lag);av=Rotation.from_matrix(A[:,:3,:3]).as_rotvec();good=train&(np.linalg.norm(av,axis=1)>.01)&(np.linalg.norm(bv,axis=1)>.01)
  if good.sum()<8:continue
  rot,_=Rotation.align_vectors(av[good],bv[good]);err=np.linalg.norm(av-rot.apply(bv),axis=1);scan.append({'lag_s':float(lag),'score':float(np.mean(np.minimum(err[good],.08)**2)),'R':rot.as_matrix().tolist()})
 if scan:
  best=min(scan,key=lambda x:x['score']);lag=best['lag_s'];rot=np.array(best['R']);A=np.linalg.inv(body(t0+lag))@body(t1+lag);M=A[:,:3,:3]-np.eye(3);rhs=B[:,:3,3]@rot.T-A[:,:3,3];fit=least_squares(lambda x:(np.einsum('nij,j->ni',M[train],x)-rhs[train]).ravel(),seed[:3,3],loss='soft_l1',f_scale=.03);E=np.eye(4);E[:3,:3]=rot;E[:3,3]=fit.x;condition=float(np.linalg.cond(M[train].reshape(-1,3)))
  L=A@E;RR=E@B;re=np.degrees(Rotation.from_matrix(L[:,:3,:3]@RR[:,:3,:3].transpose(0,2,1)).magnitude());te=np.linalg.norm(L[:,:3,3]-RR[:,:3,3],axis=1);motion_candidate={'T_body_camera':E.tolist(),'time_offset_s':lag,'translation_condition_number':condition,'holdout_rotation_median_deg':float(np.median(re[~train])),'holdout_translation_median_m':float(np.median(te[~train])),'eligible':bool(abs(lag)<.39 and np.linalg.norm(fit.x)<.5 and condition<1000 and np.median(re[~train])<4 and np.median(te[~train])<.15)}
# Raw LiDAR world coordinates; do not transform stored clouds as sensor coordinates.
frames=[]
for n,i in enumerate(np.unique(np.linspace(valid[0],valid[-1],42,dtype=int))):
 now=ts[i];near=int(np.argmin(np.abs(bt-now)));cloud=np.concatenate([np.load(a.source/'lidar/frames'/rows[k]['frame_file'])['points'] for k in range(max(0,near-2),min(len(rows),near+3))]);cloud=cloud[np.isfinite(cloud).all(1)];cloud=cloud[::max(1,len(cloud)//60000)];d=np.load(a.rgbd/'depth'/f'{i:06d}.npy');v,u=np.mgrid[0:d.shape[0]:16,0:d.shape[1]:16];z=d[::16,::16];good=np.isfinite(z)&(z>.5)&(z<7);P=np.column_stack(((u[good]-K[0,2])*z[good]/K[0,0],(v[good]-K[1,2])*z[good]/K[1,1],z[good]));assert len(P)>100
 frames.append({'frame':int(i),'time':float(now),'P':P,'cloud':cloud,'tree':cKDTree(cloud),'holdout':n%3==0})
def residuals(E,lag,fs,raw=False):
 out=[]
 for f in fs:
  T=body(f['time']+lag)[0]@E;W=f['P']@T[:3,:3].T+T[:3,3];d,idx=f['tree'].query(W,workers=1)
  if raw:out.append({'frame':f['frame'],'holdout':f['holdout'],'median_nn_m':float(np.median(d)),'p90_nn_m':float(np.percentile(d,90)),'within_20cm':float(np.mean(d<.2))})
  else:out.extend(((W-f['cloud'][idx])*np.minimum(1,.3/np.maximum(d,1e-9))[:,None]).ravel())
 return out
candidates=[('previous_estimate_checked_on_new_date',seed,seed_lag)]
if motion_candidate and motion_candidate['eligible']:candidates.append(('new_date_motion_estimate',np.array(motion_candidate['T_body_camera']),motion_candidate['time_offset_s']))
train=[f for f in frames if not f['holdout']];scores=[]
for label,E,lag in candidates:
 metrics=residuals(E,lag,train,True);scores.append((float(np.median([x['median_nn_m'] for x in metrics])),label,E,lag))
_,label,startE,startlag=min(scores,key=lambda x:x[0]);bounds=np.array([.12]*3+[.15]*3+[.18])
def transform(z):
 D=np.eye(4);D[:3,:3]=Rotation.from_rotvec(z[:3]).as_matrix();D[:3,3]=z[3:6];return startE@D,startlag+z[6]
def loss(z):
 E,lag=transform(z);return np.r_[residuals(E,lag,train),z*.1]
fit=least_squares(loss,np.zeros(7),bounds=(-bounds,bounds),loss='soft_l1',f_scale=.06,max_nfev=30);newE,newlag=transform(fit.x)
before=residuals(startE,startlag,frames,True);after=residuals(newE,newlag,frames,True)
def hm(m):return float(np.median([x['median_nn_m'] for x in m if x['holdout']]))
adopt=hm(after)<=hm(before)*1.03 and np.linalg.norm(newE[:3,3])<.6
E,lag=(newE,newlag) if adopt else (startE,startlag);used=after if adopt else before;passed=hm(used)<.30 and float(np.median([x['p90_nn_m'] for x in used if x['holdout']]))<.8
report={'session':a.source.name,'source':'New-date local RGB-D/body motion fit plus bounded raw depth/LiDAR consistency refinement with held-out frames','initial_estimate_source':str(Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/calibration/handeye-report.json')),'motion_candidate':motion_candidate,'lag_scan':scan,'geometry_start':label,'T_body_camera':E.tolist(),'time_offset_s':float(lag),'geometry_refinement_adopted':bool(adopt),'geometry_holdout_before_median_m':hm(before),'geometry_holdout_after_median_m':hm(after),'geometry_before':before,'geometry_after':after,'sensor_consistency_gate_passed':bool(passed),'independent_survey_accuracy_verified':False,'limits':['LiDAR and camera-transformed geometry share saved odometry; NN consistency is not surveyed accuracy','No cross-date rigid registration or identity inference performed','Old installation estimate only an initialization; explicitly checked on this new date']}
(a.audit/'calibration-report.json').write_text(json.dumps(report,indent=2));assert passed,'New-date sensor consistency failed; inspect calibration-report.json instead of blindly building'
# Local ground prior validated by ground-reference script; independent map frame, no date overlay.
g=np.load(a.ground/'ground-reference.npz');C=g['ground_corrections'];gt=g['timestamps'];good=np.r_[True,np.diff(gt)>1e-6];ids=np.flatnonzero((ts+lag>=max(bt[0],gt[0]))&(ts+lag<=min(bt[-1],gt[-1])));t=ts[ids]+lag;L=np.repeat(np.eye(4)[None],len(t),axis=0);L[:,:3,:3]=Slerp(gt[good],Rotation.from_matrix(C[good,:3,:3]))(t).as_matrix()
for k in range(3):L[:,k,3]=np.interp(t,gt[good],C[good,k,3])
poses=L@body(t)@E;assert np.isfinite(poses).all();a.output.mkdir(parents=True,exist_ok=False)
for part in ['rgb','depth','pose']:(a.output/part).mkdir()
for j,i in enumerate(ids):
 for part,ext in [('rgb','png'),('depth','npy')]:(a.output/part/f'{j:06d}.{ext}').symlink_to((a.rgbd/part/f'{i:06d}.{ext}').resolve())
shutil.copy2(a.rgbd/'camera_info.json',a.output/'camera_info.json');(a.output/'timestamps.json').write_text(json.dumps(ts[ids].tolist()));np.savetxt(a.output/'pose/poses.txt',poses.reshape(-1,16));manifest={'session_id':a.source.name,'frames':len(ids),'nominal_fps':float(1/np.median(np.diff(ts[ids]))),'duration_s':float(np.ptp(ts[ids])),'source':str(a.source),'rgbd_source':str(a.rgbd),'calibration':str(a.audit/'calibration-report.json'),'time_offset_s':float(lag),'excluded_no_body_support':int(len(ts)-len(ids)),'depth_units':'metres','map_frame':'new date ground-corrected local world; not aligned to earlier dates','cross_date_registered':False,'camera_endpoint_distance_m':float(np.linalg.norm(poses[-1,:3,3]-poses[0,:3,3])),'quality':'sensor consistency checked; independent absolute geometry accuracy not verified'};(a.output/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2),flush=True)
