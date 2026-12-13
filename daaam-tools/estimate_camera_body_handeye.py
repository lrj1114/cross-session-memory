"""Estimate, do not assume, a fixed camera/body transform from paired local motions.
No ground-plane flattening or endpoint identity prior is applied.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scipy.optimize import least_squares
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args()
rows=list(csv.DictReader(open('/home/jialianzheng/20260827_151638/lidar/trajectory.csv')))
t=np.array([float(r['pose_host_time_s']) for r in rows]);xyz=np.array([[float(r[k]) for k in ['x','y','z']] for r in rows]);q=np.array([[float(r[k]) for k in ['qx','qy','qz','qw']] for r in rows]);keep=np.r_[True,np.diff(t)>1e-6];t,xyz,q=t[keep],xyz[keep],q[keep]
ct=np.array(json.load(open('/home/jialianzheng/daaam-runtime/full-recording-20261029/vo/timestamps.json')))
C=np.loadtxt('/home/jialianzheng/daaam-runtime/full-recording-20261029/vo/pose/poses.txt').reshape(-1,4,4)
inter=Slerp(t,Rotation.from_quat(q))
def body(times):
 out=np.repeat(np.eye(4)[None],len(times),axis=0);out[:,:3,:3]=inter(times).as_matrix()
 for k in range(3):out[:,k,3]=np.interp(times,t,xyz[:,k])
 return out
indices=[];ends=[]
for stride in [8,15,30]:
 i=np.arange(30,len(ct)-stride-30,10);indices.extend(i);ends.extend(i+stride)
i=np.array(indices);j=np.array(ends);B=np.linalg.inv(C[i])@C[j];b=Rotation.from_matrix(B[:,:3,:3]).as_rotvec();train=(np.floor((ct[i]-ct[0])/20).astype(int)%5)!=0
results=[]
for lag in np.arange(-.30,.301,.02):
 A=np.linalg.inv(body(ct[i]+lag))@body(ct[j]+lag);a=Rotation.from_matrix(A[:,:3,:3]).as_rotvec();weights=np.ones(len(a));valid=(np.linalg.norm(a,axis=1)>.01)&(np.linalg.norm(b,axis=1)>.01)&train
 for _ in range(5):
  rx,_=Rotation.align_vectors(a[valid],b[valid],weights=weights[valid]);err=np.linalg.norm(a-rx.apply(b),axis=1);weights=np.minimum(1,.025/np.maximum(err,1e-9))
 results.append((float(np.mean(np.minimum(err[valid],.08)**2)),lag,rx))
score,lag,rx=min(results,key=lambda x:x[0]);A=np.linalg.inv(body(ct[i]+lag))@body(ct[j]+lag)
M=A[:,:3,:3]-np.eye(3);rhs=rx.apply(B[:,:3,3])-A[:,:3,3]
fit=least_squares(lambda v:(np.einsum('nij,j->ni',M[train],v)-rhs[train]).ravel(),np.zeros(3),loss='soft_l1',f_scale=.03,max_nfev=100)
tbc=fit.x;X=np.eye(4);X[:3,:3]=rx.as_matrix();X[:3,3]=tbc
rot_error=np.linalg.norm(Rotation.from_matrix((A@X)[:,:3,:3]@np.swapaxes((X@B)[:,:3,:3],1,2)).as_rotvec(),axis=1)*180/np.pi
trans_error=np.linalg.norm((A@X)[:,:3,3]-(X@B)[:,:3,3],axis=1)
singular=np.linalg.svd(M[train].reshape(-1,3),compute_uv=False)
inside=(ct+lag>=t[0])&(ct+lag<=t[-1]);pred=body(ct[inside]+lag)@X
report=dict(source='all saved body poses plus local RGB-D camera VO motions; calibration estimate, not factory ground truth',convention='T_world_camera = T_world_body(t_camera + offset) @ T_body_camera',time_offset_s=float(lag),T_body_camera=X.tolist(),translation_norm_m=float(np.linalg.norm(tbc)),translation_system_singular_values=singular.tolist(),translation_condition_number=float(singular[0]/singular[-1]),rotation_train_median_deg=float(np.median(rot_error[train])),rotation_holdout_median_deg=float(np.median(rot_error[~train])),rotation_holdout_p95_deg=float(np.percentile(rot_error[~train],95)),translation_train_median_m=float(np.median(trans_error[train])),translation_holdout_median_m=float(np.median(trans_error[~train])),translation_holdout_p95_m=float(np.percentile(trans_error[~train],95)),estimated_camera_z_range_m=float(np.ptp(pred[:,2,3])),body_z_range_m=float(np.ptp(xyz[:,2])),lag_scan_scores=[dict(offset_s=float(z[1]),score=z[0]) for z in results],limitations=['No calibrated extrinsic ground truth','VO motion estimates used for calibration only, not global trajectory','Independent RGB-D/LiDAR geometry validation required before using across dates'])
args.output.mkdir(parents=True,exist_ok=True);(args.output/'handeye-report.json').write_text(json.dumps(report,indent=2));np.savetxt(args.output/'T_body_camera.txt',X)
print(json.dumps({k:v for k,v in report.items() if k!='lag_scan_scores'},indent=2))
