"""Refine one date's body-camera calibration using SDK-correct local RGB-D motions.

Whole 20-second blocks are reserved for calibration validation. No cross-date
landmark coordinates are used in the fit or acceptance decision.
"""
import argparse,csv,json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scipy.optimize import least_squares

def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--session',required=True);p.add_argument('--motions',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 m=json.loads(a.manifest.read_text());src=Path(m['sessions'][a.session]['dataset']);ts=np.array(json.loads((src/'timestamps.json').read_text()));original=np.loadtxt(src/'pose/poses.txt').reshape(-1,4,4)
 source=Path('/home/jialianzheng/daaam-runtime/all-sessions-20261106/sources')/a.session/'lidar/trajectory.csv'
 rows=[r for r in csv.DictReader(source.open()) if r['pose_valid']=='true'];bt=np.array([float(r['pose_host_time_s']) for r in rows]);xyz=np.array([[float(r[k]) for k in ['x','y','z']] for r in rows]);q=np.array([[float(r[k]) for k in ['qx','qy','qz','qw']] for r in rows]);keep=np.r_[True,np.diff(bt)>1e-6];bt,xyz,q=bt[keep],xyz[keep],q[keep];slerp=Slerp(bt,Rotation.from_quat(q))
 def body(t):
  P=np.repeat(np.eye(4)[None],len(t),axis=0);P[:,:3,:3]=slerp(t).as_matrix();P[:,:3,3]=np.column_stack([np.interp(t,bt,xyz[:,j]) for j in range(3)]);return P
 lag=json.loads((src/'manifest.json').read_text())['time_offset_s'];k=100;X=np.linalg.inv(body(ts[[k]]+lag)[0])@original[k]
 eligible=(ts+lag>bt[0]+.4)&(ts+lag<bt[-1]-.4)
 best={}
 for e in json.loads(a.motions.read_text())['anchors']:
  i,j=e['reference_frame'],e['target_frame']
  if e.get('bidirectional_verified') and eligible[i] and eligible[j] and (j not in best or e['inliers']>best[j]['inliers']):best[j]=e
 es=list(best.values());ii=np.array([e['reference_frame'] for e in es]);jj=np.array([e['target_frame'] for e in es]);B=np.array([e['T_b_a'] for e in es]);train=(jj//200)%3!=2
 assert train.sum()>=30 and (~train).sum()>=15
 def decode(z):
  D=np.eye(4);D[:3,:3]=Rotation.from_rotvec(z[:3]).as_matrix();D[:3,3]=z[3:6];return X@D,lag+z[6]
 def errors(z):
  E,offset=decode(z);P0=body(ts[ii]+offset)@E;P1=body(ts[jj]+offset)@E;pred=np.linalg.inv(P1)@P0
  rot=Rotation.from_matrix(np.transpose(B[:,:3,:3],(0,2,1))@pred[:,:3,:3]).as_rotvec();trans=pred[:,:3,3]-B[:,:3,3];return rot,trans
 bounds=np.array([.1]*3+[.1]*3+[.25])
 def loss(z):
  r,t=errors(z);return np.r_[r[train].ravel()/.02,t[train].ravel()/.04,z/bounds]
 fit=least_squares(loss,np.zeros(7),bounds=(-bounds,bounds),loss='soft_l1',f_scale=1.,max_nfev=100)
 def metrics(z):
  r,t=errors(z);return {label:dict(rotation_median_deg=float(np.rad2deg(np.median(np.linalg.norm(r[mask],axis=1)))),rotation_p90_deg=float(np.rad2deg(np.percentile(np.linalg.norm(r[mask],axis=1),90))),translation_median_m=float(np.median(np.linalg.norm(t[mask],axis=1))),translation_p90_m=float(np.percentile(np.linalg.norm(t[mask],axis=1),90))) for label,mask in [('train',train),('heldout',~train)]}
 before,after=metrics(np.zeros(7)),metrics(fit.x);b,n=before['heldout'],after['heldout'];passed=n['rotation_median_deg']<b['rotation_median_deg']*.95 and n['rotation_p90_deg']<=b['rotation_p90_deg']+.1 and n['translation_median_m']<=b['translation_median_m']+.005 and n['translation_p90_m']<=b['translation_p90_m']+.02
 E,offset=decode(fit.x);out=dict(session_id=a.session,source_dataset=str(src),motion_source=str(a.motions),before=before,after=after,passed=bool(passed),T_body_camera=E.tolist(),time_offset_s=float(offset),parameter_delta=fit.x.tolist(),heldout_target_frames=jj[~train].tolist(),limits=['Estimated sensor calibration; not surveyed accuracy','No cross-date landmark coordinates used','Needs independent shared-map validation'])
 if passed:
  dest=a.output/'dataset';(dest/'pose').mkdir(parents=True,exist_ok=False)
  for name in ['rgb','depth','camera_info.json','timestamps.json']:(dest/name).symlink_to((src/name).resolve(),target_is_directory=(src/name).is_dir())
  valid=(ts+offset>=bt[0])&(ts+offset<=bt[-1]);P=original.copy();P[valid]=body(ts[valid]+offset)@E
  # Preserve original relative motion at unsupported recording endpoints.
  first,last=np.flatnonzero(valid)[[0,-1]]
  P[:first]=P[first]@np.linalg.inv(original[first])@original[:first];P[last+1:]=P[last]@np.linalg.inv(original[last])@original[last+1:]
  np.savetxt(dest/'pose/poses.txt',P.reshape(-1,16));out['unsupported_frames']=np.flatnonzero(~valid).tolist();out['dataset']=str(dest.resolve());out['pose_sha256']=hashlib.sha256((dest/'pose/poses.txt').read_bytes()).hexdigest();(dest/'manifest.json').write_text(json.dumps(out,indent=2))
 (a.output/'calibration.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))

if __name__=='__main__':main()
