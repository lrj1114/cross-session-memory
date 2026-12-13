"""Bounded extrinsic/time refinement with held-out dates and frame partitions.
Uses depth-to-LiDAR NN residuals; an independent sensor-consistency test, NOT survey GT.
Never overwrites existing calibration, poses or maps.
"""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031')

def prepare(session,n=24):
 source=Path('/home/jialianzheng/demo-l3')/session;data=R/'datasets'/session;rows=list(csv.DictReader((source/'lidar/trajectory.csv').open()));t=np.array([float(x['pose_host_time_s']) for x in rows]);xyz=np.array([[float(x[k]) for k in ['x','y','z']] for x in rows]);q=np.array([[float(x[k]) for k in ['qx','qy','qz','qw']] for x in rows]);valid=np.r_[True,np.diff(t)>1e-6];slerp=Slerp(t[valid],Rotation.from_quat(q[valid]));ts=np.array(json.loads((data/'timestamps.json').read_text()));K=np.array(json.loads((data/'camera_info.json').read_text())['intrinsics']);frames=[]
 eligible=np.flatnonzero((ts>t[0]+.4)&(ts<t[-1]-.4))
 for i,index in enumerate(np.unique(np.linspace(eligible[0],eligible[-1],n,dtype=int))):
  now=ts[index];near=int(np.argmin(np.abs(t-now-.0)));cloud=np.concatenate([np.load(source/'lidar/frames'/rows[k]['frame_file'])['points'] for k in range(max(0,near-2),min(len(rows),near+3))]);cloud=cloud[np.isfinite(cloud).all(1)];tree=cKDTree(cloud[::max(1,len(cloud)//100000)])
  raw=np.load(data/'depth'/f'{index:06d}.npy');d=raw[::16,::16];v,u=np.mgrid[0:raw.shape[0]:16,0:raw.shape[1]:16];mask=(d>.5)&(d<7);z=d[mask];pts=np.column_stack(((u[mask]-K[0,2])/K[0,0]*z,(v[mask]-K[1,2])/K[1,1]*z,z));frames.append(dict(frame_index=int(index),timestamp=float(now),points=pts,cloud=cloud[::max(1,len(cloud)//100000)],tree=tree,partition='train' if i%3!=0 else 'heldout_frame'))
 def body(now):
  T=np.eye(4);T[:3,:3]=slerp([now]).as_matrix()[0];T[:3,3]=[np.interp(now,t,xyz[:,k]) for k in range(3)];return T
 return frames,body

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);start=time.monotonic();base=json.loads((R/'calibration/handeye-report.json').read_text());X=np.array(base['T_body_camera']);lag=base['time_offset_s'];frames,body=prepare('20260914_111154',30);train=[f for f in frames if f['partition']=='train']
 def transform(params):
  delta=np.eye(4);delta[:3,:3]=Rotation.from_rotvec(params[:3]).as_matrix();delta[:3,3]=params[3:6];return X@delta,lag+params[6]
 def evaluate(params,fs,b,raw=False):
  E,offset=transform(params);out=[]
  for f in fs:
   T=b(f['timestamp']+offset)@E;world=f['points']@T[:3,:3].T+T[:3,3];d,idx=f['tree'].query(world,workers=1)
   if raw:out.append(dict(frame_index=f['frame_index'],partition=f['partition'],median_nn_m=float(np.median(d)),p90_nn_m=float(np.percentile(d,90)),within_20cm=float(np.mean(d<.2))))
   else:
    residual=world-f['cloud'][idx];weights=np.minimum(1,.35/np.maximum(d,1e-6));out.extend((residual*weights[:,None]).ravel())
  if raw:return out
  # Weak regularization prevents unconstrained large parameter changes.
  return np.r_[out,params[:3]/.04*.02,params[3:6]/.08*.02,params[6]/.1*.02]
 zero=np.zeros(7);bounds=np.array([.06,.06,.06,.10,.10,.10,.15]);fit=least_squares(lambda z:evaluate(z,train,body),zero,bounds=(-bounds,bounds),loss='soft_l1',f_scale=.06,max_nfev=35,jac='3-point',verbose=1);new,offset=transform(fit.x);reports={}
 for session in ['20260914_111154','20260827_151638','20260911_151539']:
  fs,b=(frames,body) if session=='20260914_111154' else prepare(session,18)
  before=evaluate(zero,fs,b,True);after=evaluate(fit.x,fs,b,True);groups=['train','heldout_frame'] if session=='20260914_111154' else ['heldout_date']
  reports[session]={}
  for group in groups:
   ids=[i for i,f in enumerate(fs) if group=='heldout_date' or f['partition']==group];bm=float(np.median([before[i]['median_nn_m'] for i in ids]));am=float(np.median([after[i]['median_nn_m'] for i in ids]));reports[session][group]=dict(before_median_nn_m=bm,after_median_nn_m=am,relative_improvement=(bm-am)/bm,frames=len(ids))
  reports[session]['per_frame']=dict(before=before,after=after);print(session,{k:v for k,v in reports[session].items() if k!='per_frame'},flush=True)
 checks=[reports['20260914_111154']['heldout_frame']]+[reports[s]['heldout_date'] for s in ['20260827_151638','20260911_151539']];accepted=all(x['after_median_nn_m']<=x['before_median_nn_m']*1.03 for x in checks) and np.median([x['relative_improvement'] for x in checks])>.02
 report=dict(source='Bounded depth-LiDAR NN refinement, fit on Sep14 training frames; held-out frames/dates',elapsed_s=time.monotonic()-start,T_body_camera=new.tolist(),time_offset_s=offset,delta_parameters=fit.x.tolist(),accepted_by_sensor_consistency_gate=bool(accepted),applied_to_maps=False,metrics=reports,limits=['NN surface residual is not independent surveyed accuracy','Same source odometry for depth transform and LiDAR world clouds may share errors','Do not claim loop closure or ground-truth improvement from this test','Candidate may overfit geometry and therefore held-out dates are gated'])
 (a.output/'refinement-report.json').write_text(json.dumps(report,indent=2));print('Accepted candidate',accepted,flush=True)
if __name__=='__main__':main()
