"""Reconstruct local camera motion from measured RGB-D, preserving window endpoints.

Every fifth frame supplies measurements; intermediate source pose jitter is not
copied back. Endpoints are the two distinct recorded poses, never forced closed.
"""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
sys.path.append('/home/jialianzheng/daaam-runtime/env/lib/python3.12/site-packages')
import gtsam
from motion_regularization import acceleration_factor
from static_rgbd_matching import StaticRGBDMatcher

def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--session',required=True);p.add_argument('--windows',type=int,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--step',type=int,default=5);p.add_argument('--reserved-plan',type=Path);p.add_argument('--translation-prior',type=float,default=0.);p.add_argument('--acceleration-sigma',type=float,default=0.);a=p.parse_args();assert len(a.windows)%2==0
 m=json.loads(a.manifest.read_text());sid=a.session;d=Path(m['sessions'][sid]['dataset']);P=np.loadtxt(d/'pose/poses.txt').reshape(-1,4,4);Q=P.copy();ts=np.array(json.loads((d/'timestamps.json').read_text()));matcher=StaticRGBDMatcher({sid:d});a.output.mkdir(parents=True,exist_ok=True);reports=[]
 excluded=set()
 if a.reserved_plan:
  for r in json.loads(a.reserved_plan.read_text())['plan']:
   if r['a']==sid:excluded.add(r['i'])
   if r['b']==sid:excluded.add(r['j'])
 for lo,hi in zip(a.windows[::2],a.windows[1::2]):
  assert 0<=lo<hi<len(P) and lo%a.step==0 and hi%a.step==0 and lo not in excluded and hi not in excluded
  path=a.output/f'window-{lo}-{hi}.json';ii=[i for i in range(lo,hi+1,a.step) if i not in excluded];edges=[]
  if path.exists():
   saved=json.loads(path.read_text());assert saved.get('step',5)==a.step and saved.get('excluded_indices',[])==sorted(excluded);edges=saved['edges']
  else:
   for j in ii[1:]:
    for lag in ([1,3,10] if a.step==1 else [a.step,2*a.step,4*a.step]):
     i=j-lag
     if i<lo or i not in ii:continue
     e=matcher.measure(sid,i,sid,j)
     if e:edges.append(dict(i=i,j=j,**e))
    print(sid,lo,hi,j,len(edges),flush=True)
   path.write_text(json.dumps(dict(edges=edges,step=a.step,excluded_indices=sorted(excluded)),indent=2))
  adjacency={i:set() for i in ii}
  for e in edges:adjacency[e['i']].add(e['j']);adjacency[e['j']].add(e['i'])
  connected=set();todo=[lo]
  while todo:
   i=todo.pop()
   if i in connected:continue
   connected.add(i);todo.extend(adjacency[i]-connected)
  nodes=sorted(connected)
  if hi not in connected or len(nodes)<3 or max(np.diff(ts[nodes]))>1.1:
   reports.append(dict(start=lo,end=hi,adopted=False,reason='Measured motion graph disconnected or gap >1.1s',connected=len(nodes),expected=len(ii)));continue
  graph=gtsam.NonlinearFactorGraph();values=gtsam.Values()
  for i in nodes:values.insert(i,gtsam.Pose3(P[i]))
  if a.translation_prior>0:
   for i in nodes:graph.add(gtsam.PoseTranslationPrior3D(i,gtsam.Pose3(P[i]),gtsam.noiseModel.Isotropic.Sigma(3,a.translation_prior)))
  if a.acceleration_sigma>0:
   for triple in zip(nodes[:-2],nodes[1:-1],nodes[2:]):graph.add(acceleration_factor(triple,ts[list(triple)],a.acceleration_sigma))
  for i in [lo,hi]:graph.add(gtsam.PriorFactorPose3(i,gtsam.Pose3(P[i]),gtsam.noiseModel.Isotropic.Sigma(6,1e-6)))
  noise=gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(1.345),gtsam.noiseModel.Diagonal.Sigmas(np.array([.01]*3+[.04]*3)))
  for e in edges:
   if e['i'] in connected and e['j'] in connected:graph.add(gtsam.BetweenFactorPose3(e['i'],e['j'],gtsam.Pose3(np.linalg.inv(e['T_b_a'])),noise))
  params=gtsam.LevenbergMarquardtParams();params.setMaxIterations(100);result=gtsam.LevenbergMarquardtOptimizer(graph,values,params).optimize();M=np.array([result.atPose3(i).matrix() for i in nodes]);target=ts[lo:hi+1]
  W=np.repeat(np.eye(4)[None],len(target),axis=0);W[:,:3,:3]=Slerp(ts[nodes],Rotation.from_matrix(M[:,:3,:3]))(target).as_matrix();W[:,:3,3]=np.column_stack([np.interp(target,ts[nodes],M[:,k,3]) for k in range(3)])
  before_speed=np.linalg.norm(np.diff(P[lo:hi+1,:3,3],axis=0),axis=1)/np.diff(target);after_speed=np.linalg.norm(np.diff(W[:,:3,3],axis=0),axis=1)/np.diff(target)
  np.savetxt(a.output/f'window-{lo}-{hi}-trial-poses.txt',W.reshape(-1,16))
  adopted=bool(after_speed.max()<max(2.,before_speed.max()*1.1))
  if adopted:Q[lo:hi+1]=W
  reports.append(dict(start=lo,end=hi,adopted=adopted,measured_edges=len(edges),connected=len(nodes),expected=len(ii),before_max_speed_m_s=float(before_speed.max()),after_max_speed_m_s=float(after_speed.max()),initial_objective=graph.error(values),final_objective=graph.error(result)))
 dest=a.output/'dataset';(dest/'pose').mkdir(parents=True,exist_ok=True)
 for name in ['rgb','depth','camera_info.json','timestamps.json']:
  path=dest/name
  if not path.exists():path.symlink_to((d/name).resolve(),target_is_directory=(d/name).is_dir())
 np.savetxt(dest/'pose/poses.txt',Q.reshape(-1,16));report=dict(session_id=sid,dataset=str(dest.resolve()),source_dataset=str(d),pose_sha256=hashlib.sha256((dest/'pose/poses.txt').read_bytes()).hexdigest(),windows=reports,method='RGB-D between-camera measurements every 5 frames, multi-lag graph; original distinct endpoints retained; pose interpolation uses real timestamps',accuracy_accepted=False,limits=['Endpoint/global drift can remain','Requires reserved cross-date observations and dense depth checks','No source images, depths or timestamps changed'])
 report.update(step=a.step,acceleration_sigma_m_s2=a.acceleration_sigma,translation_prior_sigma_m=a.translation_prior,excluded_indices=sorted(excluded),method=f'RGB-D between-camera measurements every {a.step} frames, multi-lag graph; distinct source endpoints retained; reserved-plan images excluded; real timestamps')
 (a.output/'report.json').write_text(json.dumps(report,indent=2));(dest/'manifest.json').write_text(json.dumps(report,indent=2));print('DONE',sid,reports,flush=True)

if __name__=='__main__':main()
