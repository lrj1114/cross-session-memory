"""Repair local orientation using image rotations while retaining metric positions."""
import argparse,json,sys,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
sys.path.append('/home/jialianzheng/daaam-runtime/env/lib/python3.12/site-packages')
import gtsam

def main():
 p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--measurements',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 r=json.loads(a.measurements.read_text());sid=r['session_id'];m=json.loads(a.manifest.read_text());src=Path(m['sessions'][sid]['dataset']);P=np.loadtxt(src/'pose/poses.txt').reshape(-1,4,4);Q=P.copy();ts=np.array(json.loads((src/'timestamps.json').read_text()));reports=[]
 windows=[]
 for w in r['windows']:
  adj={}
  for e in w['edges']:
   adj.setdefault(e['i'],set()).add(e['j']);adj.setdefault(e['j'],set()).add(e['i'])
  remaining=set(adj)
  while remaining:
   component={remaining.pop()};todo=list(component)
   while todo:
    i=todo.pop()
    for j in adj[i]-component:component.add(j);todo.append(j);remaining.discard(j)
   if len(component)<5:continue
   windows.append(dict(start=min(component),end=max(component),edges=[e for e in w['edges'] if e['i'] in component and e['j'] in component]))
 for w in windows:
  lo,hi=w['start'],w['end'];edges=w['edges'];adj={}
  for e in edges:
   i,j=e['i'],e['j'];R=np.array(e['R_b_a']);adj.setdefault(i,{})[j]=R.T;adj.setdefault(j,{})[i]=R
  initial={lo:P[lo,:3,:3]};todo=[lo]
  while todo:
   i=todo.pop(0)
   for j,R in adj.get(i,{}).items():
    if j not in initial:initial[j]=initial[i]@R;todo.append(j)
  nodes=sorted(initial)
  if hi not in initial or len(nodes)<3 or max(np.diff(ts[nodes]))>2:
   reports.append(dict(start=lo,end=hi,adopted=False,reason='Disconnected or time gap >2s'));continue
  graph=gtsam.NonlinearFactorGraph();values=gtsam.Values()
  for i in nodes:
   values.insert(i,gtsam.Rot3(initial[i]));graph.add(gtsam.PriorFactorRot3(i,gtsam.Rot3(P[i,:3,:3]),gtsam.noiseModel.Isotropic.Sigma(3,np.deg2rad(30))))
  for i in [lo,hi]:graph.add(gtsam.PriorFactorRot3(i,gtsam.Rot3(P[i,:3,:3]),gtsam.noiseModel.Isotropic.Sigma(3,1e-6)))
  noise=gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(3),gtsam.noiseModel.Isotropic.Sigma(3,np.deg2rad(.5)))
  for e in edges:
   if e['i'] in initial and e['j'] in initial:graph.add(gtsam.BetweenFactorRot3(e['i'],e['j'],gtsam.Rot3(np.array(e['R_b_a']).T),noise))
  params=gtsam.LevenbergMarquardtParams();params.setMaxIterations(100);result=gtsam.LevenbergMarquardtOptimizer(graph,values,params).optimize();M=np.array([result.atRot3(i).matrix() for i in nodes]);correction=M@np.swapaxes(P[nodes,:3,:3],1,2)
  C=Slerp(ts[nodes],Rotation.from_matrix(correction))(ts[lo:hi+1]).as_matrix();Q[lo:hi+1,:3,:3]=C@P[lo:hi+1,:3,:3]
  reports.append(dict(start=lo,end=hi,adopted=True,measured_rotations=len(edges),nodes=len(nodes),max_correction_deg=float(np.rad2deg(Rotation.from_matrix(C).magnitude()).max()),initial_objective=graph.error(values),final_objective=graph.error(result)))
 dest=a.output/'dataset';(dest/'pose').mkdir(parents=True,exist_ok=True)
 for name in ['rgb','depth','camera_info.json','timestamps.json']:
  path=dest/name
  if not path.exists():path.symlink_to((src/name).resolve(),target_is_directory=(src/name).is_dir())
 np.savetxt(dest/'pose/poses.txt',Q.reshape(-1,16));out=dict(session_id=sid,dataset=str(dest.resolve()),source_dataset=str(src),pose_sha256=hashlib.sha256((dest/'pose/poses.txt').read_bytes()).hexdigest(),windows=reports,accuracy_accepted=False,method='Cycle-verified image rotation graph, original metric positions, timestamp interpolation of orientation corrections, distinct fixed boundary orientations',measurement_file=str(a.measurements.resolve()))
 (a.output/'report.json').write_text(json.dumps(out,indent=2));print(sid,reports)
if __name__=='__main__':main()
