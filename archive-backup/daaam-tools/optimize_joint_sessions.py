"""Joint multi-session metric Pose3 graph with cross-date, whole-cell holdouts.
Reference first pose fixes gauge; reference trajectory itself may be corrected.
No endpoint identity, floor, scale or surveyed-ground-truth assumptions.
"""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
sys.path.append('/home/jialianzheng/daaam-runtime/env/lib/python3.12/site-packages')
import gtsam
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();m=json.loads((a.root/'input-manifest.json').read_text());ref=m['reference'];P={};t={};edges={};groups={}
for sid,s in m['sessions'].items():
 src=Path(s['dataset']);P[sid]=np.loadtxt(src/'pose/poses.txt').reshape(-1,4,4);t[sid]=np.array(json.loads((src/'timestamps.json').read_text()))
 if sid==ref:continue
 d=json.loads((a.root/(sid+'.json')).read_text());best={}
 for e in d['anchors']:
  j=e['target_frame']
  if j not in best or e['inliers']>best[j]['inliers']:best[j]=e
 es=sorted(best.values(),key=lambda e:e['target_frame']);edges[sid]=es;X=np.array([P[sid][e['target_frame'],:3,3] for e in es]);cells=np.floor(X[:,:2]/20).astype(int);unique=np.unique(cells,axis=0);groups[sid]=[np.flatnonzero(np.all(cells==cell,axis=1)).tolist() for cell in unique]
out=a.root/'joint';out.mkdir(exist_ok=True)
def run(fold):
 selected={};held={}
 for sid,es in edges.items():
  X=np.array([P[sid][e['target_frame'],:3,3] for e in es]);test=[i for k,g in enumerate(groups[sid]) if k%3==fold for i in g] if fold>=0 else []
  fit=[e for i,e in enumerate(es) if i not in test and (not test or np.min(np.linalg.norm(X[i]-X[test],axis=1))>=10)]
  if len(fit)<3:
   # Missing fit coverage is a failed check, never silently counted as accepted.
   selected[sid]=[];held[sid]=[es[i] for i in test];continue
  selected[sid]=fit;held[sid]=[es[i] for i in test]
 ids={s:set(range(0,len(v),60))|{len(v)-1} for s,v in P.items()}
 for sid,es in selected.items():
  for e in es:ids[sid].add(e['target_frame']);ids[ref].add(e['reference_frame'])
 for sid,es in held.items():
  for e in es:ids[sid].add(e['target_frame']);ids[ref].add(e['reference_frame'])
 ids={s:sorted(i) for s,i in ids.items()};idx={};count=0
 for sid in P:
  idx[sid]={i:count+k for k,i in enumerate(ids[sid])};count+=len(ids[sid])
 graph=gtsam.NonlinearFactorGraph();v=gtsam.Values();active=[ref]+[s for s in edges if selected[s]]
 for sid in active:
  A=np.eye(4)
  if sid!=ref:
   e=selected[sid][0];A=P[ref][e['reference_frame']]@np.linalg.inv(e['T_b_a'])@np.linalg.inv(P[sid][e['target_frame']])
  for i,k in idx[sid].items():v.insert(k,gtsam.Pose3(A@P[sid][i]))
  for i,j in zip(ids[sid][:-1],ids[sid][1:]):
   sig=np.array([.01]*3+[.04]*3)*np.sqrt(max(t[sid][j]-t[sid][i],.1));graph.add(gtsam.BetweenFactorPose3(idx[sid][i],idx[sid][j],gtsam.Pose3(np.linalg.inv(P[sid][i])@P[sid][j]),gtsam.noiseModel.Diagonal.Sigmas(sig)))
 graph.add(gtsam.PriorFactorPose3(idx[ref][0],gtsam.Pose3(P[ref][0]),gtsam.noiseModel.Isotropic.Sigma(6,1e-6)))
 for sid,es in selected.items():
  for e in es:
   noise=gtsam.noiseModel.Diagonal.Sigmas(np.array([.02]*3+[.1]*3));noise=gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(1.345),noise);graph.add(gtsam.BetweenFactorPose3(idx[ref][e['reference_frame']],idx[sid][e['target_frame']],gtsam.Pose3(np.linalg.inv(e['T_b_a'])),noise))
 params=gtsam.LevenbergMarquardtParams();params.setMaxIterations(100);res=gtsam.LevenbergMarquardtOptimizer(graph,v,params).optimize();scores={}
 for sid,es in held.items():
  vals=[]
  if sid in active:
   for e in es:
    pred=np.linalg.inv(res.atPose3(idx[sid][e['target_frame']]).matrix())@res.atPose3(idx[ref][e['reference_frame']]).matrix();actual=np.array(e['T_b_a']);vals.append({'target_frame':e['target_frame'],'reference_frame':e['reference_frame'],'error_m':float(np.linalg.norm(pred[:3,3]-actual[:3,3])),'rotation_deg':float(np.rad2deg(Rotation.from_matrix(pred[:3,:3].T@actual[:3,:3]).magnitude()))})
  scores[sid]={'fit':len(selected[sid]),'expected_heldout':len(es),'heldout':vals}
 if fold<0:
  for sid in active:
   Q=np.array([res.atPose3(idx[sid][i]).matrix() for i in ids[sid]]);C=Q@np.linalg.inv(P[sid][ids[sid]]);allC=np.repeat(np.eye(4)[None],len(P[sid]),axis=0);allC[:,:3,:3]=Slerp(t[sid][ids[sid]],Rotation.from_matrix(C[:,:3,:3]))(t[sid]).as_matrix();allC[:,:3,3]=np.column_stack([np.interp(t[sid],t[sid][ids[sid]],C[:,j,3]) for j in range(3)]);np.savetxt(out/(sid+'-poses.txt'),(allC@P[sid]).reshape(-1,16))
 return {'fold':fold,'scores':scores,'initial_objective':graph.error(v),'final_objective':graph.error(res),'active_sessions':active}
for fold in [0,1,2,-1]:
 path=out/f'fold-{fold}.json'
 if path.exists():continue
 start=time.monotonic();r=run(fold);r['elapsed_s']=time.monotonic()-start;path.write_text(json.dumps(r,indent=2));print('fold',fold,r['elapsed_s'],flush=True)
results=[]
for sid in edges:
 vals=[];expected=0
 for fold in range(3):
  row=json.loads((out/f'fold-{fold}.json').read_text())['scores'][sid];vals+=row['heldout'];expected+=row['expected_heldout']
 errs=[x['error_m'] for x in vals];angles=[x['rotation_deg'] for x in vals];results.append({'session_id':sid,'expected':expected,'checked':len(vals),'median_m':float(np.median(errs)) if errs else None,'max_m':max(errs) if errs else None,'max_rotation_deg':max(angles) if angles else None,'passed':bool(errs and len(vals)==expected and len(groups[sid])>=3 and max(errs)<.3 and max(angles)<3),'checks':vals})
(out/'validation.json').write_text(json.dumps({'sessions':results,'limits':['Reference also optimized; internal consistency only','Three spatial-cell folds with 10m exclusion buffer','All-fit output is a candidate; raw depth and mesh fusion not yet validated','No surveyed absolute accuracy']},indent=2));print('passed',sum(r['passed'] for r in results),flush=True)
