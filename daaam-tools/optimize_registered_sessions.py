"""Cross-date pose correction with whole-region holdouts; candidates never auto-promoted."""
import json,sys,time,hashlib,argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
sys.path.append('/home/jialianzheng/daaam-runtime/env/lib/python3.12/site-packages')
import gtsam
parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,default=Path('/home/jialianzheng/daaam-runtime/unified-registration-20261113'));args=parser.parse_args();root=args.root;m=json.loads((root/'input-manifest.json').read_text())
def solve(P,t,anchors):
 ids=sorted(set(range(0,len(P),60))|{len(P)-1}|{e['target_frame'] for e in anchors});idx={i:k for k,i in enumerate(ids)};graph=gtsam.NonlinearFactorGraph();v=gtsam.Values();e0=anchors[0];A=np.array(e0['target_pose_in_reference'])@np.linalg.inv(P[e0['target_frame']]);initial=A@P
 for i,k in idx.items():v.insert(k,gtsam.Pose3(initial[i]))
 for i,j in zip(ids[:-1],ids[1:]):
  sigma=np.array([.01]*3+[.04]*3)*np.sqrt(max(t[j]-t[i],.1));graph.add(gtsam.BetweenFactorPose3(idx[i],idx[j],gtsam.Pose3(np.linalg.inv(P[i])@P[j]),gtsam.noiseModel.Diagonal.Sigmas(sigma)))
 for e in anchors:
  noise=gtsam.noiseModel.Diagonal.Sigmas(np.array([.02]*3+[.1]*3));noise=gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(1.345),noise)
  graph.add(gtsam.PriorFactorPose3(idx[e['target_frame']],gtsam.Pose3(np.array(e['target_pose_in_reference'])),noise))
 params=gtsam.LevenbergMarquardtParams();params.setMaxIterations(100);res=gtsam.LevenbergMarquardtOptimizer(graph,v,params).optimize();Q=np.array([res.atPose3(idx[i]).matrix() for i in ids]);C=Q@np.linalg.inv(P[ids]);allC=np.repeat(np.eye(4)[None],len(P),axis=0);allC[:,:3,:3]=Slerp(t[ids],Rotation.from_matrix(C[:,:3,:3]))(t).as_matrix();allC[:,:3,3]=np.column_stack([np.interp(t,t[ids],C[:,j,3]) for j in range(3)]);return allC@P
for sid in sorted(m['sessions']):
 if sid==m['reference']:continue
 path=root/(sid+'.json')
 if not path.exists():continue
 d=json.loads(path.read_text());out=root/sid
 if (out/'correction-validation.json').exists():continue
 if d.get('spatial_groups',0)<3:continue
 src=Path(m['sessions'][sid]['dataset']);assert hashlib.sha256((src/'pose/poses.txt').read_bytes()).hexdigest()==d['pose_sha256'];P=np.loadtxt(src/'pose/poses.txt').reshape(-1,4,4);t=np.array(json.loads((src/'timestamps.json').read_text()));best={}
 for e in d['anchors']:
  j=e['target_frame']
  if j not in best or e['inliers']>best[j]['inliers']:best[j]=e
 es=list(best.values());X=np.array([P[e['target_frame'],:3,3] for e in es]);cells=np.floor(X[:,:2]/20).astype(int);groups=[np.flatnonzero(np.all(cells==cell,axis=1)).tolist() for cell in np.unique(cells,axis=0)]
 checks=[]
 for g in groups:
  train=[e for n,e in enumerate(es) if n not in g and np.min(np.linalg.norm(X[n]-X[g],axis=1))>=10]
  if len(train)<3:continue
  Q=solve(P,t,train)
  for n in g:
   e=es[n];j=e['target_frame'];checks.append({'target_frame':j,'heldout_group':g,'translation_m':float(np.linalg.norm(Q[j,:3,3]-np.array(e['target_pose_in_reference'])[:3,3]))})
 Q=solve(P,t,es);out.mkdir(exist_ok=True);np.savetxt(out/'candidate-reference-poses.txt',Q.reshape(-1,16));errs=[c['translation_m'] for c in checks];r={'session_id':sid,'reference':m['reference'],'method':'Robust cross-date pose priors plus measured within-session relative motion; whole spatial regions withheld','source_pose_sha256':d['pose_sha256'],'anchors':len(es),'groups':len(groups),'heldout':checks,'heldout_max_m':max(errs) if errs else None,'heldout_median_m':float(np.median(errs)) if errs else None,'cross_geometry_gate_passed':bool(len(errs)==len(es) and max(errs)<.3),'promoted':False,'requires':['Raw RGB-D fusion consistency check','Background identity review','Mesh re-fusion before publication as unified geometry'],'limits':['Reference is estimated','Training residual is not a validation score','No ground-plane or endpoint identity prior']};(out/'correction-validation.json').write_text(json.dumps(r,indent=2));print(sid,r['heldout_median_m'],r['heldout_max_m'],r['cross_geometry_gate_passed'],flush=True)
