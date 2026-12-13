"""Recompute rigid diagnostics after filtering, never reuse pre-filter scores."""
import json,argparse
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();m=json.loads((a.root/'input-manifest.json').read_text())
for sid,s in m['sessions'].items():
 path=a.root/(sid+'.json')
 if not path.exists():continue
 d=json.loads(path.read_text());P=np.loadtxt(Path(s['dataset'])/'pose/poses.txt').reshape(-1,4,4);best={}
 for e in d['anchors']:
  j=e['target_frame']
  if j not in best or e['inliers']>best[j]['inliers']:best[j]=e
 es=list(best.values());X=np.array([P[e['target_frame'],:3,3] for e in es]);Y=np.array([e['target_pose_in_reference'] for e in es])[:,:3,3];Ts=np.array([e['T_reference_session'] for e in es]);cells=np.floor(X[:,:2]/20).astype(int);groups=[np.flatnonzero(np.all(cells==c,axis=1)) for c in np.unique(cells,axis=0)]
 def fit(ix):
  R=Rotation.from_matrix(Ts[ix,:3,:3]).mean().as_matrix();T=np.eye(4);T[:3,:3]=R;T[:3,3]=np.median(Y[ix]-X[ix]@R.T,axis=0);return T
 T=fit(np.arange(len(es)));err=np.linalg.norm(X@T[:3,:3].T+T[:3,3]-Y,axis=1);held=[]
 for g in groups:
  tr=[i for i in range(len(es)) if i not in g and np.min(np.linalg.norm(X[i]-X[g],axis=1))>=10]
  if len(tr)<3:continue
  H=fit(tr);held.extend(np.linalg.norm(X[g]@H[:3,:3].T+H[:3,3]-Y[g],axis=1).tolist())
 span=float(np.max(np.linalg.norm(X[:,None]-X[None,:],axis=2)));d.update(T_reference_session=T.tolist(),fit_median_m=float(np.median(err)),fit_max_m=float(max(err)),heldout_errors_m=held,spatial_groups=len(groups),spatial_span_m=span,alignment_gate_passed=bool(len(groups)>=3 and span>=30 and len(held)==len(es) and max(held)<.3),validation_protocol='20m cells; 10m exclusion buffer; fixed reference rigid fit');path.write_text(json.dumps(d,indent=2))
