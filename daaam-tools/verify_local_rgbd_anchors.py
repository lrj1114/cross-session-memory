"""Local scene anchors: held-out feature correspondences, no global transform promotion."""
from pathlib import Path
import json,numpy as np,os
R=Path(os.environ.get('DAAAM_REGISTRATION_ROOT','/home/jialianzheng/daaam-runtime/recovery-quality-20261110/registration')); rng=np.random.default_rng(983)
def fit(P,Q):
 a=P.mean(0);b=Q.mean(0);u,s,v=np.linalg.svd((P-a).T@(Q-b));rot=v.T@u.T
 if np.linalg.det(rot)<0:v[-1]*=-1;rot=v.T@u.T
 T=np.eye(4);T[:3,:3]=rot;T[:3,3]=b-rot@a;return T
allrows=[]
for path in sorted(R.glob('202*.json')):
 sid=path.stem;report=json.loads(path.read_text());cp=R/(sid+'-correspondences.npz');anchors=[]
 if cp.exists():
  f=np.load(cp);P,Q,G=f['source'],f['reference'],f['image_pair']
  for n,pair in enumerate(report['image_pairs']):
   mask=G==n;A,B=P[mask],Q[mask];N=len(A)
   if N<35:continue
   hold=np.arange(N)%3==0;train=~hold;opts=np.flatnonzero(train);best=None;bestn=0
   for k in range(160):
    ids=rng.choice(opts,3,False)
    if np.linalg.norm(np.cross(A[ids[1]]-A[ids[0]],A[ids[2]]-A[ids[0]]))<.02:continue
    T=fit(A[ids],B[ids]);err=np.linalg.norm(A@T[:3,:3].T+T[:3,3]-B,axis=1);num=int(np.sum((err<.12)&train))
    if num>bestn:best,bestn=T,num
   if best is None or bestn<15:continue
   err=np.linalg.norm(A@best[:3,:3].T+best[:3,3]-B,axis=1);best=fit(A[train&(err<.15)],B[train&(err<.15)]);err=np.linalg.norm(A@best[:3,:3].T+best[:3,3]-B,axis=1);held=err[hold];fraction=float(np.mean(held<.15))
   if np.median(held)<.12 and fraction>=.7 and np.sum(held<.15)>=8:
    anchors.append(dict(source_frame=pair['source_frame'],reference_frame=pair['reference_frame'],T_reference_session_local=best.tolist(),heldout_median_m=float(np.median(held)),heldout_fraction_15cm=fraction,heldout_points=len(held),scope='local image pair only; not a global map transform',human_verified=False))
 out={'session_id':sid,'reference':report['reference'],'anchors':anchors,'anchors_count':len(anchors),'whole_map_alignment_accepted':report['alignment_gate_passed'],'limits':['Local agreement cannot remove whole-trajectory drift','At least two separate anchors must agree at an object before cross-date linking','Feature geometry validation is not physical identity validation']};(R/(sid+'-local-anchors.json')).write_text(json.dumps(out,indent=2));allrows.append({'session_id':sid,'local_anchors':len(anchors)});print(sid,len(anchors),flush=True)
(R/'local-anchor-summary.json').write_text(json.dumps(allrows,indent=2))
