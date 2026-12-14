"""Fit a repeat-observation reference route; never use it as surveyed geometry."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

def resample(P,spacing=1.):
 d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))]
 keep=np.r_[True,np.diff(d)>1e-6];d=d[keep];P=P[keep]
 at=np.r_[np.arange(0,d[-1],spacing),d[-1]]
 return np.column_stack([np.interp(at,d,P[:,k]) for k in range(3)])

def robust_center(points):
 p=np.asarray(points);center=np.median(p,axis=0)
 for _ in range(30):
  distance=np.linalg.norm(p-center,axis=1);w=1/np.maximum(distance,.02)
  nxt=np.average(p,axis=0,weights=w)
  if np.linalg.norm(nxt-center)<1e-5:break
  center=nxt
 return center

def fit(paths):
 names=sorted(paths);curves={s:resample(paths[s]) for s in names};trees={s:cKDTree(p) for s,p in curves.items()}
 scores={s:float(np.median([np.median(trees[t].query(curves[s])[0])+np.median(trees[s].query(curves[t])[0]) for t in names if t!=s])) for s in names}
 reference=min(scores,key=scores.get);base=curves[reference]
 tangent={}
 for s,p in curves.items():
  t=np.roll(p,-2,axis=0)-np.roll(p,2,axis=0);t[:2]=p[2]-p[0];t[-2:]=p[-1]-p[-3];tangent[s]=t/np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-9)
 records=[]
 for i,p in enumerate(base):
  votes=[];sources=[]
  for s in names:
   dist,idx=trees[s].query(p,k=min(8,len(curves[s])))
   valid=(dist<5)&(np.abs(tangent[s][idx]@tangent[reference][i])>.7)
   if not valid.any():continue
   j=idx[np.flatnonzero(valid)[0]];votes.append(curves[s][j]);sources.append(s)
  center=robust_center(votes);r=np.linalg.norm(np.array(votes)-center,axis=1)
  records.append(dict(position=center.tolist(),support_sessions=sources,support=len(sources),spread_p50_m=float(np.median(r)),spread_p90_m=float(np.percentile(r,90)),majority_supported=len(sources)>=len(names)//2+1))
 return dict(reference_session=reference,selection='Medoid by symmetric median path distance; original reference topology retained',reference_scores=scores,points=records,limits=['Camera-route consensus, not a physical curb or surveyed ground truth','Different camera walking paths legitimately differ','One vote per session; 5m neighbourhood and tangent agreement; no forced closure','Shared poses use all dates; this is agreement, not independent accuracy; never used as a new pose constraint'])

def main():
 p=argparse.ArgumentParser();p.add_argument('--poses',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 paths={f.name.removesuffix('-poses.txt'):np.loadtxt(f).reshape(-1,4,4)[:,:3,3] for f in sorted(a.poses.glob('*-poses.txt'))};out=fit(paths);out['sessions']=len(paths);a.output.write_text(json.dumps(out,indent=2));print(out['reference_session'],len(out['points']),min(r['support'] for r in out['points']))
if __name__=='__main__':main()
