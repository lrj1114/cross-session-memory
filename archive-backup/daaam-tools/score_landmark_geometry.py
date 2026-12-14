"""Rescore fixed image measurements against a new geometry; explicitly a development set."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

def main():
 p=argparse.ArgumentParser();p.add_argument('--measurements',type=Path,required=True);p.add_argument('--poses',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 P={x.name.replace('-poses.txt',''):np.loadtxt(x).reshape(-1,4,4) for x in a.poses.glob('*-poses.txt')};rows=[]
 for path in sorted(a.measurements.glob('pair-*.json')):
  r=json.loads(path.read_text());r['measurement_file']=str(path)
  if r['status']=='checked':
   A=np.array(r['points_camera_a']);B=np.array(r['points_camera_b']);Q=P[r['a']][r['i']];R=P[r['b']][r['j']]
   e=np.linalg.norm(A@Q[:3,:3].T+Q[:3,3]-(B@R[:3,:3].T+R[:3,3]),axis=1)
   r.update(median_m=float(np.median(e)),p90_m=float(np.percentile(e,90)),passed=bool(np.median(e)<.15 and np.percentile(e,90)<.30))
  rows.append({k:v for k,v in r.items() if not k.startswith(('pixels_','points_','world_'))})
 sessions=[]
 for s,T in P.items():
  rr=[r for r in rows if s in (r['a'],r['b'])];checked=[r for r in rr if r['status']=='checked'];ids=[r['i'] if r['a']==s else r['j'] for r in checked if r['passed']]
  dist=cKDTree(T[ids,:3,3]).query(T[:,:3,3])[0] if ids else np.full(len(T),1e9)
  length=np.linalg.norm(np.diff(T[:,:3,3],axis=0),axis=1)
  sessions.append(dict(session_id=s,checked=len(checked),passed=sum(r['passed'] for r in checked),attempted=len(rr),
    median_pair_error_m=float(np.median([r['median_m'] for r in checked])) if checked else None,
    worst_pair_median_m=max([r['median_m'] for r in checked],default=None),
    route_fraction_within_10m=float(np.sum(length[(dist[:-1]<10)&(dist[1:]<10)])/length.sum()),
    max_distance_from_checked_camera_m=float(dist.max())))
 result=dict(pose_directory=str(a.poses),pose_sha256={s:hashlib.sha256((a.poses/(s+'-poses.txt')).read_bytes()).hexdigest() for s in P},
   measurement_set=str(a.measurements),evaluation_role='development_comparison_after_inspecting_measurements; requires fresh final holdout',
   attempted=len(rows),checked=sum(r['status']=='checked' for r in rows),passed=sum(r['passed'] for r in rows),sessions=sessions,checks=rows,
   limits=['Image landmarks are automatic, not surveyed','10m proximity describes support coverage, not guaranteed positional accuracy','Insufficient matches count as unverified, not passed'])
 a.output.write_text(json.dumps(result,indent=2));print(json.dumps({k:result[k] for k in ['attempted','checked','passed']}))
 for s in sessions:print(s['session_id'],s['checked'],s['passed'],round(s['worst_pair_median_m'] or 0,3),round(s['route_fraction_within_10m'],2))

if __name__=='__main__':main()
