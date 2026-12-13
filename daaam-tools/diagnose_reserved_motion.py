"""Locate whether landmark mismatch is in either image's within-session pose."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from static_rgbd_matching import StaticRGBDMatcher

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--joint',default='joint');p.add_argument('--measurements',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 m=json.loads((a.root/'input-manifest.json').read_text());datasets={s:e['dataset'] for s,e in m['sessions'].items()};matcher=StaticRGBDMatcher(datasets);pairs=set()
 for path in a.measurements.glob('pair-*.json'):
  r=json.loads(path.read_text())
  if r['status']=='checked' and not r['passed']:
   pairs.add((r['a'],r['seed_i'],r['i']));pairs.add((r['b'],r['seed_j'],r['j']))
 out=[]
 for s,i,j in sorted(pairs):
  e=matcher.measure(s,i,s,j);row=dict(session_id=s,start=i,end=j,measured=e is not None)
  if e:
   row['measurement']=e;T=np.array(e['T_b_a'])
   for name,path in [('source',Path(datasets[s])/'pose/poses.txt'),('candidate',a.root/a.joint/(s+'-poses.txt'))]:
    P=np.loadtxt(path).reshape(-1,4,4);pred=np.linalg.inv(P[j])@P[i]
    row[name]=dict(translation_error_m=float(np.linalg.norm(pred[:3,3]-T[:3,3])),rotation_error_deg=float(np.rad2deg(Rotation.from_matrix(pred[:3,:3].T@T[:3,:3]).magnitude())))
  out.append(row);print(row,flush=True)
 a.output.write_text(json.dumps(dict(checks=out,role='development diagnosis; these images no longer count as untouched final tests'),indent=2))

if __name__=='__main__':main()
