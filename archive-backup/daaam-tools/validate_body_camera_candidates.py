"""Compare calibrated body candidates against fixed raw depth and held-out RGB-D motions."""
import ast,json,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
import argparse
p=argparse.ArgumentParser();p.add_argument('--source-session',type=Path,required=True);p.add_argument('--candidates',type=Path,required=True);args=p.parse_args()
base=args.source_session;out=args.candidates;D=base/'rgbd';ts=np.array(json.loads((D/'timestamps.json').read_text()));K=np.array(json.loads((D/'camera_info.json').read_text())['intrinsics'])
mod=ast.parse(Path(__file__).with_name('audit_all_private_maps.py').read_text());f=next(x for x in mod.body if isinstance(x,ast.FunctionDef) and x.name=='projection');exec(compile(ast.Module(body=[f],type_ignores=[]),'projection','exec'))
motions=json.loads((base/'lidar-input-audit/motions.json').read_text());results={}
for label,path in [('droid',base/'droid-dataset'),('body_motion',out/'body-motion'),('body_geometry',out/'body-geometry')]:
 ct=np.array(json.loads((path/'timestamps.json').read_text()));raw=np.loadtxt(path/'pose/poses.txt').reshape(-1,4,4);ix=np.clip(np.searchsorted(ct,ts),1,len(ct)-1);ix=np.where(abs(ct[ix]-ts)<abs(ct[ix-1]-ts),ix,ix-1);v=abs(ct[ix]-ts)<.005;P=raw[ix];samples=[];errors=[]
 for i in np.unique(np.linspace(0,len(ts)-7,96,dtype=int)):
  for j in [i+1,i+5]:
   if v[i] and v[j]:samples.append(projection(D,K,P[i],P[j],int(i),int(j)))
 for m in motions:
  i,j=m['i'],m['j']
  if m['holdout'] and v[i] and v[j]:
   E=np.linalg.inv(np.array(m['B']))@np.linalg.inv(P[i])@P[j];errors.append({'i':i,'j':j,'translation_m':float(np.linalg.norm(E[:3,3])),'rotation_deg':float(np.degrees(Rotation.from_matrix(E[:3,:3]).magnitude()))})
 valid=[x['median_m'] for x in samples if x['support']>=100];results[label]={'samples':samples,'heldout_motions':errors,'depth_median_m':float(np.median(valid)),'depth_p90_m':float(np.percentile(valid,90)),'heldout_translation_median_m':float(np.median([e['translation_m'] for e in errors])),'heldout_rotation_median_deg':float(np.median([e['rotation_deg'] for e in errors])),'endpoint_m':float(np.linalg.norm(raw[-1,:3,3]-raw[0,:3,3])),'z_range_m':float(np.ptp(raw[:,2,3])),'frames':len(raw)}
(out/'body-validation.json').write_text(json.dumps({'methods':results,'limits':['Internal RGB-D motion and depth validation; not surveyed whole-route accuracy','Motion calibration held out these motions; geometry refinement did use depth on other sampled frames'],'production_changed':False},indent=2))
for k,v in results.items():print(k,{x:y for x,y in v.items() if x not in ['samples','heldout_motions']})
