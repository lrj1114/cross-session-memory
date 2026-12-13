"""Compare held-out loop edges and fixed raw depth samples without refitting."""
import argparse,ast,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--candidate',type=Path,required=True);p.add_argument('--heldout',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
old=np.loadtxt(a.source/'pose/poses.txt').reshape(-1,4,4);new=np.loadtxt(a.candidate/'pose/poses.txt').reshape(-1,4,4);ts=np.array(json.loads((a.source/'timestamps.json').read_text()));K=np.array(json.loads((a.source/'camera_info.json').read_text())['intrinsics'])
mod=ast.parse(Path(__file__).with_name('audit_all_private_maps.py').read_text());f=next(x for x in mod.body if isinstance(x,ast.FunctionDef) and x.name=='projection');exec(compile(ast.Module(body=[f],type_ignores=[]),'projection','exec'))
rows=[]
for e in json.loads(a.heldout.read_text())['edges']:
 T=np.array(e['T_b_a']);r={'a':e['a'],'b':e['b']}
 for label,P in [('before',old),('after',new)]:
  err=np.linalg.inv(T)@np.linalg.inv(P[e['b']])@P[e['a']];r[label+'_translation_m']=float(np.linalg.norm(err[:3,3]));r[label+'_rotation_deg']=float(np.degrees(Rotation.from_matrix(err[:3,:3]).magnitude()))
 rows.append(r)
raw=[]
for i in np.unique(np.linspace(0,len(ts)-7,96,dtype=int)):
 for j in [i+1,i+5]:raw.append({'i':int(i),'j':int(j),'before':projection(a.source,K,old[i],old[j],int(i),int(j)),'after':projection(a.source,K,new[i],new[j],int(i),int(j))})
valid=[r for r in raw if min(r['before']['support'],r['after']['support'])>=100];out={'heldout_edges':rows,'raw_depth_samples':raw,'scope':'Held-out frame-pair constraints; check source for direct-loop versus cross-session reference dependence. Not independent surveyed global accuracy.','heldout_source':str(a.heldout)}
for label,P in [('before',old),('after',new)]:
 out[label]={'endpoint_m':float(np.linalg.norm(P[-1,:3,3]-P[0,:3,3])),'z_range_m':float(np.ptp(P[:,2,3])),'max_speed_mps':float(np.max(np.linalg.norm(np.diff(P[:,:3,3],axis=0),axis=1)/np.diff(ts))),'heldout_translation_median_m':float(np.median([r[label+'_translation_m'] for r in rows])),'depth_median_m':float(np.median([r[label]['median_m'] for r in valid])),'depth_p90_m':float(np.percentile([r[label]['median_m'] for r in valid],90))}
b,n=out['before'],out['after'];out['candidate_gate_passed']=bool(n['heldout_translation_median_m']<.3 and n['depth_median_m']<=b['depth_median_m']*1.1+.005 and n['depth_p90_m']<=b['depth_p90_m']*1.1+.02 and n['max_speed_mps']<5);out['absolute_accuracy_verified']=False;a.output.write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k not in ['heldout_edges','raw_depth_samples']},indent=2))
