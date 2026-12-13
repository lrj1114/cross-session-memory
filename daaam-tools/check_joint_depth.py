"""Fixed raw-depth sample comparison for joint trajectory candidates, no refitting."""
import argparse,ast,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--joint-name',default='joint');a=p.parse_args();m=json.loads((a.root/'input-manifest.json').read_text());mod=ast.parse(Path(__file__).with_name('audit_all_private_maps.py').read_text());f=next(x for x in mod.body if isinstance(x,ast.FunctionDef) and x.name=='projection');exec(compile(ast.Module(body=[f],type_ignores=[]),'projection','exec'));results=[]
for sid,s in m['sessions'].items():
 path=a.root/a.joint_name/(sid+'-poses.txt')
 if not path.exists():continue
 src=Path(s['dataset']);P=np.loadtxt(src/'pose/poses.txt').reshape(-1,4,4);Q=np.loadtxt(path).reshape(-1,4,4);assert P.shape==Q.shape;K=np.array(json.loads((src/'camera_info.json').read_text())['intrinsics']);ts=np.array(json.loads((src/'timestamps.json').read_text()));rows=[]
 for i in np.unique(np.linspace(0,len(P)-7,96,dtype=int)):
  for j in [i+1,i+5]:
   before=projection(src,K,P[i],P[j],int(i),int(j));after=projection(src,K,Q[i],Q[j],int(i),int(j));rows.append({'before':before,'after':after})
 valid=[r for r in rows if min(r['before']['support'],r['after']['support'])>=100];metrics={}
 for label,X in [('before',P),('after',Q)]:
  v=[r[label]['median_m'] for r in valid];metrics[label]={'median_m':float(np.median(v)),'p90_m':float(np.percentile(v,90)),'max_speed_mps':float(np.max(np.linalg.norm(np.diff(X[:,:3,3],axis=0),axis=1)/np.diff(ts)))}
 b,n=metrics['before'],metrics['after'];r={'session_id':sid,**metrics,'paired_samples':len(valid),'passed':bool(len(valid)>=100 and n['median_m']<=b['median_m']*1.1+.005 and n['p90_m']<=b['p90_m']*1.1+.02 and n['max_speed_mps']<5),'limits':['Pinhole depth consistency proxy, same calibration and sample indices before/after','Not absolute geometry accuracy']};results.append(r);(a.root/a.joint_name/(sid+'-depth.json')).write_text(json.dumps({'summary':r,'samples':rows},indent=2));print(sid,r['passed'],b['median_m'],n['median_m'],flush=True)
(a.root/a.joint_name/'depth-validation.json').write_text(json.dumps(results,indent=2))
