"""Same raw-depth samples before/after, independent of feature fit correspondences."""
from pathlib import Path
import argparse,ast,json,hashlib
import numpy as np,cv2
from scipy.spatial.transform import Rotation
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('--session',required=True);p.add_argument('--trial',type=Path,required=True);a=p.parse_args();B=Path('/home/jialianzheng/daaam-runtime/all-sessions-20261106');data=B/a.session/'droid-dataset';old=np.loadtxt(data/'pose/poses.txt').reshape(-1,4,4);new=np.loadtxt(a.trial/'candidate/pose/poses.txt').reshape(-1,4,4);ts=np.array(json.loads((data/'timestamps.json').read_text()));K=np.array(json.loads((data/'camera_info.json').read_text())['intrinsics']);report=json.loads((a.trial/'repair-report.json').read_text());assert report['repair_gate_passed'];assert hashlib.sha256((data/'pose/poses.txt').read_bytes()).hexdigest()==report['source_pose_sha256'];cv2.setNumThreads(2)
module=ast.parse(Path('/home/jialianzheng/daaam-tools/audit_all_private_maps.py').read_text());fn=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='projection');exec(compile(ast.Module(body=[fn],type_ignores=[]),'shared_raw_depth_projection','exec'))
pairs=set()
for w in report['windows']:
 lo,hi=w['lo'],w['hi']
 for i in np.unique(np.linspace(max(0,lo-5),min(len(ts)-6,hi+5),min(65,hi-lo+11),dtype=int)):
  pairs.add((int(i),int(i+1)));pairs.add((int(i),int(i+5)))
for i in np.unique(np.linspace(0,len(ts)-6,64,dtype=int)):pairs.add((int(i),int(i+5)))
rows=[]
for i,j in sorted(pairs):
 b=projection(data,K,old[i],old[j],i,j);n=projection(data,K,new[i],new[j],i,j);rows.append({'i':i,'j':j,'before':b,'after':n})
common=[r for r in rows if min(r['before']['support'],r['after']['support'])>=100];medb=float(np.median([r['before']['median_m'] for r in common]));medn=float(np.median([r['after']['median_m'] for r in common]));p90b=float(np.percentile([r['before']['median_m'] for r in common],90));p90n=float(np.percentile([r['after']['median_m'] for r in common],90));supportb=sum(r['before']['support'] for r in rows);supportn=sum(r['after']['support'] for r in rows);v=np.linalg.norm(np.diff(new[:,:3,3],axis=0),axis=1)/np.diff(ts);ortho=float(np.max(abs(new[:,:3,:3].transpose(0,2,1)@new[:,:3,:3]-np.eye(3))));gate=bool(v.max()<5 and ortho<1e-6 and medn<=medb*1.1+.005 and p90n<=p90b*1.1+.02 and supportn>=supportb*.85)
r={'session_id':a.session,'source_dataset':str(data),'repaired_dataset':str(a.trial/'candidate'),'pairs':len(rows),'common_supported_pairs':len(common),'depth_projection_median_before_m':medb,'depth_projection_median_after_m':medn,'depth_projection_p90_of_pair_medians_before_m':p90b,'depth_projection_p90_of_pair_medians_after_m':p90n,'supported_points_before':supportb,'supported_points_after':supportn,'old_endpoint_separation_m':float(np.linalg.norm(old[-1,:3,3]-old[0,:3,3])),'new_endpoint_separation_m':float(np.linalg.norm(new[-1,:3,3]-new[0,:3,3])),'max_speed_after_mps':float(v.max()),'rotation_orthogonality_max_error':ortho,'independent_depth_screen_passed':gate,'independent_absolute_accuracy_passed':False,'metric_scope':'Same sampled raw depth, separate from sparse feature constraints; still internal consistency, not survey truth','local_repair_report':report,'samples':rows}
(a.trial/'depth-comparison.json').write_text(json.dumps(r,indent=2));print(json.dumps({k:v for k,v in r.items() if k not in ['samples','local_repair_report']},indent=2),flush=True)
for n,w in enumerate(report['windows']):
 lo,hi=w['lo'],w['hi'];sl=slice(max(0,lo-5),min(len(ts),hi+6));zero=ts[lo];fig,axes=plt.subplots(1,2,figsize=(12,4.6));xy=old[lo,:2,3]
 for label,P,color in [('Original',old,'#bc6456'),('Measured RGB-D repair',new,'#16897c')]:
  axes[0].plot(P[sl,0,3]-xy[0],P[sl,1,3]-xy[1],'.-',markersize=2,label=label,color=color);axes[1].plot(ts[sl]-zero,P[sl,2,3],label=label,color=color)
 axes[0].set(xlabel='Map X relative to window start (m)',ylabel='Map Y relative to window start (m)',title='Local path; no forced endpoint equality');axes[0].axis('equal');axes[1].set(xlabel='Time from window start (s)',ylabel='Map Z (m), not surveyed elevation',title='Height is measured, not flattened')
 for ax in axes:ax.grid(alpha=.2);ax.legend(fontsize=8)
 fig.suptitle(a.session+' / frames '+str(lo)+'-'+str(hi));fig.tight_layout();fig.savefig(a.trial/f'window-{n+1}-comparison.png',dpi=130);plt.close(fig)
if not gate:raise SystemExit('Raw-depth comparison did not pass; do not promote for mapping')
