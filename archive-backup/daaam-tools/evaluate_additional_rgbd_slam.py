"""Additional SLAM trials, preserving the previous report and a common held-out cohort."""
from pathlib import Path
import ast,json,csv,re,sqlite3
import numpy as np,cv2
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
O=Path('/home/jialianzheng/daaam-runtime/odometry-comparison-20261106');B=O.parent;D=B/'trajectory-fix-20261030/data'
ts=np.array(json.loads((D/'timestamps.json').read_text()));N=len(ts)
obs=json.loads((B/'visual-height-20261106/rgbd-ground-v1/floor-observations.json').read_text());train=[m for m in obs if not m['holdout']];held=[m for m in obs if m['holdout']]
source=ast.parse((Path(__file__).parent/'evaluate_orb_odometry_comparison.py').read_text())
for node in source.body:
 if isinstance(node,ast.FunctionDef) and node.name in ['align_gauge','metrics','cloud']:exec(compile(ast.Module(body=[node],type_ignores=[]),'shared_metrics','exec'))
methods={}
for name in ['rgbd_ground_loop','rgbd-full-v1']:
 f=np.load(O/(name+'-evaluated-poses.npz'));methods[name]={'P':f['poses'],'valid':f['valid'],'coverage_caveat':'See prior trial report'}
for name in ['rgbd-loop-audit-v3','rtab-full-v2','droid-full-v1']:
 w=O/name
 if not (w/'completed.json').exists():continue
 P=np.full((N,4,4),np.nan);valid=np.zeros(N,bool);audit=list(csv.DictReader((w/'frame-audit.csv').open()));states={int(r['frame']):int(r['state']) for r in audit if 'state' in r}
 rows=list(csv.DictReader((w/'final-camera-poses.csv').open()))
 for r in rows:
  i=int(r.get('frame',-1))
  if i<0:i=int(np.argmin(abs((ts-ts[0]+1)-float(r['t']))))
  if int(r['lost']) or states and states.get(i)!=2:continue
  P[i]=np.eye(4);P[i,:3,:3]=Rotation.from_quat([float(r[k]) for k in ['qx','qy','qz','qw']]).as_matrix();P[i,:3,3]=[float(r[k]) for k in ['x','y','z']];valid[i]=True
 text=(w/'run.log').read_text(errors='replace') if (w/'run.log').exists() else ''
 meta={'completion':json.loads((w/'completed.json').read_text()),'coverage_caveat':'Native DROID nonkeyframe optimization returns poses; no independent per-frame OK/lost classifier' if name.startswith('droid') else 'Only successful native odometry/final-map exports retained, no missing-pose filling','uses_ground_prior':False}
 if name.startswith('rgbd-loop'):
  checks=[tuple(map(int,m)) for m in re.findall(r'AUDIT_LOOP kf=(\d+) bow_candidates=(\d+) coincidences=(\d+) detected=(\d+)',text)]
  meta['loop_audit']={'keyframes_checked':len(checks),'with_bow_candidates':sum(x[1]>0 for x in checks),'with_nonzero_coincidences':sum(x[2]>0 for x in checks),'detected_in_audit':sum(x[3]>0 for x in checks),'native_loop_detected_log_count':text.count('*Loop detected'),'native_merge_log_count':text.count('*Merge detected')}
 if name.startswith('rtab'):
  meta['accepted_loop_events']=sum(int(r['loop_id'])>0 for r in audit)
  meta['accepted_loop_events_over_30s']=sum(int(r['loop_id'])>0 and abs(int(r['frame'])+1-int(r['loop_id']))>300 for r in audit)
  db=sqlite3.connect('file:'+str(w/'map.db')+'?mode=ro',uri=True);nodes=list(db.execute('select id,map_id from Node'));links=list(db.execute('select from_id,to_id,type from Link'));db.close();parent={x[0]:x[0] for x in nodes}
  def root(x):
   while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
   return x
  for a,b,t in links:
   if a in parent and b in parent:parent[root(a)]=root(b)
  counts={}
  for n in parent:counts[root(n)]=counts.get(root(n),0)+1
  main=max(counts,key=counts.get);valid_node_ids={n for n in parent if root(n)==main}
  for r in rows:
   i=int(r['frame'])
   if i+1 not in valid_node_ids:valid[i]=False;P[i]=np.nan
  meta['database_graph_audit']={'map_ids':sorted({x[1] for x in nodes}),'connected_component_sizes':sorted(counts.values(),reverse=True),'exported_only_largest_component':True,'node_count':len(nodes),'directed_link_counts_by_type':{str(t):sum(x[2]==t for x in links) for t in sorted({x[2] for x in links})},'max_frame_gap_by_link_type':{str(t):max(abs(x[0]-x[1]) for x in links if x[2]==t) for t in sorted({x[2] for x in links})}}
 methods[name]={'P':P,'valid':valid,**meta}
common=np.logical_and.reduce([v['valid'] for v in methods.values()]);out={'common_frames':int(common.sum()),'common_heldout_floor_observations':sum(common[m['frame']] for m in held).item(),'methods':{},'limits':['Internal geometric consistency, not independent surveyed accuracy','One fixed evaluation coordinate rotation/vertical origin, no time-varying flattening or scale','Ground-constrained historical method explicitly uses a flat-ground prior; new native methods do not','RGB-D inputs shared; DROID crops bottom eight rows for /8 network shape, K unchanged','Endpoint gap is not localization error when recording endpoints differ','No production map or identity index replaced']}
for name,v in methods.items():
 P,alignment=align_gauge(v['P'],v['valid']);valid=v['valid'];ids=np.flatnonzero(valid);v['aligned']=P
 r={k:x for k,x in v.items() if k not in ['P','valid','aligned']};r.update(valid_frames=int(valid.sum()),endpoint_distance_m=float(np.linalg.norm(P[-1,:3,3]-P[0,:3,3])) if valid[0] and valid[-1] else None,heldout_floor_common=metrics(P,common,held),gauge_alignment=alignment)
 out['methods'][name]=r;np.savez_compressed(O/(name+'-additional-evaluated.npz'),poses=P,valid=valid)
 if name in ['rgbd-loop-audit-v3','rtab-full-v2','droid-full-v1']:
  dst=O/name/'evaluated-dataset';(dst/'pose').mkdir(parents=True,exist_ok=True);np.savetxt(dst/'pose/poses.txt',P.reshape(-1,16));(dst/'valid-frame-indices.json').write_text(json.dumps(ids.tolist()))
  for part in ['rgb','depth','camera_info.json','timestamps.json']:
   if not (dst/part).exists():(dst/part).symlink_to((D/part).resolve(),target_is_directory=part in ['rgb','depth'])
K=np.array(json.loads((O/'dataset/manifest.json').read_text())['K']);cv2.setNumThreads(3);pairs=[m['frame'] for m in held[::2] if m['frame']+5<N and common[m['frame']] and common[m['frame']+5]];temporal={k:[] for k in methods}
for i in pairs:
 j=i+5;points=cloud(i);target=cloud(j)
 if len(points)<100 or len(target)<100:continue
 tree=cKDTree(target)
 for name,v in methods.items():
  P=v['aligned'];T=np.linalg.inv(P[j])@P[i];ds,_=tree.query(points@T[:3,:3].T+T[:3,3],workers=2);temporal[name].append({'i':i,'j':j,'median_m':float(np.median(ds)),'p90_m':float(np.percentile(ds,90))})
for name,per in temporal.items():out['methods'][name]['temporal_upper_image_consistency']={'pairs':len(per),'median_nn_m':float(np.median([x['median_m'] for x in per])),'per_pair':per}
(O/'additional-comparison.json').write_text(json.dumps(out,indent=2,ensure_ascii=False));print(json.dumps({k:{'frames':v['valid_frames'],'endpoint_m':v['endpoint_distance_m'],'floor_span_m':v['heldout_floor_common']['floor_height_p05_p95_span_m'],'tilt_deg':v['heldout_floor_common']['floor_tilt_median_deg'],'loop':v.get('loop_audit',v.get('accepted_loop_events'))} for k,v in out['methods'].items()},indent=2))
