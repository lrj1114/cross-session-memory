"""Read-only functional/data checks; report annotation gaps separately from accuracy.
Run in daaam-runtime/activate.sh. No mapping, model download or source overwrite.
"""
import argparse,csv,json,time,gc
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
import requests
p=argparse.ArgumentParser();p.add_argument('--live',action='store_true');p.add_argument('--port',type=int,default=8766);p.add_argument('--output',type=Path,default=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031/technical-guide/verification-latest.json'));a=p.parse_args()
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');names=['20260827_151638','20260911_151539','20260914_111154'];checks=[];sessions=[]
def check(name,passed,detail):checks.append(dict(name=name,status='PASS' if passed else 'FAIL',detail=detail))
for name in names:
 D=R/'datasets'/name;ts=np.array(json.loads((D/'timestamps.json').read_text()));poses=np.loadtxt(D/'pose/poses.txt').reshape(-1,4,4);report=json.loads((R/'maps'/name/'end-to-end-report.json').read_text());manifest=json.loads((D/'manifest.json').read_text());rows=list(csv.DictReader((R/'maps'/name/'object-descriptions.csv').open()));missing=[(i,r) for i,r in enumerate(rows,2) if r['description'].strip().lower() in ('','unknown') or r['description'].startswith('label_')]
 check(name+':input_counts',len(ts)==len(poses)==report['processed_frames']==report['native_fused_inputs']==manifest['frames'],dict(frames=len(ts),fused=report['native_fused_inputs']))
 check(name+':source_links',all((D/k/f'{i:06d}.{ext}').is_file() for i in range(len(ts)) for k,ext in [('rgb','png'),('depth','npy')]),'All selected RGB/depth sources resolve, including reused older directories')
 rot=poses[:,:3,:3];check(name+':pose_matrix',bool(np.all(np.diff(ts)>0) and np.isfinite(poses).all() and np.max(np.abs(rot@rot.transpose(0,2,1)-np.eye(3)))<1e-5 and np.max(np.abs(np.linalg.det(rot)-1))<1e-5),'Strict camera timestamps, finite homogeneous poses, orthonormal rotation; not pose accuracy')
 check(name+':description_count',len(rows)==report['object_nodes'] and len(rows)-len(missing)==report['described_object_nodes'],'CSV and saved report agree; this checks statistics, not that descriptions are correct')
 examples=[]
 for line,r in missing[:4]:
  val=int(r['node_id']);examples.append(dict(csv_line=line,node_id=r['node_id'],symbol=chr(val>>56)+'('+str(val&((1<<56)-1))+')',semantic_id=r['semantic_id'],description=r['description'],position_m=[float(r[k]) for k in ['x_m','y_m','z_m']]))
 raw=json.loads((R/'maps'/name/'dsg.json').read_text());objects=[n for n in raw['nodes'] if n['attributes'].get('type')=='KhronosObjectAttributes'];moving=[n for n in objects if n['attributes'].get('trajectory_positions') and n['attributes'].get('trajectory_timestamps')]
 session=dict(session=name,frames=len(ts),objects=len(rows),described_objects=len(rows)-len(missing),objects_without_description=len(missing),coverage_percent=round(100*(len(rows)-len(missing))/len(rows),2),missing_examples=examples,pending_prompted_ids=report['semantic_drain']['pending_prompted_ids'],semantic_finished=report['semantic_drain']['finished'],camera_z_span_m=float(np.ptp(poses[:,2,3])),object_attribute_nodes_including_background=len(objects),nodes_with_nonempty_dynamic_trajectory=len(moving),native_objects_with_intervals=sum(bool(n['attributes'].get('first_observed_ns')) for n in objects));sessions.append(session);del raw,objects,moving;gc.collect();print(name,'checked',flush=True)
index=json.loads((R/'temporal-index/records.json').read_text());ids={r['id']:r for r in index};check('time_index',len(ids)==len(index) and all(r['session_id'] in names and r['observation_intervals'] and all(i['start_local'].startswith(r['capture_date']) and i['end_local'].startswith(r['capture_date']) for i in r['observation_intervals']) for r in index),dict(records=len(index),with_observation_intervals=sum(bool(r['observation_intervals']) for r in index),unreliable_positions=sum(not r['position_supported'] for r in index)))
merged=json.loads((R/'merged/merge-report.json').read_text());check('merged_graph_recorded_validation',merged['native_loader_valid'] and merged['node_ids_unique'] and merged['all_edge_endpoints_valid'],dict(nodes=merged['nodes'],edges=merged['edges'],note='Reads saved native validation; does not rerun a 919MiB native load'))
height=json.loads((R/'mesh-height-validation.json').read_text());geometry={k:{key:v for key,v in item.items() if key!='measurements'} for k,item in height.items()};registration=json.loads((R/'session-registration.json').read_text());live={}
if a.live:
 base='http://127.0.0.1:'+str(a.port)
 try:
  health=requests.get(base+'/api/status',timeout=5).json();live['health']=health;check('live_health',health.get('sessions')==names and health.get('local_llm_ready') and health.get('mode')=='temporal',health)
  for title,payload in [('three_date_glass_doors',dict(question='对比历史和最新录制中的玻璃门',search_text='glass door')),('unsupported_date',dict(question='9月10日的玻璃门在哪里？')),('unsupported_floor',dict(question='最新录制中玻璃门在第几层？'))]:
   start=time.monotonic();res=requests.post(base+'/api/query',json=payload,timeout=120);body=res.json();live[title]=dict(http_status=res.status_code,elapsed_s=time.monotonic()-start,response=body)
   if title=='three_date_glass_doors':passed=res.status_code==200 and {s.split(':')[0] for s in body.get('selected_evidence_ids',[])}==set(names) and all(s in ids for s in body.get('selected_evidence_ids',[]))
   elif title=='unsupported_date':passed=res.status_code==400
   else:passed=res.status_code==200 and not body.get('selected_evidence_ids') and not body.get('candidates') and '无法回答' in body.get('answer','')
   check('live_'+title,passed,dict(status=res.status_code,ids=body.get('selected_evidence_ids',[])))
  chosen=next(r for r in index if r['session_id']==names[-1] and r.get('nearby_frame_index') is not None);f=requests.get(base+'/frame',params=dict(session=chosen['session_id'],index=chosen['nearby_frame_index']),timeout=10);v=requests.get(base+'/video/'+names[-1]+'.mp4',headers={'Range':'bytes=0-1023'},timeout=10);check('live_source_frame_video',f.status_code==200 and f.content.startswith(b'\x89PNG') and v.status_code==206 and len(v.content)==1024,'PNG source image and video byte range work; human appearance check still required')
 except Exception as e:check('live_access',False,str(e))
result=dict(checked_local=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),checks=checks,functional_checks_passed=all(c['status']=='PASS' for c in checks),sessions=sessions,geometry_consistency=geometry,registration=registration,live=live,accuracy_not_evaluated=['Human-labelled semantic accuracy/recall','Ground-truth camera/object poses and absolute geometric accuracy','Cross-date physical object identity and dynamic trajectory correctness','Paper benchmark and comparable single-GPU runtime'],scope='PASS means functional/source consistency only. Known semantic gaps and geometry residuals are reported separately; no all-clear quality claim.')
a.output.parent.mkdir(exist_ok=True,parents=True);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(dict(report=str(a.output),checks=len(checks),functional_checks_passed=result['functional_checks_passed'],missing_objects=[s['objects_without_description'] for s in sessions],dynamic_trajectory_nodes=[s['nodes_with_nonempty_dynamic_trajectory'] for s in sessions]),ensure_ascii=False));raise SystemExit(0 if result['functional_checks_passed'] else 1)
