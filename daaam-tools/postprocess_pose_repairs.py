"""Finish and promote only complete, depth-checked replacement maps; journal old versions."""
from pathlib import Path
import json,subprocess,sys,time,shutil,yaml,traceback
from datetime import datetime
from zoneinfo import ZoneInfo
B=Path('/home/jialianzheng');R=B/'daaam-runtime/pose-repair-20261111';W=B/'daaam-runtime/all-sessions-20261106';T=B/'daaam-tools';G=B/'daaam-runtime/multi-session-20261031/technical-guide';plan=json.loads((R/'repair-plan.json').read_text());pending=set(plan);receipts=[]
def save(p,d):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(d,ensure_ascii=False,indent=2));q.replace(p)
def publish():
 rows=[]
 for sid,job in plan.items():
  row={'session_id':sid,'trial':job['trial'],'dataset':job['dataset'],'mapping':job['mapping'],'stage':'waiting','promoted':any(r['session_id']==sid for r in receipts)}
  for f,k in [(Path(job['trial'])/'repair-report.json','repair'),(Path(job['trial'])/'depth-comparison.json','depth'),(Path(job['mapping'])/'status.json','mapping_status'),(Path(job['mapping'])/'map/progress.json','mapping_progress')]:
   if f.exists():row[k]=json.loads(f.read_text())
  if row['promoted']:row['stage']='complete'
  elif row.get('mapping_status'):row['stage']=row['mapping_status']['stage']
  rows.append(row)
 d={'updated_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),'rows':rows,'completed':len(receipts),'total':5,'original_maps_retained':True,'absolute_accuracy_accepted':False};save(R/'status.json',d);save(G/'五期位姿修复状态.json',d)
def call(cmd,log):
 with (R/log).open('a') as f:subprocess.run(list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT,check=True,timeout=3600)
publish();deadline=time.monotonic()+7200
while pending:
 if time.monotonic()>deadline:raise TimeoutError('Bounded repair postprocessing wait exceeded; inspect durable status')
 for sid in list(sorted(pending)):
  job=plan[sid];mapping=Path(job['mapping']);trial=Path(job['trial']);resultfile=mapping/'result.json'
  st=mapping/'status.json'
  if st.exists() and json.loads(st.read_text())['stage']=='failed':raise RuntimeError('Full map failed for '+sid+': '+json.loads(st.read_text())['error'])
  if not resultfile.exists():continue
  try:
   repair=json.loads((trial/'repair-report.json').read_text());depth=json.loads((trial/'depth-comparison.json').read_text());assert repair['repair_gate_passed'] and depth['independent_depth_screen_passed'];result=json.loads(resultfile.read_text());assert result['frame_counts_passed'] and result['semantic_drain']['finished'] and result['final_semantic_accounting']['all_prompted_ids_have_response']
   sem=R/sid/'semantics';sem.mkdir(exist_ok=True);old=B/'daaam-runtime/performance-completion-20261030'
   if not (sem/'features-report.json').exists():call([sys.executable,T/'prepare_scene_features.py','--source',mapping/'map','--output',sem,'--device','cuda:2'],sid+'-features.log')
   if not (sem/'clustered_dsg.json').exists():
    cfg=yaml.safe_load((old/'cluster-config.yaml').read_text());cfg.update(src_path=str(sem/'dsg_updated.json'),dst_path=str(sem/'clustered_dsg.json'));(sem/'cluster-config.yaml').write_text(yaml.safe_dump(cfg));call([old/'native-build/cluster_places',sem/'cluster-config.yaml'],sid+'-clustering.log')
   if not (sem/'hierarchical_dsg.json').exists():call([old/'native-build/build_hierarchy',sem/'clustered_dsg.json',sem/'hierarchical_dsg.json',old/'building-only.yaml'],sid+'-hierarchy.log')
   if not (sem/'hierarchy-report.json').exists():call([sys.executable,T/'summarize_local_regions.py','--root',sem,'--llm'],sid+'-summaries.log')
   statusfile=W/sid/'status.json';previous=json.loads(statusfile.read_text());completedfile=W/sid/'completed.json';previous_completed=json.loads(completedfile.read_text());save(R/sid/'previous-batch-status.json',previous);save(R/sid/'previous-completed.json',previous_completed)
   name='全期地图-'+sid+'.html';backup=G/('全期地图-'+sid+'-位姿修复前.html')
   if not backup.exists():shutil.copy2(G/name,backup)
   shutil.copy2(mapping/'map/map-viewer.html',G/name);shutil.copy2(mapping/'map/map-viewer.html',G/('全期地图-'+sid+'-位姿修复后.html'))
   final={'session_id':sid,'selected_pose_method':'droid_repaired','map_result':result,'hierarchy':json.loads((sem/'hierarchy-report.json').read_text()),'map_url':'/guide/'+name,'input_frames':result['input_frames'],'pose_selection_is_heuristic':True,'independent_quality_acceptance':False,'cross_session_registration_complete':False,'production_index_modified':False,'repair_report':str(trial/'repair-report.json'),'depth_comparison_report':str(trial/'depth-comparison.json'),'selected_dataset':job['dataset'],'previous_completed':str(R/sid/'previous-completed.json')};save(R/sid/'completed.json',final);save(completedfile,final)
   previous.update(stage='complete',updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),map_frames=result['input_frames'],map_root=str(mapping/'map'),map_url='/guide/'+name,main_loop_fps=result['main_loop_fps'],selected_pose_method='droid_repaired',selected_dataset=job['dataset'],local_pose_repair_complete=True,repair_report=str(trial/'repair-report.json'));save(statusfile,previous)
   receipts.append({'session_id':sid,'map_root':str(mapping/'map'),'previous_map_root':json.loads((R/sid/'previous-batch-status.json').read_text())['map_root'],'dataset':job['dataset'],'repair_report':str(trial/'repair-report.json'),'depth_report':str(trial/'depth-comparison.json'),'old_viewer':'/guide/'+backup.name,'new_viewer':'/guide/'+name,'frames':result['input_frames']});save(R/'promotion-receipts.json',receipts);pending.remove(sid);publish();print(sid,'rebuilt_and_promoted',flush=True)
  except Exception as e:save(R/sid/'postprocess-error.json',{'error':str(e),'traceback':traceback.format_exc()});raise
 publish();time.sleep(10 if pending else 0)
summary=json.loads((W/'summary.json').read_text());summary['rows']=[json.loads((W/r['session_id']/'status.json').read_text()) for r in summary['rows']];summary.update(updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),complete=26,failed=0,running=0,worker_running=False,repaired_batch_maps_promoted=5);save(W/'summary.json',summary);save(G/'全期批量建图状态.json',summary)
versions={r['session_id']:{'dataset':r.get('selected_dataset',str(W/r['session_id']/'droid-dataset')),'mapping':str(Path(r['map_root']).parent),'map_root':r['map_root']} for r in summary['rows']};save(R/'current-versions.json',versions);save(W/'current-versions.json',versions);publish();print('All five replacement versions completed',flush=True)
