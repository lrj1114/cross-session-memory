"""Finish the two isolated recovery runs; promote only verified complete outputs."""
from pathlib import Path
import json,sys,subprocess,shutil,time,traceback,yaml
from datetime import datetime
from zoneinfo import ZoneInfo
B=Path('/home/jialianzheng');R=B/'daaam-runtime';W=R/'all-sessions-20261106';T=B/'daaam-tools';G=R/'multi-session-20261031/technical-guide';out=R/'recovery-quality-20261110'
def atomic(p,d):
 q=p.with_suffix('.tmp');q.write_text(json.dumps(d,ensure_ascii=False,indent=2));q.replace(p)
def call(cmd,log):
 with (out/log).open('a') as f:subprocess.run(list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT,check=True,timeout=3600)
for sid in ['20260821_093123','20260827_093335']:
 try:
  root=W/sid;mapping=root/'mapping-2';deadline=time.monotonic()+2400
  while not (mapping/'result.json').exists():
   st=json.loads((mapping/'status.json').read_text())
   if st['stage']=='failed':raise RuntimeError(st['error'])
   if time.monotonic()>deadline:raise TimeoutError('Recovery result wait exceeded')
   time.sleep(10)
  result=json.loads((mapping/'result.json').read_text());assert result['frame_counts_passed'] and result['semantic_drain']['finished'] and result['final_semantic_accounting']['all_prompted_ids_have_response']
  sem=root/'semantics';sem.mkdir(exist_ok=True);old=R/'performance-completion-20261030'
  if not (sem/'features-report.json').exists():call([sys.executable,T/'prepare_scene_features.py','--source',mapping/'map','--output',sem,'--device','cuda:1'],sid+'-features.log')
  if not (sem/'clustered_dsg.json').exists():
   cfg=yaml.safe_load((old/'cluster-config.yaml').read_text());cfg.update(src_path=str(sem/'dsg_updated.json'),dst_path=str(sem/'clustered_dsg.json'));(sem/'cluster-config.yaml').write_text(yaml.safe_dump(cfg));call([old/'native-build/cluster_places',sem/'cluster-config.yaml'],sid+'-regions.log')
  if not (sem/'hierarchical_dsg.json').exists():call([old/'native-build/build_hierarchy',sem/'clustered_dsg.json',sem/'hierarchical_dsg.json',old/'building-only.yaml'],sid+'-hierarchy.log')
  if not (sem/'hierarchy-report.json').exists():call([sys.executable,T/'summarize_local_regions.py','--root',sem,'--llm'],sid+'-summaries.log')
  name='全期地图-'+sid+'.html';shutil.copy2(mapping/'map/map-viewer.html',G/name)
  data=root/'droid-dataset';final={'session_id':sid,'selected_pose_method':'droid','map_result':result,'hierarchy':json.loads((sem/'hierarchy-report.json').read_text()),'map_url':'/guide/'+name,'input_frames':result['input_frames'],'raw_rgbd_frames':len(json.loads((root/'rgbd/timestamps.json').read_text())),'pose_selection_is_heuristic':True,'independent_quality_acceptance':False,'cross_session_registration_complete':False,'production_index_modified':False,'recovery':'Object extraction pool drain/join and final-access counter fix; original failure artifacts retained'};atomic(root/'completed.json',final)
  previous=json.loads((root/'status.json').read_text());atomic(out/(sid+'-previous-status.json'),previous);previous.update(stage='complete',updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),map_frames=result['input_frames'],map_root=str(mapping/'map'),map_url=final['map_url'],main_loop_fps=result['main_loop_fps'],recovery_validated=True);previous.pop('error',None);previous.pop('traceback',None);atomic(root/'status.json',previous)
  print(sid,'recovered_and_postprocessed',flush=True)
 except Exception as e:atomic(out/(sid+'-recovery-error.json'),{'error':str(e),'traceback':traceback.format_exc()});print(sid,'error',str(e),flush=True)
summary=json.loads((W/'summary.json').read_text());summary['rows']=[json.loads((W/r['session_id']/'status.json').read_text()) for r in summary['rows']];summary.update(updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),complete=sum(r['stage']=='complete' for r in summary['rows']),failed=sum(r['stage']=='failed' for r in summary['rows']),worker_running=False,running=0,finished=True);summary['all_recordings_completed']=summary['complete']==summary['recordings'];atomic(W/'summary.json',summary);atomic(G/'全期批量建图状态.json',summary)
