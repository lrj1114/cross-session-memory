"""Resumable CPU patrol-memory import and explicitly synthetic count replay."""
import argparse,collections,fcntl,hashlib,json,math,os,re,resource,statistics,sys,time,traceback
from pathlib import Path
from patrol_memory import MemoryStore,ROOT,canonical
BASE=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031')
INDEX=Path('/home/jialianzheng/daaam-runtime/improvements-20261102/multimodal-index')
def write(path,data):
 p=Path(path);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2));tmp.replace(p)
def concept(text):
 text=text.strip().lower()
 if re.match(r'^(?:a |an |the )?(?:red )?fire extinguisher\b',text):return 'fire_extinguisher'
 if re.match(r'^(?:a |an |the )?(?:red )?fire hydrant\b',text):return 'fire_hydrant'
 return 'other'
def checkpoint(row):
 p=row.get('position_m') or [1e6]*3
 if row.get('position_supported'):
  if math.hypot(p[0]+50.5,p[1]+66.4)<=6:return 'parking_fire_candidate'
  if math.hypot(p[0]-6.5,p[1]+3.3)<=7:return 'entrance_fire_candidate'
 return row['session_id']+':'+(row.get('nearest_semantic_region') or 'unassigned').split(':')[-1]
def run():
 ROOT.mkdir(exist_ok=True);lock=(ROOT/'job.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);started=time.monotonic();status=dict(status='running',stage='import',pid=os.getpid(),started_unix_s=time.time(),resume_supported=True)
 write(ROOT/'status.json',status);source=INDEX/'records.json';sha=hashlib.sha256(source.read_bytes()).hexdigest();manifest_path=ROOT/'input-manifest.json'
 if manifest_path.exists():
  manifest=json.loads(manifest_path.read_text());assert manifest['records_sha256']==sha,'Source changed: use a new work directory'
 else:
  manifest=dict(records_sha256=sha,source=str(source),import_known_at=time.time(),availability_policy='original descriptions available no earlier than post-session export; recovered descriptions no earlier than this import; not native stream timing');write(manifest_path,manifest)
 known=manifest['import_known_at'];rows=json.loads(source.read_text());sessions={s['session_id']:s for s in json.loads((INDEX/'sessions.json').read_text())};store=MemoryStore(ROOT/'real-memory.sqlite');durations=[];samples=[];fire=[];classification=collections.Counter()
 events=[]
 for row in rows:
  session=sessions[row['session_id']];t=row.get('first_observed_unix_s');t=t if t is not None and session['start_unix_s']<=t<=session['end_unix_s'] else session['end_unix_s'];available=max(t,known if row.get('semantic_repair_status') else session['end_unix_s']);c=concept(row['description']);cp=checkpoint(row)
  e=dict(id='map-observation:'+row['id'],kind='observation',event_time=t,available_at=available,checkpoint=cp,visit=row['session_id'],payload=dict(object_fragment_id=row['id'],concept=c,description=row['description'],position_m=row.get('position_m'),position_supported=row.get('position_supported',False),session_id=row['session_id'],frame_index=row.get('nearby_frame_index'),native_last_observed_unix_s=row.get('last_observed_unix_s'),identity_status='fragment_not_verified_physical_entity',evidence=dict(session_id=row['session_id'],frame_index=row.get('nearby_frame_index')),availability_basis='repair/import time' if row.get('semantic_repair_status') else 'assumed post-session export, actual historical export timestamp not retained'))
  events.append(e);classification[c]+=1
  if c!='other':fire.append(e)
 events.sort(key=lambda e:(e['available_at'],e['event_time'],e['id']))
 for i,e in enumerate(events):
  tick=time.perf_counter();store.append(e);durations.append((time.perf_counter()-tick)*1000)
  if i%200==0:
   visible=store.events(e['available_at']);assert all(r['available_at']<=e['available_at'] and r['event_time']<=e['available_at'] for r in visible);samples.append(dict(imported=i+1,watermark=e['available_at'],visible_events=len(visible)));status.update(imported=i+1,total=len(events));write(ROOT/'status.json',status);print('Imported',i+1,'/',len(events),flush=True)
 # Proposed counts from inspected RGB are NOT user-confirmed counts or autonomous detection.
 cp='parking_fire_candidate';s='20260914_111154';ts=json.loads((BASE/'datasets'/s/'timestamps.json').read_text())
 store.append(dict(id='candidate-rule:parking:2',kind='rule',event_time=known,available_at=known,checkpoint=cp,visit='candidate_baseline',payload=dict(concept='fire_extinguisher',expected_count=2,confirmed=False,source='Codex visual proposal from September 14 frames; not a learned or human-confirmed norm',reviewer='not_confirmed')))
 for i in [3580,3605,3620,3663]:
  store.append(dict(id=f'candidate-count:{s}:{i}',kind='count_sample',event_time=ts[i],available_at=known,checkpoint=cp,visit=s,payload=dict(concept='fire_extinguisher',count=2,physical_count_verified=False,complete_view=False,occluded=False,source='Codex visual proposal; visibility and count require user review',reviewer='not_human_verified',evidence=dict(session_id=s,frame_index=i))))
 real_decision=store.record_decision(cp,s,known);assert real_decision['status']=='needs_rule_confirmation';assert not store.state(known)['notifications']
 write(ROOT/'fire-review-queue.json',dict(records=fire,proposed_checkpoint=cp,proposed_expected_count=2,rule_confirmed=False,real_decision=real_decision,warning='72 keyword matches are not counts; strict subject gate excludes poster mentions; repeated fragments remain observations'))
 status.update(stage='synthetic_controls');write(ROOT/'status.json',status)
 demo=MemoryStore(ROOT/'controls-memory.sqlite');demo.append(dict(id='demo-rule',kind='rule',event_time=1,available_at=1,checkpoint='demo_fire',visit='baseline',payload=dict(concept='fire_extinguisher',expected_count=3,confirmed=True,source='synthetic fixture manually specified; not learned from real video',reviewer='fixture')))
 scenarios=[('normal',3,3,{},'normal'),('missing',2,2,{},'count_decrease'),('occluded',2,2,dict(occluded=True),'uncertain_visibility'),('not_visited',None,None,{},'uncertain_not_observed'),('unreviewed',2,2,dict(physical_count_verified=False),'needs_count_review'),('disagree',2,3,{},'inconsistent_counts'),('restored',3,3,{},'normal')]
 outcomes=[];latencies=[];trace=[]
 for k,(name,a,b,quality,expected) in enumerate(scenarios):
  t=10+k*10
  for j,count in enumerate([a,b]):
   if count is None:continue
   payload=dict(concept='fire_extinguisher',count=count,physical_count_verified=True,complete_view=True,occluded=False,source='synthetic_fixture_not_real_detection',reviewer='fixture',evidence=dict(synthetic_frame=f'{name}-{j}'));payload.update(quality)
   e=dict(id=f'control:{name}:{j}',kind='count_sample',event_time=t+j,available_at=t+j,checkpoint='demo_fire',visit=name,payload=payload);demo.append(e)
   assert not any(x['event_time']>t+j or x['available_at']>t+j for x in demo.events(t+j));trace.append(dict(watermark=t+j,event_id=e['id'],visible_event_count=len(demo.events(t+j))))
  tick=time.perf_counter();d=demo.record_decision('demo_fire',name,t+2);latencies.append((time.perf_counter()-tick)*1000);assert d['status']==expected,(d,expected);outcomes.append(dict(scenario=name,expected_status=expected,result=d,passed=True))
 # Persistence, causal filtering and no duplicate incident delivery on resume.
 assert len(demo.state(100)['notifications'])==1;assert len(demo.state(100)['robot_tasks'])==1
 assert len(MemoryStore(ROOT/'real-memory.sqlite').events(known))==len(store.events(known))
 checks=[]
 for t in [1,9,10,11,20,21,30,31,71,100]:
  q=time.perf_counter();snap=demo.state(t);latencies.append((time.perf_counter()-q)*1000);checks.append(dict(as_of=t,events=snap['event_count'],states=len(snap['state_history']),notifications=len(snap['notifications'])))
 write(ROOT/'control-results.json',dict(kind='synthetic_decision_controls_not_real_accuracy',scenarios=outcomes,causal_checkpoints=checks,replay_trace=trace,passed=len(outcomes),total=len(outcomes)))
 # Searchable evidence memory remains separate from the multimodal production index.
 query_times=[]
 for word in ['fire','door','bench','parking','person']:
  tick=time.perf_counter();store.search(word,known,limit=10);query_times.append((time.perf_counter()-tick)*1000)
 percent=lambda a,p:sorted(a)[min(len(a)-1,int((len(a)-1)*p))]
 elapsed=time.monotonic()-started;metrics=dict(real_observation_fragments=len(events),subject_classification=dict(classification),real_fire_observation_fragments=len(fire),human_verified_real_counts=0,real_confirmed_rules=0,real_anomaly_notifications=0,synthetic_scenarios_passed=len(outcomes),synthetic_scenarios_total=len(scenarios),synthetic_notifications=1,synthetic_mock_robot_receipts=1,elapsed_s=elapsed,import_ms_p50=percent(durations,.5),import_ms_p95=percent(durations,.95),decision_snapshot_ms_p95=percent(latencies,.95),keyword_search_ms_p95=percent(query_times,.95),own_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,database_bytes=sum(p.stat().st_size for p in ROOT.glob('*.sqlite*')),gpu_inference_used=False,performance_scope='CPU import, metadata rule decisions and SQLite reads; excludes vision models, mapping, physical robot and detector accuracy',future_evidence_policy=manifest['availability_policy'],real_checkpoints_are_spatial_proposals=True)
 write(ROOT/'metrics.json',metrics);write(ROOT/'real-state.json',store.state(known));write(ROOT/'controls-state.json',demo.state(100));write(ROOT/'import-watermarks.json',samples)
 status.update(status='complete',stage='offline_prototype_ready_pending_real_count_rule_review',imported=len(events),total=len(events),finished_unix_s=time.time(),metrics_file=str(ROOT/'metrics.json'),long_running_jobs_remain=False);write(ROOT/'status.json',status);print(json.dumps(metrics,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':
 try:run()
 except Exception:
  write(ROOT/'status.json',dict(status='failed',pid=os.getpid(),failed_unix_s=time.time(),resume_supported=True,error=traceback.format_exc()));raise
