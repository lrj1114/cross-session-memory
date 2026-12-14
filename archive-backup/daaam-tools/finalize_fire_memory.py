"""Persist actual model-derived counts and comparisons without marking them human-verified."""
import json,hashlib
from pathlib import Path
from patrol_memory import MemoryStore,canonical
ROOT=Path('/home/jialianzheng/daaam-runtime/fire-vision-20261103');summary=json.loads((ROOT/'summary.json').read_text());history=json.loads((ROOT/'checkpoint-history.json').read_text());known=summary.get('available_at');assert known,'Finish alignment before exporting memory'
store=MemoryStore(ROOT/'automatic-memory-final.sqlite');all_ids=[];timestamps={}
def append(event):
 with store.connect() as c:previous=c.execute('SELECT * FROM events WHERE id=?',(event['id'],)).fetchone()
 if previous:
  if any(previous[k]!=event[k] for k in ['kind','event_time','checkpoint','visit']) or previous['payload']!=canonical(event['payload']):raise ValueError('immutable final evidence changed; use a new version')
  return False
 return store.append(event)
for cp in history:
 ids={}
 for v in cp['visits']:
  sid=v['session_id'];frame=v['reference_frame'];timestamps.setdefault(sid,json.loads((ROOT.parent/'multi-session-20261031/datasets'/sid/'timestamps.json').read_text()));concept=v['concepts'][0] if len(v['concepts'])==1 else None;cid='auto-count:'+v['visit'];ids[v['visit']]=cid;all_ids.append(cid)
  payload=dict(description=f'Automatic real-video fire equipment count candidate {v["count"]}; qualified={v["qualified"]}; not human verified',count=v['count'],source='Grounding DINO + tracked co-observation + DAM + crop crosscheck',physical_count_verified=False,complete_view=v['qualified'],occluded=False,concept=concept,automatic_qualified=v['qualified'],evidence=dict(session_id=sid,frame_index=frame),model_evidence_frames=v['evidence_frames'],maximum_coobserved_count=v['max_seen_count'],position_m=v['center_m'],count_not_track_sum=True)
  kind='count_sample' if concept else 'observation';append(dict(id=cid,kind=kind,event_time=v['last_observed_at'],available_at=known,checkpoint=cp['checkpoint_id'],visit=v['visit'],payload=payload))
  for i in v['evidence_frames']:
   append(dict(id=f'auto-frame:{v["visit"]}:{i}',kind='observation',event_time=timestamps[sid][i],available_at=known,checkpoint=cp['checkpoint_id'],visit=v['visit'],payload=dict(description=payload['description'],evidence=dict(session_id=sid,frame_index=i),source='real model count evidence',track_ids=v['raw_track_ids'],concept=concept)))
 for comparison in cp['comparisons']:
  current=next(v for v in cp['visits'] if v['visit']==comparison['current_visit']);p=dict(status=comparison['status'],reason=comparison['reason'],expected_count=comparison['baseline_count'],observed_count=comparison['current_count'],rule_id=None,evidence_ids=[ids[x] for x in [comparison['baseline_visit'],comparison['current_visit']]],baseline_status='empirical_observation_not_permanent_normality',comparison=comparison)
  append(dict(id='auto-comparison:'+hashlib.sha256(canonical(comparison).encode()).hexdigest()[:20],kind='decision',event_time=current['last_observed_at'],available_at=known,checkpoint=cp['checkpoint_id'],visit=current['visit'],payload=p))
report=dict(real_automatic_count_records=len(all_ids),state_events=store.state(known)['event_count'],real_comparisons=sum(len(c['comparisons']) for c in history),human_verified_counts=0,confirmed_semantic_norms=0,synthetic_events_imported=0,available_at=known,db=str(store.path));(ROOT/'memory-export.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(report)
