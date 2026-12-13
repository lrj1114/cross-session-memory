"""Explicit local review writes. No external notification or robot actions."""
import json,time,uuid
from pathlib import Path
from patrol_memory import MemoryStore,ROOT,stamp
BASE=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031')

def review(payload):
 if not isinstance(payload,dict):raise ValueError('object expected')
 action=payload.get('action');store=MemoryStore(ROOT/'real-memory.sqlite');cp=payload.get('checkpoint','');reviewer=str(payload.get('reviewer','')).strip();now=time.time()
 if cp not in ['parking_fire_candidate','entrance_fire_candidate']:raise ValueError('select a defined candidate checkpoint')
 if not reviewer or len(reviewer)>100:raise ValueError('reviewer required')
 concept=payload.get('concept','fire_extinguisher')
 if concept not in ['fire_extinguisher','fire_hydrant']:raise ValueError('invalid equipment class')
 if action=='confirm_rule':
  source=str(payload.get('source','')).strip()
  if not source or len(source)>1000:raise ValueError('explain the confirmed baseline source')
  expected=payload.get('expected_count')
  # Rules take effect now. A historical observation cannot become a live change alert.
  e=dict(id='review-rule:'+uuid.uuid4().hex,kind='rule',event_time=now,available_at=now,checkpoint=cp,visit='manual_baseline',payload=dict(concept=concept,expected_count=expected,confirmed=True,source=source,reviewer=reviewer,baseline_mode='manual_configuration_not_learned'))
 elif action=='review_count':
  sid=payload.get('session_id','');frame=payload.get('frame_index')
  if sid not in ['20260827_151638','20260911_151539','20260914_111154']:raise ValueError('unknown recording')
  if not isinstance(frame,int) or isinstance(frame,bool):raise ValueError('integer frame required')
  ts=json.loads((BASE/'datasets'/sid/'timestamps.json').read_text())
  if not 0<=frame<len(ts) or not (BASE/'datasets'/sid/'rgb'/f'{frame:06d}.png').exists():raise ValueError('frame outside recording')
  for key in ['complete_view','occluded']:
   if not isinstance(payload.get(key),bool):raise ValueError('explicit visibility checks required')
  e=dict(id='review-count:'+uuid.uuid4().hex,kind='count_sample',event_time=ts[frame],available_at=now,checkpoint=cp,visit=sid,payload=dict(concept=concept,count=payload.get('count'),physical_count_verified=True,complete_view=payload['complete_view'],occluded=payload['occluded'],source='explicit human review through local form; checkpoint association asserted by reviewer',reviewer=reviewer,evidence=dict(session_id=sid,frame_index=frame)))
 else:raise ValueError('unknown review action')
 store.append(e);result=dict(event=e,external_message_sent=False,robot_command_sent=False)
 if action=='review_count':result['decision']=store.record_decision(cp,e['visit'],now,concept)
 return result
