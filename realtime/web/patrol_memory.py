"""Persistent, bitemporal patrol evidence and conservative count decisions.
No external notification or robot command is sent by this module.
"""
import hashlib,json,math,sqlite3,time
from pathlib import Path
from web_paths import RUNTIME_ROOT

ROOT=RUNTIME_ROOT/'patrol-memory-20261102'

def canonical(value):
 return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)

def stamp(value):
 if isinstance(value,bool):raise ValueError('invalid timestamp')
 value=float(value)
 if not math.isfinite(value) or value<0:raise ValueError('invalid timestamp')
 return value

class MemoryStore:
 def __init__(self,path):
  self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
  with self.connect() as c:
   c.execute('CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY,kind TEXT NOT NULL,event_time REAL NOT NULL,available_at REAL NOT NULL,checkpoint TEXT NOT NULL,visit TEXT NOT NULL,payload TEXT NOT NULL)')
   c.execute('CREATE INDEX IF NOT EXISTS causal_events ON events(available_at,event_time,checkpoint)')
 def connect(self):
  c=sqlite3.connect(self.path,timeout=30);c.row_factory=sqlite3.Row;c.execute('PRAGMA journal_mode=WAL');return c
 def append(self,event):
  e=dict(event);e['event_time']=stamp(e['event_time']);e['available_at']=stamp(e['available_at'])
  if e['available_at']<e['event_time']:raise ValueError('evidence cannot be available before observation')
  for k in ['id','kind','checkpoint','visit']:
   if not isinstance(e.get(k),str) or not e[k]:raise ValueError('missing event field '+k)
  payload=e['payload'];self.validate(e);values=(e['id'],e['kind'],e['event_time'],e['available_at'],e['checkpoint'],e['visit'],canonical(payload))
  with self.connect() as c:
   old=c.execute('SELECT * FROM events WHERE id=?',(e['id'],)).fetchone()
   if old:
    if tuple(old)!=values:raise ValueError('conflicting immutable event ID: '+e['id'])
    return False
   c.execute('INSERT INTO events VALUES(?,?,?,?,?,?,?)',values)
  return True
 @staticmethod
 def validate(e):
  p=e['payload'];kind=e['kind']
  if kind not in ['observation','rule','count_sample','decision','notification','robot_task']:raise ValueError('unknown event kind')
  if kind=='rule':
   if not isinstance(p.get('expected_count'),int) or isinstance(p['expected_count'],bool) or p['expected_count']<0:raise ValueError('invalid expected count')
   if p.get('concept') not in ['fire_extinguisher','fire_hydrant']:raise ValueError('distinct fire concept required')
   if not isinstance(p.get('confirmed'),bool) or not p.get('source'):raise ValueError('explicit rule provenance required')
  if kind=='count_sample':
   if not isinstance(p.get('count'),int) or isinstance(p['count'],bool) or p['count']<0:raise ValueError('invalid physical count')
   for key in ['physical_count_verified','complete_view','occluded']:
    if not isinstance(p.get(key),bool):raise ValueError('explicit boolean quality flag required: '+key)
   if p.get('concept') not in ['fire_extinguisher','fire_hydrant']:raise ValueError('distinct fire concept required')
   if not p.get('evidence') or not p.get('source'):raise ValueError('count needs evidence and provenance')
   if p['physical_count_verified'] and not p.get('reviewer'):raise ValueError('verified count requires reviewer')
 def events(self,as_of=None,checkpoint=None,kind=None):
  t=stamp(time.time() if as_of is None else as_of);sql='SELECT * FROM events WHERE event_time<=? AND available_at<=?';args=[t,t]
  if checkpoint:sql+=' AND checkpoint=?';args.append(checkpoint)
  if kind:sql+=' AND kind=?';args.append(kind)
  sql+=' ORDER BY available_at,event_time,id'
  with self.connect() as c:rows=c.execute(sql,args).fetchall()
  return [dict(r,payload=json.loads(r['payload'])) for r in rows]
 def decide(self,checkpoint,visit,as_of,concept='fire_extinguisher'):
  t=stamp(as_of);rows=self.events(t,checkpoint);rules=[r for r in rows if r['kind']=='rule' and r['payload']['concept']==concept];samples=[r for r in rows if r['kind']=='count_sample' and r['visit']==visit and r['payload']['concept']==concept];obs=[r for r in rows if r['kind']=='observation' and r['visit']==visit and r['payload'].get('concept')==concept]
  rule=max(rules,key=lambda r:(r['event_time'],r['available_at'],r['id'])) if rules else None
  result=dict(checkpoint=checkpoint,visit=visit,as_of=t,concept=concept,status='uncertain_not_observed',observed_count=None,expected_count=rule['payload']['expected_count'] if rule else None,evidence_ids=[],rule_id=rule['id'] if rule else None,reason='没有足够的实物计数证据；不据此判断缺失',fragment_count=len(obs),physical_entities_deduced_from_fragment_count=False)
  if not samples:return result
  if not rule or not rule['payload']['confirmed']:
   result.update(status='needs_rule_confirmation',reason='常态规则尚未确认，不能依据候选数量判异常');return result
  # A normality rule learned later may review history, but cannot retroactively create a live alarm.
  eligible=[s for s in samples if s['event_time']>=rule['event_time']]
  if not eligible:
   result.update(status='retrospective_rule_only',reason='规则晚于此次观测建立；需新的巡检证据，不补发历史实时告警');return result
  # A reviewed revision of one frame replaces its earlier proposal, not a second view.
  distinct={}
  for sample in sorted(eligible,key=lambda r:(r['available_at'],r['id'])):distinct[canonical(sample['payload']['evidence'])]=sample
  recent=sorted(distinct.values(),key=lambda r:(r['event_time'],r['available_at'],r['id']))[-2:]
  # Two distinct frames with >=0.5s separation; bad latest view invalidates confirmation.
  result['evidence_ids']=[r['id'] for r in recent]
  if any(not r['payload']['complete_view'] or r['payload']['occluded'] for r in recent):
   result.update(status='uncertain_visibility',reason='最近证据视野不完整或被遮挡，不能判断器材减少');return result
  if any(not r['payload']['physical_count_verified'] for r in recent):
   result.update(status='needs_count_review',reason='实物计数未确认，片段或模型候选不能直接用作数量');return result
  evidence=[canonical(r['payload']['evidence']) for r in recent]
  if len(recent)<2 or len(set(evidence))<2 or recent[-1]['event_time']-recent[0]['event_time']<.5:
   result.update(status='insufficient_repeat_views',reason='需要至少两个相隔0.5秒的不同完整视图');return result
  if len({r['payload']['count'] for r in recent})!=1:
   result.update(status='inconsistent_counts',reason='最近两个视图计数不一致，需复查');return result
  count=recent[-1]['payload']['count'];expected=rule['payload']['expected_count'];status='normal' if count==expected else 'count_decrease' if count<expected else 'count_increase'
  result.update(status=status,observed_count=count,reason=f'两个经核对的完整视图计数为{count}，已确认规则要求{expected}；该结论为数量变化，不推断具体物体身份')
  return result
 def record_decision(self,checkpoint,visit,as_of,concept='fire_extinguisher'):
  result=self.decide(checkpoint,visit,as_of,concept);signature={k:v for k,v in result.items() if k!='as_of'};digest=hashlib.sha256(canonical(signature).encode()).hexdigest()[:24];did='decision:'+digest
  # A derived decision is not available before it was computed at the replay watermark.
  sources={r['id']:r for r in self.events(as_of,checkpoint)};ids=result['evidence_ids']+([result['rule_id']] if result['rule_id'] else []);refs=[sources[i] for i in ids if i in sources];event_time=max([r['event_time'] for r in refs] or [stamp(as_of)]);known=max([stamp(as_of)]+[r['available_at'] for r in refs])
  payload=dict(signature)
  with self.connect() as c:previous=c.execute('SELECT 1 FROM events WHERE id=?',(did,)).fetchone()
  if not previous:self.append(dict(id=did,kind='decision',event_time=event_time,available_at=known,checkpoint=checkpoint,visit=visit,payload=payload))
  if result['status'] in ['count_decrease','count_increase']:
   incident=hashlib.sha256(canonical([checkpoint,visit,concept,result['rule_id'],result['status'],result['observed_count']]).encode()).hexdigest()[:24]
   # New evidence for the same visit/count updates history, not duplicate delivery.
   for prefix,kind,payload in [
    ('local-notice:','notification',dict(decision_id=did,status='local_simulated_delivery',recipient='local_audit_only',external_message_sent=False,evidence_ids=result['evidence_ids'])),
    ('mock-revisit:','robot_task',dict(decision_id=did,task='revisit_and_recheck',adapter='mock',status='simulated_acknowledged',robot_command_sent=False,steps=['plan_to_checkpoint','reobserve','request_count_review'],evidence_ids=result['evidence_ids']))]:
    with self.connect() as c:exists=c.execute('SELECT 1 FROM events WHERE id=?',(prefix+incident,)).fetchone()
    if not exists:self.append(dict(id=prefix+incident,kind=kind,event_time=event_time,available_at=known,checkpoint=checkpoint,visit=visit,payload=payload))
  return dict(result,decision_id=did)
 def state(self,as_of=None,checkpoint=None):
  t=stamp(time.time() if as_of is None else as_of);rows=self.events(t,checkpoint);observations=[r for r in rows if r['kind']=='observation'];samples=[r for r in rows if r['kind']=='count_sample'];rules=[r for r in rows if r['kind']=='rule'];decisions=[r for r in rows if r['kind']=='decision']
  checkpoints=sorted({r['checkpoint'] for r in rows});summary=[]
  for cp in checkpoints:
   local=[r for r in rows if r['checkpoint']==cp];states=[r for r in decisions if r['checkpoint']==cp];verified=[r for r in samples if r['checkpoint']==cp and r['payload']['physical_count_verified'] and r['payload']['complete_view'] and not r['payload']['occluded']]
   summary.append(dict(checkpoint=cp,observation_fragments=sum(r['kind']=='observation' for r in local),visits=sorted({r['visit'] for r in local if r['kind'] in ['observation','count_sample']}),first_observed_at=min([r['event_time'] for r in local if r['kind'] in ['observation','count_sample']] or [0]),last_observed_at=max([r['event_time'] for r in local if r['kind'] in ['observation','count_sample']] or [0]),last_count_confirmed_at=max([r['event_time'] for r in verified] or [0]),latest_state=states[-1]['payload'] if states else None))
  return dict(as_of=t,event_count=len(rows),observation_count=len(observations),checkpoints=summary,rules=rules,count_samples=samples[-150:],state_history=decisions[-100:],notifications=[r for r in rows if r['kind']=='notification'][-100:],robot_tasks=[r for r in rows if r['kind']=='robot_task'][-100:],recent_observations=observations[-40:],limits=['Physical counts are distinct from object fragments','Historical descriptions are available only after export; this is not native online inference','Notifications and robot tasks are local simulations'])
 def search(self,text,as_of=None,checkpoint=None,limit=10):
  t=stamp(time.time() if as_of is None else as_of)
  if not isinstance(text,str) or not text.strip() or len(text)>200:raise ValueError('provide a short evidence keyword')
  limit=int(limit)
  if not 1<=limit<=50:raise ValueError('limit must be 1..50')
  aliases={'灭火器':'fire extinguisher','消防栓':'fire hydrant','长椅':'bench','玻璃门':'glass door','人':'person'}
  term=aliases.get(text.strip(),text.strip()).replace('\\','\\\\').replace('%','\\%').replace('_','\\_')
  sql="SELECT * FROM events WHERE kind='observation' AND event_time<=? AND available_at<=? AND json_extract(payload,'$.description') LIKE ? ESCAPE '\\'";args=[t,t,'%'+term+'%']
  if checkpoint:sql+=' AND checkpoint=?';args.append(checkpoint)
  sql+=' ORDER BY event_time DESC,id LIMIT ?';args.append(limit)
  with self.connect() as c:rows=c.execute(sql,args).fetchall()
  return [dict(r,payload=json.loads(r['payload'])) for r in rows]
