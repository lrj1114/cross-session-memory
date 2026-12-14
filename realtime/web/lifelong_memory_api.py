"""Read-only dated entity history backed by DAAAM observations and LT-Mem states."""
import json,sqlite3,hashlib
from pathlib import Path
from daaam_ltmem_bridge import OUTPUT,SOURCE
from web_paths import RUNTIME_ROOT, runtime_artifact

CATEGORY_ZH={'glass door':'玻璃门','door':'门','pillar':'柱子','pole':'杆柱','window':'窗户','sign':'标牌','bench':'长椅','bin':'垃圾桶','hydrant':'消防栓','extinguisher':'灭火器','planter':'花盆','tree':'树木','plant':'植物','static object':'静态物体（未细分）'}
def chinese_description(description):
 p=OUTPUT/'description-zh.json'
 cache=json.loads(p.read_text()) if p.exists() else {}
 entry=cache.get(hashlib.sha256((description or '').encode()).hexdigest())
 if entry is None:entry=next((v for v in cache.values() if v['original'].casefold()==(description or '').casefold()),{})
 return entry.get('zh','该描述正在翻译；可展开查看英文原文。')

VIEW_ROOT=RUNTIME_ROOT/'view-quality-20261105'
_VIEW_CACHE={}
def display_views():
 p=VIEW_ROOT/'views.json'
 if not p.exists():return {}
 stamp=p.stat().st_mtime_ns
 if _VIEW_CACHE.get('stamp')!=stamp:
  _VIEW_CACHE.update(stamp=stamp,records=json.loads(p.read_text())['records'])
 return _VIEW_CACHE['records']

class LifelongMemory:
 def __init__(self,root=None):
  self.root=Path(root) if root is not None else OUTPUT/'current' if (OUTPUT/'current').exists() else OUTPUT;self.loaded=None
 def load(self):
  p=self.root/'memory.json'
  if not p.exists():raise ValueError('Cross-session memory build not ready')
  stamp=p.stat().st_mtime_ns
  if stamp!=self.loaded:
   self.data=json.loads(p.read_text());self.loaded=stamp;self.catalogs=self.data['catalogs'];self.lookup={k:e for e,c in self.catalogs.items() for k in c['observation_ids']};self.sessions=self.data['manifest']['sessions'];self.by_session={s['session_id']:s for s in self.sessions};self.views={v['id']:v for v in json.loads((SOURCE/'object-views/records.json').read_text())}
  return self.data
 def session(self,value=None):
  self.load()
  if not value or value=='latest':return self.sessions[-1]['session_id']
  if value in self.by_session:return value
  for s in self.sessions:
   if value==s['capture_date']:return s['session_id']
  raise ValueError('Unknown recording date/session')
 def resolve(self,key):
  self.load()
  if key in self.catalogs:return key
  if key in self.lookup:return self.lookup[key]
  raise ValueError('Object has no supported static entity candidate; no identity inferred')
 def source(self,key):
  db=sqlite3.connect('file:'+str(self.root/'memory.sqlite3')+'?mode=ro',uri=True)
  try:
   row=db.execute('SELECT payload FROM observations WHERE id=?',(key,)).fetchone()
   if not row:raise ValueError('Unknown source observation')
   r=json.loads(row[0]);v=self.views.get(key,{})
   return {**{k:r.get(k) for k in ['id','session_id','capture_date','description','position_m','observation_intervals','first_observed_unix_s','last_observed_unix_s','layer','position_supported']},'frame_index':v.get('frame_index',r.get('nearby_frame_index')),'crop_available':bool(v.get('crop_path')),'image_provenance':v.get('mask_provenance'),'identity_verified':False,'description_zh':chinese_description(r.get('description')),'image_provenance_zh':'旧图按三维框内深度点重建，非原始跟踪掩码；可能破碎或与描述不一致','display_view':{k:val for k,val in display_views().get(key,{}).items() if k in ['proposal_accepted','status_zh','provenance_zh','source_resolution','context_bbox','segmentation_bbox','selection_margin']},'context_available':key in display_views()}
  finally:db.close()
 def history(self,key,as_of=None,allowed_sessions=None):
  eid=self.resolve(key);cut=self.session(as_of);allowed=set(allowed_sessions) if allowed_sessions is not None else set(self.by_session)
  ids=[k for k in self.catalogs[eid]['observation_ids'] if k.split(':')[0]<=cut and k.split(':')[0] in allowed];rows=[self.source(k) for k in sorted(ids)]
  transitions=[t for t in self.data['transitions'] if t['entity_id']==eid and t['session_id']<=cut and t['session_id'] in allowed]
  history_scope_complete=all(k.split(':')[0] in allowed for k in self.catalogs[eid]['observation_ids'] if k.split(':')[0]<=cut)
  for t in transitions:
   assert t['identity_verified'] is False
  if not history_scope_complete:
   transitions=[dict(t,decision={'decision':'HISTORY_OUTSIDE_SELECTED_SCOPE'},event=None,change_decision=None,displacement_m=None,movement_threshold_m=None,visibility=None) for t in transitions]

  events=[{'session_id':t['session_id'],'capture_date':t['capture_date'],'native_event':(t['event']or{}).get('event_type'),'display_meaning':'首次录入记忆，不证明此前不存在' if (t['event']or{}).get('event_type')=='APPEAR' else '未确认位置变化' if (t['event']or{}).get('event_type')=='NONE' else '待核验的算法事件','decision':t['decision'],'change_decision':t['change_decision'],'displacement_m':t['displacement_m'],'movement_threshold_m':t['movement_threshold_m'],'visibility':t['visibility'],'verified':False,'source_observation_id':t['source_observation_id']} for t in transitions]
  snap=next(s for s in self.data['snapshots'] if s['session_id']==cut);live=[r for r in snap['memory']['Live'] if r['object_id'].startswith(eid+'_Session')] if history_scope_complete else []
  return {'entity_id':eid,'as_of_session':cut,'as_of_date':self.by_session[cut]['capture_date'],'identity_status':self.catalogs[eid]['identity_status'],'identity_verified':False,'observations':rows,'events':events,'last_observed_state':rows[-1] if rows else None,'selected_session_status':'observed' if any(r['session_id']==cut for r in rows) else 'not_reobserved_or_unknown','absence_confirmed':False,'native_live_memory':live,'location_hypotheses':{k:t['hypotheses'] for k,t in snap.get('native_state',{}).get('tracks',{}).items() if t['metadata']['semantic_label']==eid and history_scope_complete},'hypotheses':[{k:v for k,v in t.items() if k in ['source_observation_id','decision','change_decision']} for t in transitions if t['decision'].get('update_action')=='MULTI_HYP'],'limitations':['候选物理身份尚未人工确认','未重观测不等于消失','APPEAR为首次录入，不证明现实中新出现','最新仅指已加载录制；不是今天现场','离线候选目录，不是严格在线因果评测']}
 def compare(self,key,first,last,allowed_sessions=None):
  a=self.session(first);b=self.session(last)
  if a>b:raise ValueError('from_session must not be after to_session')
  if allowed_sessions is not None and (a not in allowed_sessions or b not in allowed_sessions):raise ValueError('Comparison outside selected sessions')
  h=self.history(key,b,allowed_sessions);left=[r for r in h['observations'] if r['session_id']==a];right=[r for r in h['observations'] if r['session_id']==b]
  return {'entity_id':h['entity_id'],'from_session':a,'to_session':b,'before':left,'after':right,'status':'candidate_comparison' if left and right else 'insufficient_reobservation_evidence','events':[e for e in h['events'] if a<e['session_id']<=b],'identity_verified':False,'confirmed_change':False,'counts_are_physical_instances':False,'warning':'没有后期观测时返回证据不足，不自动判定减少/消失；片段不作为实物数量。'}
 def entities(self,query='',as_of=None,linked_only=True,limit=50):
  self.load();cut=self.session(as_of);rows=[]
  query=query.strip()
  fire_only=query in ['消防器材','消防设备','fire equipment']
  query=next((en for en,zh in CATEGORY_ZH.items() if query==zh),query)
  for eid,c in self.catalogs.items():
   if linked_only and len(c['observation_ids'])<2:continue
   ids=[i for i in c['observation_ids'] if i.split(':')[0]<=cut]
   if not ids:continue
   transitions=[t for t in self.data['transitions'] if t['entity_id']==eid and t['session_id']<=cut];descs=[self.views[i]['description'] for i in ids]
   if fire_only and not any(t['category'] in ['hydrant','extinguisher'] for t in transitions):continue
   if query and not fire_only and query.casefold() not in (' '.join(descs)+' '+eid+' '+' '.join(t['category'] for t in transitions)).casefold():continue
   rows.append({'entity_id':eid,'description':descs[0],'category':transitions[0]['category'] if transitions else None,'category_zh':CATEGORY_ZH.get(transitions[0]['category'],'待核对物体') if transitions else '待核对物体','recorded_dates':[self.by_session[i.split(':')[0]]['capture_date'] for i in sorted(ids)],'observations':len(ids),'identity_status':c['identity_status'],'identity_verified':False,'last_observation_id':sorted(ids)[-1]})
  return {'entities':rows[:max(1,min(int(limit),200))],'total_matching':len(rows),'as_of_session':cut,'manifest':self.data['manifest']}
 def evidence(self,key,kind):
  self.load()
  if key not in self.lookup:raise ValueError('Unknown observation')
  field={'context':'context_path','segmentation':'segmentation_path'}.get(kind)
  if field is None:raise ValueError('Unknown evidence type')
  row=display_views().get(key,{})
  if not row.get(field):raise ValueError('No accepted evidence for this observation')
  path=runtime_artifact(row[field]).resolve()
  if VIEW_ROOT.resolve() not in path.parents or not path.is_file():raise ValueError('Invalid evidence path')
  return path
 def crop(self,key):
  self.load();v=self.views.get(key,{})
  if key not in self.lookup or not v.get('crop_path'):raise ValueError('No object crop')
  p=runtime_artifact(v['crop_path']).resolve();base=(SOURCE/'object-views').resolve()
  if base not in p.parents or not p.is_file():raise ValueError('Invalid crop path')
  return p

MEMORY=LifelongMemory()
def lifelong_get(path,query):
 one=lambda key,default='':query.get(key,[default])[0]
 if path=='/api/lifelong/runtime-status':
  root=RUNTIME_ROOT/'integrity-fix-20261105'
  result={}
  for key,relative in [('full_integrity','full8213/status.json'),('native_change_backend','native-reconciliation300/continuation-status.json')]:
   p=root/relative
   result[key]=json.loads(p.read_text()) if p.exists() else {'stage':'not_started','completed':False}
  result['quality_verified']=False
  return result
 if path=='/api/lifelong/status':MEMORY.load();return MEMORY.data['manifest']
 if path=='/api/lifelong/entities':return MEMORY.entities(one('q'),one('as_of') or None,one('linked_only','1')=='1',int(one('limit','50')))
 if path=='/api/lifelong/history':return MEMORY.history(one('entity_id') or one('object_id'),one('as_of') or None)
 if path=='/api/lifelong/compare':return MEMORY.compare(one('entity_id') or one('object_id'),one('from'),one('to'))
 raise ValueError('Unknown lifelong memory API')
