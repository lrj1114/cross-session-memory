"""DAAAM -> unmodified LT-Mem memory/ReID/update adapter.
Perception stays DAAAM. Automatic identity proposals remain unverified hypotheses.
No identity/absence is invented from a missing detector result.
"""
from __future__ import annotations
import hashlib,json,os,re,sqlite3,sys,time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import requests
from web_paths import RUNTIME_ROOT, SCENE_ROOT

LT=Path(os.environ.get('LT_MEM_ROOT', Path.home()/'LT-Mem')).expanduser()
SOURCE=RUNTIME_ROOT/'improvements-20261102'
DATA=SCENE_ROOT
OUTPUT=RUNTIME_ROOT/'ltmem-integration-20261105'
sys.path.insert(0,str(LT))
from ltmem.models import Observation,Candidate,ReIDDecision,TrackState,LocationHypothesis,HypothesisSupport,DeltaEvent
from ltmem.memory_system import MemorySystem,MetaMemory,categorize_volatility
from ltmem.reid import ReIDScorer,ReIDArbiter
from ltmem.change_detection import ChangeDetector,ChangeDetectorInput,ChangeDetectionResult
from ltmem.memory_evolution import UpdatePolicy,run_update_stage,VolatilityPriorEstimator
from ltmem.memory_qa import memory_context

def serial(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if hasattr(x,'__dataclass_fields__'):return serial(asdict(x))
 if isinstance(x,dict):return {str(k):serial(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [serial(v) for v in x]
 return x

def export_native_state(memory):
 return serial({'tracks':memory.live.tracks,'structural_anchor_centers':memory.live.structural_anchor_centers,'events':memory.delta.events,'meta':asdict(memory.meta),'parameters':{k:getattr(memory,k) for k in ['hypothesis_merge_distance','hypothesis_promotion_margin','hypothesis_evidence_alpha','hypothesis_promotion_sessions']}})

def restore_native_state(state):
 memory=MemorySystem(**state['parameters']);memory.meta=MetaMemory(**state['meta']);memory.live.structural_anchor_centers={k:np.asarray(v,float) for k,v in state.get('structural_anchor_centers',{}).items()}
 for key,data in state['tracks'].items():
  data=dict(data);data['current_location']=tuple(data['current_location']);data['embedding']=None if data['embedding'] is None else np.asarray(data['embedding'],float);data['center_point']=None if data['center_point'] is None else np.asarray(data['center_point'],float);hypotheses=[]
  for raw in data.get('hypotheses',[]):
   raw=dict(raw);raw['location']=tuple(raw['location']);raw['support_start']=HypothesisSupport(**raw['support_start']) if raw.get('support_start') else None;hypotheses.append(LocationHypothesis(**raw))
  data['hypotheses']=hypotheses;memory.live.tracks[key]=TrackState(**data)
 for raw in state['events']:
  raw=dict(raw)
  for field in ['from_location','to_location']:
   if raw.get(field) is not None:raw[field]=tuple(raw[field])
  memory.delta.events.append(DeltaEvent(**raw))
 return memory

def category(text):
 for name,pattern in [('hydrant',r'\b(?:fire\s+)?hydrant\b'),('extinguisher',r'\bextinguisher\b'),('glass door',r'glass.*door|door.*glass'),('door',r'\bdoor\b'),('pillar',r'\bpillar|\bcolumn'),('pole',r'\bpole\b'),('window',r'\bwindow'),('sign',r'\bsign\b'),('bench',r'\bbench'),('bin',r'\bbin\b'),('extinguisher',r'\bextinguisher'),('planter',r'\bplanter'),('tree',r'\btree'),('plant',r'\bplant')]:
  if re.search(pattern,text,re.I):return name
 return 'static object'

class LocalChoiceRuntime:
 """LT-Mem select_choice protocol via existing local Qwen; no new model download."""
 def __init__(self,trace):
  self.session=requests.Session();self.session.trust_env=False;self.trace=trace;self.model='Qwen3-4B-Q4_K_M'
 def select_choice(self,prompt,choices):
  started=time.monotonic();payload={'model':self.model,'messages':[{'role':'system','content':'Choose only from the supplied choices. /no_think'},{'role':'user','content':prompt}], 'temperature':0,'max_tokens':80,'chat_template_kwargs':{'enable_thinking':False},'response_format':{'type':'json_schema','json_schema':{'name':'choice','strict':True,'schema':{'type':'object','properties':{'choice':{'type':'string','enum':list(choices)}},'required':['choice'],'additionalProperties':False}}}}
  r=self.session.post('http://127.0.0.1:8767/v1/chat/completions',json=payload,timeout=120);r.raise_for_status();body=r.json();choice=json.loads(body['choices'][0]['message']['content'])['choice'];assert choice in choices
  with self.trace.open('a') as f:f.write(json.dumps({'elapsed_s':time.monotonic()-started,'request':payload,'response':body},ensure_ascii=False)+'\n')
  return choice

class VisibilityEvidence:
 """Measured depth rays at the previous position; unavailable/occluded != absent."""
 def __init__(self):
  self.cache={};reg=json.loads((DATA/'session-registration.json').read_text());self.registration={x['session']:x for x in reg['sessions']}
 def dataset(self,sid):
  if sid not in self.cache:
   folder=DATA/'datasets'/sid;k=np.asarray(json.loads((folder/'camera_info.json').read_text())['intrinsics']);poses=np.loadtxt(folder/'pose/poses.txt').reshape(-1,4,4);self.cache[sid]=(folder,k,poses)
  return self.cache[sid]
 def check(self,sid,position,dimensions):
  reg=self.registration.get(sid,{});alignment_ok=(reg.get('registration')=='reference identity' or (reg.get('heldout_median_nn_m',1) <=.3 and reg.get('heldout_p90_nn_m',1)<=.6))
  result={'session_id':sid,'old_location_absent':None,'method':'local depth-ray visibility gate, not LT-Mem scene-points heuristic','alignment_gate_passed':alignment_ok,'frames':[],'human_validated':False}
  if not alignment_ok:result['reason']='registration gate not passed';return result
  folder,k,poses=self.dataset(sid);p=np.asarray(position,float);radius=max(.10,min(float(np.linalg.norm(dimensions)/2),2.0))
  cam=np.einsum('nji,nj->ni',poses[:,:3,:3],p-poses[:,:3,3]);z=cam[:,2];u=k[0,0]*cam[:,0]/np.maximum(z,1e-6)+k[0,2];v=k[1,1]*cam[:,1]/np.maximum(z,1e-6)+k[1,2]
  info=json.loads((folder/'camera_info.json').read_text());w,h=info['width'],info['height'];margin=k[0,0]*radius/np.maximum(z,.1)
  valid=np.flatnonzero((z>.3)&(z<8)&(u>margin+3)&(u<w-margin-3)&(v>margin+3)&(v<h-margin-3));ordered=sorted(valid,key=lambda i:((u[i]-w/2)**2+(v[i]-h/2)**2));chosen=[]
  for i in ordered:
   if all(abs(int(i)-j)>=10 for j in chosen):chosen.append(int(i))
   if len(chosen)==7:break
  free=0;occupied=0
  for i in chosen:
   path=folder/'depth'/f'{i:06d}.npy'
   if not path.exists():continue
   depth=np.load(path);x,y=int(round(u[i])),int(round(v[i]));patch=depth[y-2:y+3,x-2:x+3];values=patch[np.isfinite(patch)&(patch>.25)&(patch<8)]
   if len(values)<20:continue
   med=float(np.median(values));clear=bool(np.quantile(values,.1)>z[i]+radius+.20);blocked=bool(med<z[i]-radius-.20)
   free+=int(clear);occupied+=int(not clear and not blocked)
   result['frames'].append({'frame_index':i,'expected_center_depth_m':float(z[i]),'depth_median_m':med,'object_radius_bound_m':radius,'ray_clear_beyond_expected_object':clear,'foreground_occluded':blocked,'depth_path':str(path)})
  if free>=3:result['old_location_absent']=True
  elif occupied>=3:result['old_location_absent']=False
  result['reason']='measured free-space candidate' if free>=3 else 'insufficient free-space evidence; occupancy cannot identify the target'
  return result

def propose_catalog(rows,views,features,eligible,previous):
 """Recompute conservative proposals from all eligible dated observations.
 LT-Mem consumes the resulting named-target hypotheses; no target is ground truth.
 """
 from itertools import combinations
 from reconcile_session_entities import propose_pair
 row_index={row['id']:i for i,row in enumerate(rows)};byid={r['id']:r for r in rows};sessions=sorted({r['session_id'] for r in rows});links=[]
 for first,last in combinations(sessions,2):
  aa=[row_index[k] for k in sorted(eligible) if byid[k]['session_id']==first];bb=[row_index[k] for k in sorted(eligible) if byid[k]['session_id']==last]
  links.extend(propose_pair(aa,bb,rows,views,features['clip_visual_or_fallback'],features['sentence']))
 parent={k:k for k in eligible};dates={k:{byid[k]['session_id']} for k in eligible};old_lookup={k:e for e,c in previous.get('entities',{}).items() for k in c['observation_ids']};old_ids={k:{old_lookup[k]} if k in old_lookup else set() for k in eligible};accepted=[]
 def find(k):
  while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
  return k
 for link in sorted(links,key=lambda x:-x['score']):
  x,y=find(link['source']),find(link['target'])
  if x==y:accepted.append(link);continue
  if dates[x]&dates[y] or len(old_ids[x]|old_ids[y])>1:continue
  parent[y]=x;dates[x]|=dates[y];old_ids[x]|=old_ids[y];accepted.append(link)
 groups={}
 for key in sorted(eligible):groups.setdefault(find(key),[]).append(key)
 catalogs={}
 for root,keys in groups.items():
  keys=sorted(keys);known=old_ids[find(root)];eid=next(iter(known)) if known else ('E-' if len(keys)>1 else 'S-')+hashlib.sha256(keys[0].encode()).hexdigest()[:14]
  catalogs[eid]={'observation_ids':keys,'links':[l for l in accepted if l['source'] in keys and l['target'] in keys],'identity_status':'algorithmic_candidate_not_verified' if len(keys)>1 else 'singleton_fragment_no_cross_session_match'}
 return catalogs

def build(output=OUTPUT):
 output=Path(output);output.mkdir(parents=True,exist_ok=True);db=output/'memory.sqlite3'
 if db.exists():raise RuntimeError('Use a fresh output directory; immutable evidence DB already exists')
 rows=json.loads((SOURCE/'multimodal-index/records.json').read_text());views={v['id']:v for v in json.loads((SOURCE/'object-views/records.json').read_text())};features=np.load(SOURCE/'multimodal-index/features.npz');assert features['ids'].tolist()==[r['id'] for r in rows]
 index={r['id']:i for i,r in enumerate(rows)};byid={r['id']:r for r in rows};proposals=json.loads((SOURCE/'identity/entity-index.json').read_text());sessions=json.loads((DATA/'temporal-index/sessions.json').read_text());session_map={s['session_id']:'Session'+str(i+1) for i,s in enumerate(sessions)}
 static=re.compile(r'\b(door|pillar|column|pole|window|sign|bench|bin|extinguisher|hydrant|planter|tree|plant)\b',re.I);dynamic=re.compile(r'\b(car|cars|motorcycle|motorbike|person|man|woman|bus|bicycle|bike|scooter|truck|vehicle|dog|cat)\b',re.I)
 eligible={r['id'] for i,r in enumerate(rows) if r['layer']=='OBJECTS' and r.get('position_supported') and views.get(r['id'],{}).get('status')=='view_ready' and bool(features['image_available'][i]) and static.search(r['description']) and not dynamic.search(r['description'])}
 catalogs=propose_catalog(rows,views,features,eligible,proposals)
 catalog_for={key:eid for eid,c in catalogs.items() for key in c['observation_ids']};assert len(catalog_for)==len(eligible)
 con=sqlite3.connect(db);con.executescript('CREATE TABLE observations(id TEXT PRIMARY KEY,session_id TEXT NOT NULL,payload TEXT NOT NULL); CREATE TABLE transitions(id INTEGER PRIMARY KEY,entity_id TEXT NOT NULL,session_id TEXT NOT NULL,payload TEXT NOT NULL); CREATE TABLE snapshots(session_id TEXT PRIMARY KEY,payload TEXT NOT NULL); CREATE TABLE metadata(key TEXT PRIMARY KEY,payload TEXT NOT NULL);')
 for row in rows:con.execute('INSERT INTO observations VALUES(?,?,?)',(row['id'],row['session_id'],json.dumps(row,ensure_ascii=False)))
 memory=MemorySystem();scorer=ReIDScorer();runtime=LocalChoiceRuntime(output/'local-model-calls.jsonl');arbiter=ReIDArbiter(runtime);estimator=VolatilityPriorEstimator(runtime);policy=UpdatePolicy();priors={};visibility=VisibilityEvidence();transitions=[];snapshots=[]
 for session in sessions:
  sid=session['session_id'];label=session_map[sid]
  memory.meta.session_times[label]=session['start_local']
  for key in sorted(eligible):
   row=byid[key]
   if row['session_id']!=sid:continue
   eid=catalog_for[key];cat=category(row['description']);v=views[key];i=index[key]
   if cat not in priors:priors[cat]=estimator.estimate(cat)
   if eid not in memory.meta.volatility_score:memory.meta.set_volatility_prior(eid,priors[cat])
   embedding=np.r_[features['clip_visual_or_fallback'][i],features['sentence'][i]].astype(float);embedding/=max(np.linalg.norm(embedding),1e-9)
   obs=Observation(time=label,object_id=eid+'_'+label+'_0',location=tuple(row['position_m']),confidence=.8,volume=float(np.prod(v['dimensions_m'])),center_point=np.asarray(row['position_m']),embedding=embedding,session_id=label,semantic_label=eid,volatility_category=categorize_volatility(memory.meta.volatility_score[eid]))
   tracks=[t for t in memory.live.query_all_tracks() if t.metadata['semantic_label']==eid and t.metadata['session_id']!=label];candidates=[];scores=[];history={}
   for track in tracks:
    candidate=Candidate(track_id=track.track_id,current_location=track.current_location,last_seen_time=track.last_seen_time,center_point=track.center_point,embedding=track.embedding,volatility_category=obs.volatility_category,semantic_label=eid)
    events=[e for e in memory.delta.events if e.track_id==track.track_id];coords=[np.asarray(e.to_location if e.to_location is not None else e.from_location) for e in events if e.to_location is not None or e.from_location is not None];score=scorer.compute_evidence_scores(obs,candidate,coords);score['combined_score']=scorer.compute_combined_score(score);candidates.append(candidate);scores.append(score);history[track.track_id]=[{'event_type':e.event_type,'timestamp':e.timestamp} for e in events[-3:]]
   decision=arbiter.make_decision(obs,candidates,scores,history);change=ChangeDetectionResult();vis=None;displacement=None;threshold=None
   if decision.decision=='MATCH':
    track=memory.live.tracks[decision.track_id];displacement=float(np.linalg.norm(np.asarray(track.current_location)-obs.center_point));previous_id=track.metadata.get('daaam_source_observation_id');old_dims=views.get(previous_id,v)['dimensions_m'];vis=visibility.check(sid,track.current_location,old_dims)
    # Account for map residual before treating displacement as physical motion.
    reg=visibility.registration.get(sid,{});uncertainty=float(reg.get('heldout_p90_nn_m',0))
    detector=ChangeDetector(tau_min=.30+uncertainty,tau_max=.70+uncertainty);vol=float(memory.meta.volatility_score[eid]);threshold=detector.tau_min+vol*(detector.tau_max-detector.tau_min);result=detector.decide(ChangeDetectorInput(displacement,vol,vis['old_location_absent']));change=ChangeDetectionResult(result.value)
   event=run_update_stage(obs,decision,change,memory=memory,policy=policy)
   if decision.track_id in memory.live.tracks:memory.live.tracks[decision.track_id].metadata['daaam_source_observation_id']=key
   transition={'entity_id':eid,'source_observation_id':key,'session_id':sid,'ltmem_session':label,'capture_date':row['capture_date'],'observation_intervals':row['observation_intervals'],'category':cat,'decision':serial(decision),'evidence_scores':scores,'change_decision':change.change_detection_result,'displacement_m':displacement,'movement_threshold_m':threshold,'visibility':vis,'event':serial(event),'identity_verified':False,'event_verified':False,'source_proposal_links':catalogs[eid]['links']}
   transitions.append(transition);con.execute('INSERT INTO transitions(entity_id,session_id,payload) VALUES(?,?,?)',(eid,sid,json.dumps(transition,ensure_ascii=False,allow_nan=False)))
  snapshot={'session_id':sid,'capture_date':session['capture_date'],'ltmem_session':label,'memory':serial(memory_context(memory)),'native_state':export_native_state(memory),'transitions_seen':len(transitions),'identity_status':'provisional','last_known_not_live_sensor_state':True};snapshots.append(snapshot);con.execute('INSERT INTO snapshots VALUES(?,?)',(sid,json.dumps(snapshot,ensure_ascii=False,allow_nan=False)));con.commit()
 manifest={'ltmem_repo':'https://github.com/yumin1102/LT-Mem','ltmem_commit':'197e9db54c66ddbebeb1ab8bdce7b146a3023442','core_imported_unmodified':['MemorySystem','ReIDScorer','ReIDArbiter','ChangeDetector','UpdatePolicy','VolatilityPriorEstimator'],'adaptations':['DAAAM geometry/descriptions/crops and CLIP+Sentence-T5 replace SAM3/BGE perception','Automatic static multimodal proposals recomputed from all eligible observations; previous candidate IDs retained; not physical identity truth','Local Qwen3-4B quantized choice interface replaces LT default Qwen2.5-3B','Depth-ray visibility and existing registration audit replace native scene-point heuristic/structural-anchor gate','Movement threshold increased by measured registration p90 residual'],'all_observations':len(rows),'fire_category_fix':'hydrant now eligible; extinguisher/hydrant labelled separately; original matching gates retained','eligible_static_fragments':len(eligible),'catalog_targets':len(catalogs),'multi_session_identity_candidates':sum(len(c['observation_ids'])>1 for c in catalogs.values()),'human_verified_identities':0,'session_map':session_map,'sessions':[{'session_id':s['session_id'],'capture_date':s['capture_date']} for s in sessions],'event_counts':dict(__import__('collections').Counter(e.event_type for e in memory.delta.events)),'identity_verified':False,'real_change_accuracy_evaluated':False,'strict_online_causality_tested':False,'causality_note':'retrospective candidate catalog; prefix snapshots exclude later observations but catalog associations are offline','completed_unix':time.time()}
 payload={'manifest':manifest,'catalogs':catalogs,'transitions':transitions,'snapshots':snapshots,'final_memory':serial(memory_context(memory)),'native_state':export_native_state(memory)}
 for name,obj in [('memory.json',payload),('manifest.json',manifest),('qa_memory.json',serial(memory_context(memory)))]:
  target=output/name;temp=target.with_suffix('.tmp');temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False));temp.replace(target)
 for name,value in [('manifest',manifest),('model_priors',priors)]:con.execute('INSERT INTO metadata VALUES(?,?)',(name,json.dumps(value,ensure_ascii=False)))
 con.commit();con.close();print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=OUTPUT);args=p.parse_args();build(args.output)
