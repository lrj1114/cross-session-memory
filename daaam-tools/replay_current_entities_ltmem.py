"""Replay candidate entities through unchanged LT-Mem core; retain uncertainty and original coordinates."""
from pathlib import Path
import json,sqlite3,hashlib
from collections import Counter
import numpy as np
from daaam_ltmem_bridge import MemorySystem,Observation,Candidate,ReIDScorer,ReIDArbiter,ChangeDetectionResult,UpdatePolicy,run_update_stage,VolatilityPriorEstimator,LocalChoiceRuntime,export_native_state,serial
B=Path('/home/jialianzheng/daaam-runtime');O=B/'entity-memory-20261112';data=json.loads((O/'entities.json').read_text());rows=json.loads((O/'observations.json').read_text());byid={r['id']:r for r in rows};index={r['id']:i for i,r in enumerate(rows)};pairs=json.loads((O/'verified-pairs.json').read_text());edges={frozenset((p.get('source_id'),p.get('target_id'))):p for p in pairs if p['geometry_verified']};f=np.load(O/'features.npz');embedding=np.c_[f['clip_image'],f['clip_text']]/np.sqrt(2);memory=MemorySystem();runtime=LocalChoiceRuntime(O/'native-model-calls.jsonl');arbiter=ReIDArbiter(runtime);scorer=ReIDScorer();policy=UpdatePolicy();estimator=VolatilityPriorEstimator(runtime);sids=sorted({r['session_id'] for r in rows});order={s:i+1 for i,s in enumerate(sids)};priors={};trackbyentity={};canonical={};transitions=[];events_before=Counter()
# Interleave all entities by actual recording order. Candidate generation is offline, not strict online.
sequence=[]
for e in data['entities']:
 for rid in e['observation_ids']:sequence.append((byid[rid]['session_id'],byid[rid]['frame_index'],e,rid))
for sid,fi,e,rid in sorted(sequence,key=lambda x:(x[0],x[1],x[3])):
 row=byid[rid];eid=e['entity_id'];cat=e['category'];label='Session'+str(order[sid]);memory.meta.session_times[label]=sid;target=trackbyentity.get(eid);position=np.array(row['position_m']);rootid=e['observation_ids'][0]
 if rid!=rootid:
  edge=edges[frozenset((rid,rootid))];anchor=next(x for x in edge['anchors'] if x.get('accepted'));T=np.array(anchor['T_target_source_local'])
  if edge['source_id']!=rid:T=np.linalg.inv(T)
  position=T[:3,:3]@position+T[:3,3]
 if cat not in priors:priors[cat]=estimator.estimate(cat)
 semantic=eid+':'+cat;memory.meta.set_volatility_prior(semantic,priors[cat]);obs=Observation(time=label,object_id=rid.replace(':','_'),location=tuple(position),confidence=.8,volume=float(np.prod(row['dimensions_m'])),center_point=position,embedding=embedding[index[rid]],session_id=label,semantic_label=semantic,volatility_category='static',observation_count=len(row['frame_ids']));candidates=[];scores=[];history={}
 if target:
  tr=memory.live.tracks[target];cand=Candidate(track_id=target,current_location=tr.current_location,last_seen_time=tr.last_seen_time,center_point=tr.center_point,embedding=tr.embedding,volatility_category='static',semantic_label=semantic);s=scorer.compute_evidence_scores(obs,cand,[]);s['combined_score']=scorer.compute_combined_score(s);scores=[s];candidates=[cand];history[target]=[{'event_type':x.event_type,'timestamp':x.timestamp} for x in memory.delta.events if x.track_id==target][-3:]
 decision=arbiter.make_decision(obs,candidates,scores,history)
 # No verified free-space/move experiment in this job. PENDING preserves position uncertainty.
 change=ChangeDetectionResult();event=run_update_stage(obs,decision,change,memory=memory,policy=policy)
 if decision.track_id in memory.live.tracks and not target:trackbyentity[eid]=decision.track_id
 transitions.append({'entity_id':eid,'observation_id':rid,'session_id':sid,'decision':serial(decision),'scores':scores,'event':serial(event),'location_in_candidate_root_coordinates':position.tolist(),'raw_map_position':row['position_m'],'identity_verified':False,'physical_change_verified':False})
 if len(transitions)%300==0:print('native',len(transitions),len(sequence),flush=True)
state=export_native_state(memory);(O/'native-state.json').write_text(json.dumps(state,ensure_ascii=False));(O/'native-transitions.json').write_text(json.dumps(transitions,ensure_ascii=False));db=sqlite3.connect(O/'memory.sqlite3');db.executescript('CREATE TABLE IF NOT EXISTS source_observations(observation_id TEXT PRIMARY KEY,payload TEXT); CREATE TABLE IF NOT EXISTS native_transitions(observation_id TEXT PRIMARY KEY,entity_id TEXT,payload TEXT); CREATE TABLE IF NOT EXISTS native_state(id TEXT PRIMARY KEY,payload TEXT);')
with db:
 for r in json.loads((O/'all-source-observations.json').read_text()):db.execute('INSERT OR REPLACE INTO source_observations VALUES(?,?)',(r['id'],json.dumps(r,ensure_ascii=False)))
 for t in transitions:db.execute('INSERT OR REPLACE INTO native_transitions VALUES(?,?,?)',(t['observation_id'],t['entity_id'],json.dumps(t,ensure_ascii=False)))
 db.execute('INSERT OR REPLACE INTO native_state VALUES(?,?)',('latest',json.dumps(state,ensure_ascii=False)))
for e in data['entities']:
 e['native_track_id']=trackbyentity.get(e['entity_id']);e['native_decisions']=[{'session_id':t['session_id'],'observation_id':t['observation_id'],'decision':t['decision']['decision'],'update_action':t['decision']['update_action']} for t in transitions if t['entity_id']==e['entity_id']]
 with db:db.execute('UPDATE entities SET payload=? WHERE entity_id=?',(json.dumps(e,ensure_ascii=False),e['entity_id']))
m=data['manifest'];m.update(native_ltmem_core_reexecuted_this_version=True,native_modules=['MemorySystem','ReIDScorer','ReIDArbiter','UpdatePolicy','VolatilityPriorEstimator'],native_decisions=dict(Counter(t['decision']['decision'] for t in transitions)),native_delta_events=dict(Counter(x.event_type for x in memory.delta.events)),native_tracks=len(memory.live.tracks),physical_change_inference='not run; unknown change passed to native UpdatePolicy gives PENDING; APPEAR/HOLD are algorithm bookkeeping, not verified physical events',ltmem_integration='All eligible current observations replayed through official memory/ReID/update modules, with all-pair RGB-D proposal adapter; persistent native state and candidate registry')
with db:db.execute('INSERT OR REPLACE INTO metadata VALUES(?,?)',('manifest',json.dumps(m,ensure_ascii=False)))
db.close();(O/'entities.json').write_text(json.dumps(data,ensure_ascii=False));(O/'manifest.json').write_text(json.dumps(m,ensure_ascii=False,indent=2));print('DONE',m['native_decisions'],m['native_delta_events'],flush=True)
