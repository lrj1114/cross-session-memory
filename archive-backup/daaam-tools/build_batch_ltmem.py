"""26-recording evidence memory using unchanged LT-Mem core.
Cross-session candidates require two held-out-verified local RGB-D scene anchors.
Unaligned observations retain separate coordinate namespaces. No missing detection
is converted into disappearance and no candidate is labelled a confirmed identity.
"""
from pathlib import Path
import sys,json,sqlite3,time,hashlib,base64,itertools,re
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
from daaam.utils.embedding import CLIPHandler
from daaam_ltmem_bridge import (MemorySystem,Observation,Candidate,ReIDScorer,ReIDArbiter,ChangeDetector,ChangeDetectorInput,ChangeDetectionResult,UpdatePolicy,run_update_stage,VolatilityPriorEstimator,LocalChoiceRuntime,export_native_state,category as legacy_category,serial)
def category(text):
 # 'rectangles arranged in a column' describes layout, not a physical pillar.
 if re.search(r'\b(poster|signboard|sign)\b',text,re.I):return 'sign'
 return legacy_category(text)
B=Path('/home/jialianzheng/daaam-runtime');ROOT=B/'recovery-quality-20261110';Q=ROOT/'quality';REG=ROOT/'registration-ref0827';OUT=ROOT/'ltmem';OUT.mkdir(exist_ok=False);started=time.monotonic()
def save(path,d):
 t=path.with_suffix('.tmp');t.write_text(json.dumps(serial(d),ensure_ascii=False,indent=2,allow_nan=False));t.replace(path)
sids=sorted(json.loads((B/'all-sessions-20261106/plan.json').read_text())['sessions']);reference=json.loads((REG/'summary.json').read_text())['reference'];objects=[];rows=[];reports={};datasets={}
for sid in sids:
 r=json.loads((Q/sid/'report.json').read_text());reports[sid]=r;ob=json.loads((Q/sid/'objects.json').read_text());objects.extend(ob);rows.extend(x for x in ob if x['evidence_status']=='depth_supported_context_crop');d=B/'all-sessions-20261106'/sid/'droid-dataset';datasets[sid]=(d,np.array(json.loads((d/'camera_info.json').read_text())['intrinsics']),np.loadtxt(d/'pose/poses.txt').reshape(-1,4,4),np.array(json.loads((d/'timestamps.json').read_text())))
assert len(reports)==26 and all(r['full_mapping_exit_and_counts_passed'] for r in reports.values())
clip=CLIPHandler(model_name='ViT-B-16',pretrained=str(B/'models/clip-verified/ViT-B-16-state.pt'),device='cuda:7');texts=clip.extract_text_features([r['description'] for r in rows],batch_size=64);visual=[]
for i in range(0,len(rows),48):
 visual.extend(clip.extract_image_features([Image.open(r['crop_path']).convert('RGB') for r in rows[i:i+48]],batch_size=48));print('encoded',min(i+48,len(rows)),len(rows),flush=True)
visual=np.array(visual);emb=np.c_[visual,texts]/np.sqrt(2);np.savez(OUT/'features.npz',ids=np.array([r['id'] for r in rows]),clip_image=visual,clip_text=texts)
refidx=[i for i,r in enumerate(rows) if r['session_id']==reference];refs=[rows[i] for i in refidx];links=[];aligned={};anchors_by={}
for i,r in enumerate(rows):
 if r['session_id']==reference:aligned[r['id']]={'position_m':r['position_m'],'T':np.eye(4).tolist(),'source':'reference_session'}
for sid in sids:
 if sid==reference:continue
 file=REG/(sid+'-local-anchors.json');anchors=json.loads(file.read_text())['anchors'] if file.exists() else [];anchors_by[sid]=anchors;_,_,poses,ts=datasets[sid];ids=[i for i,r in enumerate(rows) if r['session_id']==sid];quality_good=reports[sid]['input_integrity_passed'];dt=np.diff(ts);jump=np.flatnonzero(np.linalg.norm(np.diff(poses[:,:3,3],axis=0),axis=1)/dt>5)
 for i in ids:
  r=rows[i];pos=np.array(r['position_m']);fi=r['frame_index']
  if not quality_good or any(abs(fi-int(k))<20 for k in jump):continue
  local=[]
  for anchor in anchors:
   f=anchor['source_frame']
   if abs(f-fi)>80 or np.linalg.norm(poses[f,:3,3]-pos)>8:continue
   T=np.array(anchor['T_reference_session_local']);pred=T[:3,:3]@pos+T[:3,3];local.append((anchor,T,pred))
  best=None
  for x,y in itertools.combinations(local,2):
   if abs(x[0]['source_frame']-y[0]['source_frame'])<15 or abs(x[0]['reference_frame']-y[0]['reference_frame'])<15:continue
   disagreement=float(np.linalg.norm(x[2]-y[2]))
   if disagreement<.25 and (best is None or disagreement<best[0]):best=(disagreement,x,y)
  if best:
   e,x,y=best;aligned[r['id']]={'position_m':x[2].tolist(),'T':x[1].tolist(),'source':'two_independent_local_scene_anchors','anchor_disagreement_m':e,'anchors':[x[0],y[0]],'whole_map_transform':False}
 if not ids or not refs:continue
 scores=np.full((len(ids),len(refidx)+len(ids)),.3);allowed={}
 for n,i in enumerate(ids):
  r=rows[i];al=aligned.get(r['id'])
  if not al:continue
  for j,k in enumerate(refidx):
   target=rows[k]
   if category(r['description'])!=category(target['description']):continue
   distance=float(np.linalg.norm(np.array(al['position_m'])-target['position_m']));vs=float(visual[i]@visual[k]);ss=float(texts[i]@texts[k]);da=np.maximum(r['dimensions_m'],.04);db=np.maximum(target['dimensions_m'],.04);ratio=float(np.maximum(da/db,db/da).max());score=.4*vs+.4*ss+.2*np.exp(-distance/.5)
   if distance<.65 and vs>.83 and ss>.86 and ratio<2.2 and score>.83:scores[n,j]=1-score;allowed[n,j]={'source':r['id'],'reference':target['id'],'distance_m':distance,'image_cosine':vs,'text_cosine':ss,'score':score,'dimensions_ratio':ratio,'identity_verified':False,'alignment':al}
 rr,cc=linear_sum_assignment(scores)
 for n,j in zip(rr,cc):
  if (n,j) not in allowed:continue
  others=np.r_[scores[n,:j],scores[n,j+1:len(refidx)]];col=np.r_[scores[:n,j],scores[n+1:,j]];margin=min(float(others.min()-scores[n,j]) if len(others) else 1,float(col.min()-scores[n,j]) if len(col) else 1)
  if margin<.025:continue
  links.append(allowed[n,j])
print('eligible',len(rows),'two_anchor_supported',len(aligned)-len(refidx),'proposed_links',len(links),flush=True)
save(OUT/'alignment-and-association-proposals.json',{'reference':reference,'links':links,'aligned_objects':aligned,'limits':['Local anchors never promote a whole-map transform','Candidate generation uses the earlier reference session; not exhaustive all-pairs ReID','CLIP image+CLIP text replaces original perception/embedding front-end','All physical identities remain unconfirmed']})
# Source observations are immutable in the new database; native LT-Mem states are separate.
con=sqlite3.connect(OUT/'memory.sqlite3');con.executescript('CREATE TABLE observations(id TEXT PRIMARY KEY,session_id TEXT,payload TEXT); CREATE TABLE transitions(id INTEGER PRIMARY KEY,session_id TEXT,source_id TEXT,payload TEXT); CREATE TABLE snapshots(session_id TEXT PRIMARY KEY,payload TEXT);')
for r in objects:con.execute('INSERT INTO observations VALUES(?,?,?)',(r['id'],r['session_id'],json.dumps(r,ensure_ascii=False)))
con.commit();memory=MemorySystem();scorer=ReIDScorer();runtime=LocalChoiceRuntime(OUT/'local-model-calls.jsonl');arbiter=ReIDArbiter(runtime);estimator=VolatilityPriorEstimator(runtime);policy=UpdatePolicy();priors={};proposal={x['source']:x for x in links};lookup={};entities={};transitions=[];snapshots=[]
group_tracks={};reference_groups={x['reference'] for x in links};
order={s:i+1 for i,s in enumerate(sids)};rowidx={r['id']:i for i,r in enumerate(rows)}
def visibility(sid,old,al,frame,dim):
 d,K,P,ts=datasets[sid];inv=np.linalg.inv(np.array(al['T']));point=inv[:3,:3]@old+inv[:3,3];checks=[];radius=min(.8,max(.15,float(np.linalg.norm(dim)/2)))
 for i in [frame-20,frame,frame+20]:
  if not 0<=i<len(P):continue
  q=(point-P[i,:3,3])@P[i,:3,:3];z=q[2]
  if z<.4 or z>8:continue
  u=int(round(K[0,0]*q[0]/z+K[0,2]));v=int(round(K[1,1]*q[1]/z+K[1,2]));dep=np.load(d/'depth'/f'{i:06d}.npy');h,w=dep.shape
  if not (3<u<w-3 and 3<v<h-3):continue
  patch=dep[v-2:v+3,u-2:u+3];valid=patch[np.isfinite(patch)&(patch>.3)&(patch<8)]
  if len(valid)<20:continue
  checks.append({'frame':i,'expected_z':float(z),'depth_median':float(np.median(valid)),'free':bool(np.quantile(valid,.1)>z+radius+.2)})
 absent=True if len(checks)>=3 and all(x['free'] for x in checks) else None
 return {'old_location_absent':absent,'frames':checks,'scope':'three local depth-ray patches under two-anchor correspondence; provisional','human_verified':False}
for sid in sids:
 label='Session'+str(order[sid]);memory.meta.session_times[label]=sid;used=set()
 for i,r in enumerate(rows):
  if r['session_id']!=sid:continue
  rid=r['id'];cat=category(r['description']);link=proposal.get(rid);group_key=link['reference'] if link else rid if rid in reference_groups else None;target=group_tracks.get(group_key) if group_key else None
  if target in used:target=None
  matched_position=aligned[rid]['position_m'] if rid in aligned else r['position_m'];namespace='reference:'+reference if rid in aligned else 'session:'+sid
  semantic=entities[target]['semantic_label'] if target else namespace+':'+cat+':'+hashlib.sha256(rid.encode()).hexdigest()[:12]
  if cat not in priors:priors[cat]=estimator.estimate(cat)
  if semantic not in memory.meta.volatility_score:memory.meta.set_volatility_prior(semantic,priors[cat])
  obs=Observation(time=label,object_id=rid.replace(':','_'),location=tuple(matched_position),center_point=np.array(matched_position),embedding=emb[i],confidence=.8,volume=float(np.prod(r['dimensions_m'])),session_id=label,semantic_label=semantic,volatility_category='static',observation_count=len(r['frame_ids']))
  candidates=[];scores=[];history={};change=ChangeDetectionResult();vis=None
  if target:
   track=memory.live.tracks[target];cand=Candidate(track_id=target,current_location=track.current_location,last_seen_time=track.last_seen_time,center_point=track.center_point,embedding=track.embedding,volatility_category='static',semantic_label=semantic);sc=scorer.compute_evidence_scores(obs,cand,[]);sc['combined_score']=scorer.compute_combined_score(sc);candidates=[cand];scores=[sc];history[target]=[{'event_type':e.event_type,'timestamp':e.timestamp} for e in memory.delta.events if e.track_id==target][-3:]
  decision=arbiter.make_decision(obs,candidates,scores,history)
  if decision.decision=='MATCH':
   track=memory.live.tracks[decision.track_id];displacement=float(np.linalg.norm(obs.center_point-track.center_point));vis=visibility(sid,np.array(track.current_location),aligned[rid],r['frame_index'],r['dimensions_m']);detector=ChangeDetector(tau_min=.45,tau_max=.85);result=detector.decide(ChangeDetectorInput(displacement,float(memory.meta.volatility_score[semantic]),vis['old_location_absent']));change=ChangeDetectionResult(result.value)
  event=run_update_stage(obs,decision,change,memory=memory,policy=policy);trackid=decision.track_id
  if trackid in memory.live.tracks:
   lookup[rid]=trackid;used.add(trackid)
   if trackid not in entities:entities[trackid]={'entity_id':trackid,'semantic_label':semantic,'category':cat,'coordinate_namespace':namespace,'observation_ids':[],'identity_verified':False}
   entities[trackid]['observation_ids'].append(rid)
   if group_key and decision.decision in ['NEW_TRACK','MATCH']:group_tracks[group_key]=trackid
  tr={'source_id':rid,'session_id':sid,'decision':serial(decision),'scores':scores,'change_decision':change.change_detection_result,'visibility':vis,'event':serial(event),'physical_identity_verified':False,'real_change_verified':False};transitions.append(tr);con.execute('INSERT INTO transitions(session_id,source_id,payload) VALUES(?,?,?)',(sid,rid,json.dumps(tr,ensure_ascii=False)))
 snap={'session_id':sid,'latest_observed_not_current_sensor_state':True,'tracks':[{'track_id':t.track_id,'location':t.current_location,'last_seen':t.last_seen_time,'hypotheses':serial(t.hypotheses)} for t in memory.live.query_all_tracks()],'events_seen':len(memory.delta.events)};snapshots.append(snap);con.execute('INSERT INTO snapshots VALUES(?,?)',(sid,json.dumps(snap)));con.commit();print(sid,'memory updated',len(memory.live.tracks),flush=True)
from collections import Counter
manifest={'sessions':sids,'recordings':len(sids),'source_object_observations':len(objects),'depth_supported_static_observations_processed':len(rows),'context_crop_limit_per_session':180,'two_anchor_aligned_observations':len(aligned)-len(refidx),'association_proposals':len(links),'native_tracks':len(memory.live.tracks),'multi_session_candidate_tracks':sum(len(e['observation_ids'])>1 for e in entities.values()),'event_counts':dict(Counter(e.event_type for e in memory.delta.events)),'human_confirmed_identities':0,'real_move_disappearance_accuracy_accepted':False,'strict_online_causality_accepted':False,'ltmem_source_commit':'197e9db54c66ddbebeb1ab8bdce7b146a3023442','native_modules':['MemorySystem','ReIDScorer','ReIDArbiter','ChangeDetector','UpdatePolicy','VolatilityPriorEstimator'],'adaptations':['DAAAM perceptions and depth-supported context crops','CLIP image+text embeddings and local Qwen3-4B','Conservative two-local-anchor association proposal before native ReID','No missing observation to disappearance conversion','First reference date is Aug27; proposal construction is offline; snapshots are observation-time scoped but not strict online algorithm'],'elapsed_s':time.monotonic()-started}
save(OUT/'manifest.json',manifest);save(OUT/'native-state.json',export_native_state(memory));save(OUT/'memory.json',{'manifest':manifest,'entities':entities,'transitions':transitions,'snapshots':snapshots});con.close()
# Small browser index; detailed crop evidence is lazy loaded by candidate.
web=ROOT/'web';web.mkdir(exist_ok=True);details=[];byid={r['id']:r for r in rows}
for eid,e in entities.items():
 key=hashlib.sha256(eid.encode()).hexdigest()[:16];observations=[]
 for rid in e['observation_ids']:
  r=dict(byid[rid]);r['crop_data_url']='data:image/jpeg;base64,'+base64.b64encode(Path(r['crop_path']).read_bytes()).decode();observations.append(r)
 events=[t for t in transitions if t['source_id'] in e['observation_ids']];save(web/('批量记忆-'+key+'.json'),{'entity':e,'observations':observations,'transitions':events});details.append({'key':key,'entity_id':eid,'category':e['category'],'description':observations[0]['description'],'sessions':[r['session_id'] for r in observations],'linked':len(observations)>1})
save(web/'批量记忆索引.json',{'manifest':manifest,'entities':details});print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)
