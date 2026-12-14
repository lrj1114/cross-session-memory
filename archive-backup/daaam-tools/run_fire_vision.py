"""Real RGB-D fire-equipment detection -> tracking -> scene alignment -> count history.
All counts are model outputs; control fixtures never enter this pipeline.
"""
import collections,gc,hashlib,json,os,resource,time,traceback
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image,ImageDraw,ImageFont
from scipy.cluster.hierarchy import fclusterdata
from fire_detector import FireDetector
from fire_vision_core import Tracker,locate,coverage,compare_visits
from fire_checkpoint_alignment import scene_alignment
from patrol_memory import MemoryStore
ROOT=Path('/home/jialianzheng/daaam-runtime/fire-vision-20261103');BASE=ROOT.parent/'multi-session-20261031';SESSIONS=['20260827_151638','20260911_151539','20260914_111154']
def write(path,data):
 path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(path)
def dataset(s):
 d=BASE/'datasets'/s;return dict(path=d,K=np.array(json.loads((d/'camera_info.json').read_text())['intrinsics']),poses=np.loadtxt(d/'pose/poses.txt').reshape(-1,4,4),ts=json.loads((d/'timestamps.json').read_text()))
def rgb(s,i):return Image.open(BASE/'datasets'/s/'rgb'/f'{i:06d}.png').convert('RGB')
def depth(s,i):return np.load(BASE/'datasets'/s/'depth'/f'{i:06d}.npy')
def full_run():
 import fcntl
 ROOT.mkdir(exist_ok=True);lock=(ROOT/'job.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);started=time.monotonic();known=time.time();status=dict(status='running',stage='loading_detector',pid=os.getpid(),started_unix_s=known,synthetic_input_used=False);write(ROOT/'status.json',status)
 data={s:dataset(s) for s in SESSIONS};model=FireDetector();model_times=[];cachepath=ROOT/'detections.jsonl';cache={}
 if cachepath.exists():
  for line in cachepath.read_text().splitlines():
   try:r=json.loads(line);cache[(r['session_id'],r['frame_index'])]=r
   except json.JSONDecodeError:raise RuntimeError('truncated detection cache: inspect before resume')
 def infer(frames,stage):
  todo=[(s,i) for s,i in frames if (s,i) not in cache];status.update(stage=stage,phase_total=len(todo),phase_done=0);write(ROOT/'status.json',status)
  for begin in range(0,len(todo),3):
   batch=todo[begin:begin+3];images=[rgb(s,i) for s,i in batch];preds,elapsed=model.detect(images);model_times.append(dict(batch=len(batch),elapsed_s=elapsed))
   with cachepath.open('a') as f:
    for (s,i),im,pred in zip(batch,images,preds):
     d=depth(s,i);meta=data[s];assert d.shape==np.array(im).shape[:2]
     for detection in pred:detection.update(locate(detection['box'],d,meta['K'],meta['poses'][i]))
     row=dict(session_id=s,frame_index=i,observed_at=meta['ts'][i],available_at=time.time(),detections=pred,image_size=list(d.shape));f.write(json.dumps(row)+'\n');cache[(s,i)]=row
   if begin%60==0 or begin+3>=len(todo):status.update(phase_done=min(begin+3,len(todo)),total_cached=len(cache));write(ROOT/'status.json',status);print(stage,status['phase_done'],'/',len(todo),flush=True)
 coarse=[(s,i) for s in SESSIONS for i in range(0,len(data[s]['ts']),20)];infer(coarse,'coarse_full_recording_scan')
 dense=set();old=json.loads((ROOT.parent/'improvements-20261102/multimodal-index/records.json').read_text())
 coarse_keys=set(coarse)
 seeds=[(s,i) for (s,i),r in cache.items() if (s,i) in coarse_keys and any(d['score']>=.35 for d in r['detections'])]
 for r in old:
  if ('fire extinguisher' in r['description'].lower() or 'fire hydrant' in r['description'].lower()) and r.get('nearby_frame_index') is not None:seeds.append((r['session_id'],r['nearby_frame_index']))
 for s,i in seeds:
  for j in range(max(0,i-25),min(len(data[s]['ts']),i+26),2):dense.add((s,j))
 infer(sorted(dense),'dense_candidate_rescan')
 # Resume must not recursively expand dense windows or silently renumber cached tracks.
 selected_keys=coarse_keys|dense;cache={key:row for key,row in cache.items() if key in selected_keys}
 detector_peak=float(torch.cuda.max_memory_allocated()/2**20);del model;gc.collect();torch.cuda.empty_cache();status.update(stage='tracking');write(ROOT/'status.json',status)
 tracked=[];tracks=[]
 for s in SESSIONS:
  tracker=Tracker();meta=data[s]
  for key,r in sorted(cache.items()):
   if key[0]!=s:continue
   out=tracker.update(r['frame_index'],r['detections'],meta['K'],meta['poses'][r['frame_index']],r['image_size']);tracked.append(dict(r,detections=out))
  for t in tracker.tracks:
   t.update(session_id=s,track_key=f'{s}:track-{t["track_id"]}');tracks.append(t)
 write(ROOT/'tracks-raw.json',tracks)
 # A distinct, genuinely executed visual verification pass: DAM classifies actual boxes.
 status.update(stage='DAM_visual_verification',raw_tracks=len(tracks));write(ROOT/'status.json',status)
 candidate_tracks=[t for t in tracks if len(t['observations'])>=2 and max(o['score'] for o in t['observations'])>=.3]
 verpath=ROOT/'verification.json';verified=json.loads(verpath.read_text()) if verpath.exists() else {};requests=[]
 for track in candidate_tracks:
  entry=verified.get(track['track_key'])
  if entry:
   current={o['frame_index']:o['box'] for o in track['observations']}
   if any(e['frame_index'] not in current or np.max(np.abs(np.array(current[e['frame_index']])-e['box']))>.1 for e in entry.get('evidence',[])):
    del verified[track['track_key']]
 for t in candidate_tracks:
  if t['track_key'] in verified:continue
  observations=sorted(t['observations'],key=lambda o:-(o['box'][3]-o['box'][1])*o['score']);chosen=[]
  for o in observations:
   if all(abs(o['frame_index']-x['frame_index'])>=5 for x in chosen):chosen.append(o)
   if len(chosen)>=2:break
  for o in chosen:requests.append((t,o))
 from daaam.query_manager.dam.services import DAMAgentPanoptic
 dam=DAMAgentPanoptic(model_path='/home/jialianzheng/DAAAM/checkpoints/dam/DAM-3B',conv_mode='v1',prompt_mode='focal_prompt')
 answers=collections.defaultdict(list)
 for begin in range(0,len(requests),8):
  batch=requests[begin:begin+8];pairs=[]
  for t,o in batch:
   im=rgb(t['session_id'],o['frame_index']);mask=Image.new('L',im.size,0);ImageDraw.Draw(mask).rectangle(o['box'],fill=255);pairs.append((im,[mask]))
  result=dam.query_multi_image_multi_mask(pairs,query='Identify the object in the marked region. State its physical type and describe its shape and visible details.',batch_size=8,temperature=0,max_new_tokens=64)
  assert len(result)==len(batch)
  for (t,o),texts in zip(batch,result):
   text=texts[0] if len(texts)==1 else '';lower=text.lower();kind='fire_extinguisher' if 'fire extinguisher' in lower else 'fire_hydrant' if 'fire hydrant' in lower else 'not_confirmed_equipment';answers[t['track_key']].append(dict(frame_index=o['frame_index'],box=o['box'],description=text,concept=kind))
  status.update(verified_queries=min(begin+8,len(requests)),verification_queries=len(requests));write(ROOT/'status.json',status)
 for t in candidate_tracks:
  if t['track_key'] in verified:continue
  entries=answers[t['track_key']];votes=collections.Counter(x['concept'] for x in entries);kind,vote=votes.most_common(1)[0] if votes else ('not_confirmed_equipment',0);accepted=kind!='not_confirmed_equipment' and vote==len(entries) and len(entries)>=2
  verified[t['track_key']]=dict(accepted=accepted,concept=kind,evidence=entries,method='DAM-3B neutral description of two real tracked boxes; model agreement, not human label')
 write(verpath,verified);dam_peak=float(torch.cuda.max_memory_allocated()/2**20);del dam;gc.collect();torch.cuda.empty_cache()
 accepted=[t for t in tracks if verified.get(t['track_key'],{}).get('accepted') and t.get('position_m') is not None];write(ROOT/'tracks-verified.json',[dict(t,verification=verified[t['track_key']]) for t in accepted])
 status.update(stage='checkpoint_counting',accepted_tracks=len(accepted));write(ROOT/'status.json',status)
 groups=[];frame_lookup={(r['session_id'],r['frame_index']):r for r in tracked}
 for s in SESSIONS:
  local=[t for t in accepted if t['session_id']==s];positions=np.array([t['position_m'][:2] for t in local]);labels=fclusterdata(positions,t=4,criterion='distance',method='complete') if len(local)>1 else [1]*len(local)
  for label in sorted(set(labels)):
   members=[t for t,l in zip(local,labels) if l==label];ids={t['track_id'] for t in members};byframe={};meta=data[s]
   for r in tracked:
    if r['session_id']!=s:continue
    detections=[d for d in r['detections'] if d['track_id'] in ids]
    if detections:byframe[r['frame_index']]=detections
   # Use an actually co-observed frame as anchor, never the number of track IDs.
   candidates=[]
   for i,ds in byframe.items():
    ds=[dict(d,resolved_concept=verified[f'{s}:track-{d["track_id"]}']['concept']) for d in ds];good=all(d.get('geometry_supported') and d['box'][3]-d['box'][1]>=16 and d['score']>=.3 for d in ds);h,w=frame_lookup[(s,i)]['image_size'];not_clipped=all(6<d['box'][0]<d['box'][2]<w-6 and 6<d['box'][1]<d['box'][3]<h-6 for d in ds);candidates.append(dict(frame_index=i,count=len(ds),detections=ds,quality=bool(good and not_clipped),score=sum((d['box'][3]-d['box'][1])*d['score'] for d in ds)))
   candidates.sort(key=lambda r:(r['quality'],r['count'],r['score']),reverse=True)
   if not candidates:continue
   reference=candidates[0];anchors=[d['position_m'] for d in reference['detections'] if d.get('position_m') is not None];evidence=[]
   for item in candidates:
    i=item['frame_index'];cov=coverage(anchors,item['detections'],meta['K'],meta['poses'][i],depth(s,i),'fire_safety_equipment');item['visibility']=cov;item['qualified']=item['quality'] and cov['complete_view'];evidence.append(item)
   qualified=[x for x in evidence if x['qualified']];counts=collections.Counter(x['count'] for x in qualified);count=counts.most_common(1)[0][0] if counts else reference['count'];stable=sorted([x for x in qualified if x['count']==count],key=lambda r:r['frame_index']);chosen=[]
   for e in sorted(stable,key=lambda r:-r['score']):
    if all(abs(meta['ts'][e['frame_index']]-meta['ts'][x['frame_index']])>=.5 for x in chosen):chosen.append(e)
    if len(chosen)==3:break
   # Max observed field of equipment must agree with the reported count.
   max_seen=max(x['count'] for x in evidence);ok=len(chosen)>=2 and count==max_seen
   group=dict(group_id=f'{s}:group-{int(label)}',session_id=s,visit=f'{s}:group-{int(label)}',center_m=np.median([t['position_m'] for t in members],axis=0).tolist(),raw_track_ids=[t['track_key'] for t in members],count=int(count),max_seen_count=int(max_seen),qualified=bool(ok),evidence_frames=[x['frame_index'] for x in chosen] or [reference['frame_index']],reference_frame=reference['frame_index'],reference_anchors_m=anchors,concepts=sorted({verified[t['track_key']]['concept'] for t in members}),frames=evidence,first_observed_at=min(meta['ts'][i] for i in byframe),last_observed_at=max(meta['ts'][i] for i in byframe),count_method='co-observed unique boxes with track IDs; no cumulative track-count sum',qualification_limit='Visibility is a geometry proposal over observed anchors; unseen objects and severe occlusion remain possible')
   groups.append(group)
 write(ROOT/'counted-visits.json',groups)
 # Match static background across visits independently of the original global map alignment.
 status.update(stage='cross_visit_RGBD_alignment',groups=len(groups));write(ROOT/'status.json',status);checkpoints=[];alignment_attempts=[]
 def align(a,b):
  s=a['session_id'];z=b['session_id'];i=a['reference_frame'];j=b['reference_frame'];boxes_a=[d['box'] for d in frame_lookup[(s,i)]['detections']];boxes_b=[d['box'] for d in frame_lookup[(z,j)]['detections']]
  return scene_alignment(np.array(rgb(s,i)),depth(s,i),data[s]['K'],np.array(rgb(z,j)),depth(z,j),data[z]['K'],boxes_a,boxes_b)
 for g in sorted(groups,key=lambda g:g['first_observed_at']):
  match=None;best=None
  for cp in checkpoints:
   base=cp['visits'][0]
   if base['session_id']==g['session_id']:continue
   report=align(base,g);alignment_attempts.append(dict(source=base['group_id'],target=g['group_id'],**report))
   if report['accepted'] and (best is None or report['inliers']>best['inliers']):match=cp;best=report
  if match is None:checkpoints.append(dict(checkpoint_id='auto-fire-'+str(len(checkpoints)),visits=[g],baseline_policy='earliest qualified real visit; no permanent normality assumed',comparisons=[]))
  else:
   g['alignment_to_first_visit']=best;match['visits'].append(g)
 for cp in checkpoints:
  valid=[v for v in cp['visits'] if v['qualified']];baseline=valid[0] if valid else cp['visits'][0];cp['baseline_visit']=baseline['visit']
  for v in cp['visits']:
   if v['visit']==baseline['visit']:continue
   cp['comparisons'].append(compare_visits(baseline,v))
 write(ROOT/'alignment-attempts.json',alignment_attempts);write(ROOT/'checkpoint-history.json',checkpoints)
 # Independent store: automated evidence is not labelled human-verified.
 memory=MemoryStore(ROOT/'automatic-memory-v2.sqlite');meta=ROOT/'automatic-memory-v2-availability.json'
 if not meta.exists():write(meta,dict(available_at=time.time()))
 export_time=json.loads(meta.read_text())['available_at']
 for r in tracked:
  if not r['detections']:continue
  memory.append(dict(id=f'vision:{r["session_id"]}:{r["frame_index"]}',kind='observation',event_time=r['observed_at'],available_at=max(r['observed_at'],r['available_at']),checkpoint='automatic_fire_proposals',visit=r['session_id'],payload=dict(description=f'Grounding DINO automatic proposals: {len(r["detections"])} boxes before track visual verification',detections=r['detections'],evidence=dict(session_id=r['session_id'],frame_index=r['frame_index']),source='real RGB inference, not old map text or synthetic input')))
 for cp in checkpoints:
  for v in cp['visits']:
   if len(v['concepts'])!=1:continue
   # A candidate semantic baseline remains explicitly unconfirmed even if empirical count is stable.
   memory.append(dict(id='automatic-count:'+v['visit'],kind='count_sample',event_time=v['last_observed_at'],available_at=export_time,checkpoint=cp['checkpoint_id'],visit=v['visit'],payload=dict(concept='fire_extinguisher' if v['concepts']==['fire_extinguisher'] else 'fire_hydrant',count=v['count'],physical_count_verified=False,complete_view=v['qualified'],occluded=False,source='Grounding DINO + DAM + RGB-D tracking; automatically qualified proposal, not human confirmed',reviewer='not_human_verified',evidence=dict(session_id=v['session_id'],frame_index=v['reference_frame']),automatic_qualified=v['qualified'],verification_file='verification.json')))
 model_source=json.loads((ROOT.parent/'models/grounding-dino-tiny/download-verification.json').read_text());summary=dict(status='real_video_pipeline_completed',sessions=SESSIONS,coarse_frames=len(coarse),total_inferred_frames=len(cache),raw_proposal_boxes=sum(len(r['detections']) for r in tracked),raw_tracks=len(tracks),visually_accepted_tracks=len(accepted),counted_visits=len(groups),qualified_visits=sum(g['qualified'] for g in groups),checkpoints=len(checkpoints),accepted_cross_visit_alignments=sum(a['accepted'] for a in alignment_attempts),comparisons=[dict(checkpoint_id=c['checkpoint_id'],**r) for c in checkpoints for r in c['comparisons']],elapsed_s=time.monotonic()-started,detector_model_total_s=sum(r['elapsed_s'] for r in model_times),detector_peak_allocated_mib=detector_peak,pipeline_peak_allocated_mib=dam_peak,own_peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,model_revision=model_source['revision'],weights_sha256=model_source['files'][0]['sha256'],synthetic_input_used=False,external_messages_sent=0,robot_commands_sent=0,limits=['Model proposals not ground-truth counts','Small and crowded objects can be missed','RGB-D alignment can be ambiguous in repeated architecture','No forced 3-to-2 result','Historical recordings: offline inference availability timestamps preserved'])
 write(ROOT/'summary.json',summary);status.update(status='complete',stage='real_counts_and_cross_visit_history_exported',finished_unix_s=time.time(),summary=str(ROOT/'summary.json'));write(ROOT/'status.json',status);print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':
 try:full_run()
 except Exception:
  write(ROOT/'status.json',dict(status='failed',pid=os.getpid(),error=traceback.format_exc(),resume_supported=True));raise
