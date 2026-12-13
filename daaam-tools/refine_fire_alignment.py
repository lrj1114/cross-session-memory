"""Learned matching of multiple real background views, with independent metric checks."""
import os
os.environ.setdefault('TORCH_HOME','/home/jialianzheng/daaam-runtime/models/lightglue')
import json,time
from pathlib import Path
import numpy as np,torch,cv2
from PIL import Image
from lightglue import SuperPoint,LightGlue
from lightglue.utils import load_image
from fire_checkpoint_alignment import scene_alignment
from fire_vision_core import compare_visits
ROOT=Path('/home/jialianzheng/daaam-runtime/fire-vision-20261103');BASE=ROOT.parent/'multi-session-20261031';start=time.monotonic();torch.set_num_threads(4);cv2.setNumThreads(4)
groups=json.loads((ROOT/'counted-visits.json').read_text());extractor=SuperPoint(max_num_keypoints=2048).eval().cuda();matcher=LightGlue(features='superpoint',mp=True).eval().cuda();features={};images={};depths={};intr={};poses={};selected={};attempts=[]
def load(s,i):
 key=(s,i);d=BASE/'datasets'/s
 if key not in features:
  features[key]=extractor.extract(load_image(d/'rgb'/f'{i:06d}.png').cuda(),resize=1024);images[key]=np.array(Image.open(d/'rgb'/f'{i:06d}.png').convert('RGB'));depths[key]=np.load(d/'depth'/f'{i:06d}.npy')
 if s not in intr:intr[s]=np.array(json.loads((d/'camera_info.json').read_text())['intrinsics']);poses[s]=np.loadtxt(d/'pose/poses.txt').reshape(-1,4,4)
 return key
with torch.inference_mode():
 for g in groups:
  frames=sorted(x['frame_index'] for x in g['frames']);ids=list(dict.fromkeys([g['reference_frame']]+g['evidence_frames']+[frames[i] for i in np.linspace(0,len(frames)-1,min(5,len(frames)),dtype=int)]));selected[g['group_id']]=ids
  for i in ids:load(g['session_id'],i)
 print('feature frames',len(features),flush=True)
 checkpoints=[]
 for g in sorted(groups,key=lambda g:g['first_observed_at']):
  best=None;target=None
  for cp in checkpoints:
   a=cp['visits'][0]
   if a['session_id']==g['session_id']:continue
   for i in selected[a['group_id']]:
    for j in selected[g['group_id']]:
     ak=(a['session_id'],i);bk=(g['session_id'],j);pairs=matcher({'image0':features[ak],'image1':features[bk]})['matches'][0].cpu().numpy()
     if len(pairs)<15:continue
     pa=features[ak]['keypoints'][0,pairs[:,0]].cpu().numpy();pb=features[bk]['keypoints'][0,pairs[:,1]].cpu().numpy();boxes_a=[d['box'] for f in a['frames'] if f['frame_index']==i for d in f['detections']];boxes_b=[d['box'] for f in g['frames'] if f['frame_index']==j for d in f['detections']]
     result=scene_alignment(images[ak],depths[ak],intr[ak[0]],images[bk],depths[bk],intr[bk[0]],boxes_a,boxes_b,points_a=pa,points_b=pb)
     if result['accepted']:
      Ta=poses[ak[0]][i];Tb=poses[bk[0]][j];aa=(np.array(a['reference_anchors_m'])-Ta[:3,3])@Ta[:3,:3];bb=(np.array(g['reference_anchors_m'])-Tb[:3,3])@Tb[:3,:3];R=np.array(result['rotation_b_to_a']);t=np.array(result['translation_b_to_a']);mapped=bb@R.T+t;dist=np.linalg.norm(aa[:,None,:]-mapped[None,:,:],axis=-1);res=float(np.median(np.min(dist,axis=0)));result['equipment_anchor_median_residual_m']=res
      result['checkpoint_scope_consistent']=res<=1.5
      if res>1.5:result['scope_warning']='Background geometrically aligned; equipment position/inspection boundary changed, count comparison remains uncertain'
     row=dict(source=a['group_id'],target=g['group_id'],frame_a=i,frame_b=j,learned_matches=len(pairs),**result);attempts.append(row)
     if result['accepted'] and (best is None or result['inliers']>best['inliers']):
      best=row;target=cp
      np.savez_compressed(ROOT/f'alignment-{a["session_id"]}-{i}-{g["session_id"]}-{j}.npz',points_a=pa,points_b=pb)
   print('checked',a['group_id'],g['group_id'],'accepted best',best['inliers'] if best else 0,flush=True)
  if target is None:checkpoints.append(dict(checkpoint_id='auto-fire-'+str(len(checkpoints)),visits=[g],baseline_policy='earliest qualified real visit; no permanent normality assumed',comparisons=[]))
  else:g['alignment_to_first_visit']=best;target['visits'].append(g)
 for cp in checkpoints:
  baseline=cp['visits'][0];cp['baseline_visit']=baseline['visit']
  for v in cp['visits']:
   if v['visit']!=baseline['visit']:
    scope=v.get('alignment_to_first_visit',{}).get('checkpoint_scope_consistent',False)
    cp['comparisons'].append(dict(compare_visits(baseline,dict(v,qualified=v['qualified'] and scope)),checkpoint_scope_consistent=scope))
(ROOT/'learned-alignment-attempts.json').write_text(json.dumps(attempts,ensure_ascii=False,indent=2));(ROOT/'checkpoint-history.json').write_text(json.dumps(checkpoints,ensure_ascii=False,indent=2));summary=json.loads((ROOT/'summary.json').read_text());initial=json.loads((ROOT/'initial/summary.json').read_text());summary.update(first_full_inference_elapsed_s=initial['elapsed_s'],first_full_inference_frames=initial['total_inferred_frames'],first_full_pipeline_peak_allocated_mib=initial['pipeline_peak_allocated_mib'],learned_alignment_elapsed_s=time.monotonic()-start,accepted_cross_visit_alignments=sum(x['accepted'] for x in attempts),cross_visit_pairs_examined=len(attempts),checkpoints=len(checkpoints),comparisons=[dict(checkpoint_id=c['checkpoint_id'],**r) for c in checkpoints for r in c['comparisons']],classification_crosscheck='Two-view CLIP veto of clear bollard/bin predictions; other disagreement kept as uncertainty',available_at=time.time());summary['cached_reprocess_elapsed_s']=summary.pop('elapsed_s',summary.get('cached_reprocess_elapsed_s',0));summary['cross_visit_alignment_units']='accepted view pairs, not unique checkpoints';(ROOT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));status=json.loads((ROOT/'status.json').read_text());status.update(status='complete',stage='real_count_and_learned_cross_visit_alignment_completed',finished_unix_s=time.time());(ROOT/'status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2));print(json.dumps(summary,ensure_ascii=False,indent=2))
