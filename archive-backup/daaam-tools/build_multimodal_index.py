"""Build versioned image CLIP + Sentence-T5 features with explicit text fallbacks."""
import argparse,json,time,hashlib
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import numpy as np
from PIL import Image
from daaam.utils.embedding import CLIPHandler,SentenceEmbeddingHandler,get_combined_embedding
BASE=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031')
def local(t):return datetime.fromtimestamp(t,ZoneInfo('Asia/Shanghai')).isoformat()
def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--device',default='cuda:4');a=p.parse_args();started=time.monotonic();out=a.root/'multimodal-index';out.mkdir(parents=True,exist_ok=True)
 rows=json.loads((BASE/'temporal-index/records.json').read_text());views={r['id']:r for r in json.loads((a.root/'object-views/records.json').read_text())};repairs=json.loads((a.root/'semantic-repair/repairs.json').read_text());byid={r['id']:r for r in rows};sessions=json.loads((BASE/'temporal-index/sessions.json').read_text());sessionmap={s['session_id']:s for s in sessions}
 for r in repairs:
  if r['repair_status']!='generated_unreviewed':continue
  if r['id'] in byid:continue
  t=r['timestamp_unix_s'];s=sessionmap[r['session_id']];row=dict(id=r['id'],source_node_id=r['source_node_id'],session_id=r['session_id'],capture_date=s['capture_date'],is_latest_recording=s['is_latest_recording'],description=r['description'],position_m=r['position_m'],layer='OBJECTS',semantic_id=r['semantic_id'],position_supported=True,observation_intervals=[dict(start_unix_s=t,end_unix_s=t,start_local=local(t),end_local=local(t))],first_observed_unix_s=t,last_observed_unix_s=t,nearby_frame_index=r['frame_index'],nearby_frame_timestamp_s=t,nearby_frame_note='Exact retry image with reconstructed geometric mask; not the original tracking mask',observation_source='recovered_RGBD_view',timestamp_precision='single retry view sample; not continuous presence',nearest_semantic_region=None,semantic_repair_status='generated_unreviewed');rows.append(row);byid[r['id']]=row
 clip=CLIPHandler(model_name='ViT-B-16',pretrained='/home/jialianzheng/daaam-runtime/models/clip-verified/ViT-B-16-state.pt',device=a.device);texts=[r['description'] for r in rows];text_clip=clip.extract_text_features(texts,batch_size=64);visual=text_clip.copy();valid=[i for i,r in enumerate(rows) if r['id'] in views and views[r['id']]['status']=='view_ready']
 for start in range(0,len(valid),48):
  ids=valid[start:start+48];images=[Image.open(views[rows[i]['id']]['crop_path']).convert('RGB') for i in ids];visual[ids]=clip.extract_image_features(images,batch_size=48)
  print('Visual encoded',start+len(ids),'/',len(valid),flush=True)
 sentence=SentenceEmbeddingHandler(model_name='/home/jialianzheng/daaam-runtime/models/sentence-t5-xl',device=a.device);sv=sentence.extract_text_embeddings(texts,batch_size=32,show_progress=False);sv=sv/np.maximum(np.linalg.norm(sv,axis=1,keepdims=True),1e-10);combined=get_combined_embedding(visual,sv,.5,.5)
 validset=set(valid)
 for i,r in enumerate(rows):
  view=views.get(r['id']);r['retrieval_feature_modality']='recovered_RGBD_image_CLIP+SentenceT5' if i in validset else 'description_CLIP_fallback+SentenceT5';r['retrieval_image_provenance']={k:view[k] for k in ['frame_index','timestamp_unix_s','source_rgb','mask_path','crop_path','mask_provenance']} if i in validset else None
 for x in [text_clip,visual,sv,combined]:assert np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-4)
 np.savez(out/'features.npz',ids=np.array([r['id'] for r in rows]),clip_text=text_clip.astype('float32'),clip_visual_or_fallback=visual.astype('float32'),sentence=sv.astype('float32'),combined=combined.astype('float32'),image_available=np.array([i in validset for i in range(len(rows))]))
 (out/'records.json').write_text(json.dumps(rows,ensure_ascii=False));(out/'sessions.json').write_text(json.dumps(sessions,ensure_ascii=False,indent=2));np.save(out/'embeddings.npy',combined.astype('float32'))
 report=dict(records=len(rows),actual_image_features=len(valid),text_clip_fallbacks=len(rows)-len(valid),new_retry_descriptions=sum(r.get('semantic_repair_status')=='generated_unreviewed' for r in rows),clip_model='OpenAI ViT-B-16',clip_dimension=visual.shape[1],sentence_model='sentence-transformers/sentence-t5-xl',sentence_dimension=sv.shape[1],sentence_input_format='raw description and raw English query; native runtime prefix features are kept in a separate experiment',combined_dimension=combined.shape[1],weights=dict(clip=.5,sentence=.5),normalization='L2 each modality, sqrt(weight) concatenation then L2; upstream get_combined_embedding',elapsed_s=time.monotonic()-started,limits=['Image crops use recovered geometric masks, not original selected masks','ViT-B-16 differs from upstream CODa PE and generic ViT-L-14 settings','Fallback rows explicitly use text CLIP; do not call them image features','No retrieval accuracy claim without held-out labels'])
 (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
 import subprocess,sys
 subprocess.run([sys.executable,str(Path(__file__).with_name('associate_repaired_regions.py'))],check=True)
if __name__=='__main__':main()
