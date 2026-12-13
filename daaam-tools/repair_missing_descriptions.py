"""Retry missing object descriptions with auditable recovered RGB-D mask proposals.
Original graphs remain untouched. All recovered descriptions retain unreviewed provenance.
"""
import argparse,json,time
from pathlib import Path
from PIL import Image,ImageDraw
import spark_dsg as sd
BASE=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031')
def main():
 p=argparse.ArgumentParser();p.add_argument('--views',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--batch',type=int,default=12);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 from daaam.query_manager.dam.services import DAMAgentPanoptic
 started=time.monotonic();model=DAMAgentPanoptic(model_path='/home/jialianzheng/DAAAM/checkpoints/dam/DAM-3B',conv_mode='v1',prompt_mode='focal_prompt');views=json.loads((a.views/'records.json').read_text());missing=[r for r in views if not r['description'] and r['status']=='view_ready'];existing=a.output/'repairs.json';repairs=json.loads(existing.read_text()) if existing.exists() else [];done={r['id'] for r in repairs};todo=[r for r in missing if r['id'] not in done]
 for start in range(0,len(todo),a.batch):
  batch=todo[start:start+a.batch];pairs=[(Image.open(r['source_rgb']).convert('RGB'),[Image.open(r['mask_path']).convert('L')]) for r in batch];t=time.monotonic()
  result=model.query_multi_image_multi_mask(pairs,batch_size=a.batch,temperature=0,max_new_tokens=112)
  if len(result)!=len(batch):raise RuntimeError('DAM image result cardinality mismatch; do not misassign descriptions')
  for row,descs in zip(batch,result):
   text=descs[0].strip() if len(descs)==1 else '';valid=sum(c.isalpha() for c in text)>8 and text.lower()!='unknown';repairs.append(dict(row,description=text,repair_status='generated_unreviewed' if valid else 'retry_failed',previous_description='',model='DAM-3B',batch_elapsed_s=time.monotonic()-t))
  existing.write_text(json.dumps(repairs,ensure_ascii=False,indent=2));print('Repaired attempts',len(repairs),'/',len(missing),flush=True)
 summaries=[]
 for session in ['20260827_151638','20260911_151539','20260914_111154']:
  dest=a.output/session;dest.mkdir(exist_ok=True);g=sd.DynamicSceneGraph.load(str(BASE/'semantics'/session/'clustered_dsg_with_summaries.json'));lookup={r['source_node_id']:r for r in repairs if r['session_id']==session and r['repair_status']=='generated_unreviewed'};applied=[]
  for node in g.get_layer('OBJECTS').nodes:
   record=lookup.get(str(node.id))
   if not record:continue
   meta=dict(node.attributes.metadata.get());meta.update(description=record['description'],semantic_repair=dict(status='DAM description from recovered geometric mask, not human reviewed',source_rgb=record['source_rgb'],mask_path=record['mask_path'],source_frame=record['frame_index'],timestamp=record['timestamp_unix_s'],original_description=record['previous_description']));meta.pop('clip_feature',None);node.attributes.metadata.set(meta);applied.append(record['id'])
  g.save(str(dest/'dsg-repaired.json'));before=sum(not r['description'] for r in views if r['session_id']==session);summaries.append(dict(session=session,missing_before=before,retry_generated=len(applied),missing_after=before-len(applied),human_validated_repairs=0))
 report=dict(sessions=summaries,elapsed_s=time.monotonic()-started,attempted=len(repairs),method='DAM-3B on recovered depth-consistent oriented-box masks',limitations=['Masks reconstructed from geometry, not original tracker masks','Descriptions remain model predictions; generated count is not accuracy','No valid RGB-D view means object is left undescribed; no invented text'])
 (a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
 # Contact sheet for actual manual spot checks, labelled with IDs and prediction snippets.
 sample=repairs[::max(1,len(repairs)//24)][:24];font=None
 from PIL import ImageFont
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',13);sheet=Image.new('RGB',(1440,6*220),'white');draw=ImageDraw.Draw(sheet)
 for i,r in enumerate(sample):
  crop=Image.open(r['crop_path']);crop.thumbnail((350,160));x=(i%4)*360;y=(i//4)*220;sheet.paste(crop,(x,y));draw.text((x,y+160),r['id'],fill='black',font=font);text=r['description'][:92]
  import textwrap
  draw.multiline_text((x,y+178),'\n'.join(textwrap.wrap(text,44)),fill='black',font=font)
 sheet.save(a.output/'repair-contact-sheet.jpg',quality=92)
if __name__=='__main__':main()
