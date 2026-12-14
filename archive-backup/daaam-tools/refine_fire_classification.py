"""Independent crop/text similarity veto for visual descriptions on tiny objects."""
import json,time,shutil
from pathlib import Path
import numpy as np
from PIL import Image
from daaam.utils.embedding import CLIPHandler
from fire_vision_core import non_equipment_veto
ROOT=Path('/home/jialianzheng/daaam-runtime/fire-vision-20261103');BASE=ROOT.parent/'multi-session-20261031';initial=ROOT/'initial';initial.mkdir(exist_ok=True)
for name in ['summary.json','verification.json','checkpoint-history.json','counted-visits.json','alignment-attempts.json']:
 if not (initial/name).exists():shutil.copyfile(ROOT/name,initial/name)
verify=json.loads((initial/'verification.json').read_text());keys=[k for k,v in verify.items() if v['accepted']];images=[];pairs=[]
for key in keys:
 for e in verify[key]['evidence']:
  s=key.split(':')[0];im=Image.open(BASE/'datasets'/s/'rgb'/f'{e["frame_index"]:06d}.png').convert('RGB');x0,y0,x1,y1=e['box'];dx=(x1-x0)*.08;dy=(y1-y0)*.08;im=im.crop((max(0,x0-dx),max(0,y0-dy),min(im.width,x1+dx),min(im.height,y1+dy)));images.append(im);pairs.append((key,e['frame_index']))
labels=['fire_extinguisher','fire_hydrant','traffic_bollard','trash_bin','sign_or_picture'];prompts=['a photo of a portable fire extinguisher with a handle and hose','a photo of an outdoor fire hydrant with side nozzles','a photo of a traffic bollard or black and yellow striped cone','a photo of a metal trash bin','a photo of a sign, poster, or picture of fire equipment']
model=CLIPHandler(model_name='ViT-B-16',pretrained='/home/jialianzheng/daaam-runtime/models/clip-verified/ViT-B-16-state.pt',device='cuda:0');text=model.extract_text_features(prompts);visual=model.extract_image_features(images,batch_size=32);scores=visual@text.T;results={}
for (key,i),score in zip(pairs,scores):
 order=np.argsort(-score);results.setdefault(key,[]).append(dict(frame_index=i,top_class=labels[order[0]],margin=float(score[order[0]]-score[order[1]]),scores={c:float(v) for c,v in zip(labels,score)}))
rejected=[]
for key in keys:
 evidence=results[key];veto=non_equipment_veto(evidence)
 verify[key]['clip_crosscheck']=evidence
 if veto:verify[key]['accepted']=False;verify[key]['rejection_reason']='CLIP crop comparison favors non-equipment over the two fire classes';rejected.append(key)
(ROOT/'verification.json').write_text(json.dumps(verify,ensure_ascii=False,indent=2));(ROOT/'classification-crosscheck.json').write_text(json.dumps(dict(prompts=prompts,tracks_checked=len(keys),vetoed=rejected,results=results,method='independent CLIP category veto; no accuracy claim without human reference'),ensure_ascii=False,indent=2));print('checked',len(keys),'vetoed',len(rejected));print(rejected)
