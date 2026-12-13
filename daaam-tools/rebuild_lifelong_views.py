"""Re-segment actual RGB evidence; geometry supplies a seed, never a true instance ID.
Preserves old features, captions and identity candidates. No synthetic image pixels.
"""
import argparse,json,time,sys,resource
from pathlib import Path
from collections import defaultdict
import numpy as np,torch
from PIL import Image
from ultralytics import FastSAM
BASE=Path('/home/jialianzheng');OUT=BASE/'daaam-runtime/view-quality-20261105';DATA=BASE/'daaam-runtime/multi-session-20261031'
p=argparse.ArgumentParser();p.add_argument('--device',type=int,default=4);a=p.parse_args();OUT.mkdir(exist_ok=True);dest=OUT/'evidence';dest.mkdir(exist_ok=True)
sys.path.insert(0,str(BASE/'daaam-tools'));from lifelong_memory_api import LifelongMemory
memory=LifelongMemory();memory.load();old=memory.views;groups=defaultdict(list)
for key in memory.lookup:groups[old[key]['source_rgb']].append(key)
model=FastSAM(str(BASE/'DAAAM/checkpoints/fastsam/FastSAM-x.pt'));records={};started=time.monotonic();torch.cuda.set_device(a.device);torch.cuda.init();torch.cuda.reset_peak_memory_stats(a.device)
def save():
 report={'records':records,'method':'Actual RGB FastSAM proposals, selected using geometric seed agreement; plain RGB context always preserved','thresholds':{'min_iou':.18,'min_seed_coverage':.55,'min_score_margin':.06,'max_image_area_fraction':.35},'identity_recomputed':False,'captions_regenerated':False,'visual_accuracy_verified':False,'elapsed_s':time.monotonic()-started,'unique_frames':len(groups),'completed_observations':len(records),'peak_cuda_allocated_mib':torch.cuda.max_memory_allocated(a.device)/2**20}
 temp=OUT/'views.tmp';temp.write_text(json.dumps(report,ensure_ascii=False,indent=2));temp.replace(OUT/'views.json')
for frame,keys in groups.items():
 im=Image.open(frame).convert('RGB');result=model(im,device=a.device,retina_masks=True,imgsz=1024,conf=.25,iou=.9,verbose=False)[0];masks=result.masks.data.cpu().numpy()>0.5 if result.masks is not None else np.zeros((0,im.height,im.width),bool);areas=masks.sum(axis=(1,2));boxes=result.boxes.xyxy.cpu().numpy() if len(masks) else []
 for key in keys:
  v=old[key];seed=np.array(Image.open(BASE/v['mask_path']))>0;assert seed.shape==(im.height,im.width);x0,y0,x1,y1=v['pixel_bbox'];seedarea=int(seed.sum());candidates=[]
  for j,m in enumerate(masks):
   inter=int((m[y0:y1,x0:x1]&seed[y0:y1,x0:x1]).sum());area=int(areas[j]);coverage=inter/max(seedarea,1);iou=inter/max(area+seedarea-inter,1)
   if inter<20:continue
   candidates.append(dict(index=j,iou=iou,seed_coverage=coverage,area_px=area,area_fraction=area/(im.width*im.height),score=iou+.25*coverage,box=boxes[j].tolist()))
  candidates.sort(key=lambda c:c['score'],reverse=True);c=candidates[0] if candidates else None;margin=c['score']-(candidates[1]['score'] if len(candidates)>1 else 0) if c else 0
  accepted=bool(c and c['iou']>=.18 and c['seed_coverage']>=.55 and margin>=.06 and c['area_fraction']<=.35)
  box=c['box'] if accepted else v['pixel_bbox'];bx0,by0,bx1,by1=box;pad=max(im.width*.025,.2*max(bx1-bx0,by1-by0));cx=(bx0+bx1)/2;cy=(by0+by1)/2;halfwidth=max((bx1-bx0)/2+pad,im.width*.075);halfheight=max((by1-by0)/2+pad,im.height*.10);context=[max(0,int(cx-halfwidth)),max(0,int(cy-halfheight)),min(im.width,int(cx+halfwidth)+1),min(im.height,int(cy+halfheight)+1)]
  stem=key.replace(':','_').replace('(','').replace(')','');cp=dest/(stem+'-context.jpg');im.crop(context).save(cp,quality=95)
  rec=dict(id=key,frame_index=v['frame_index'],session_id=v['session_id'],source_rgb=frame,source_resolution=list(im.size),context_bbox=context,context_path=str(cp),original_diagnostic_path=str(BASE/v['crop_path']),proposal_accepted=accepted,identity_verified=False,caption_correspondence_verified=False,selection_margin=margin,candidates=candidates[:3],status_zh='二维分割候选，尚未核验完整物体及跨期身份' if accepted else '二维分割未通过门槛，仅显示原始局部画面；目标范围不确定',provenance_zh='从原始RGB直接裁剪并保留背景；几何框只用于定位候选，未按深度挖空图像。')
  if accepted:
   mask=masks[c['index']];yy,xx=np.where(mask);mb=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)];rgb=np.array(im);rgb[~mask]=235;mp=dest/(stem+'-segmentation.jpg');Image.fromarray(rgb).crop(mb).save(mp,quality=95);fullmask=dest/(stem+'-mask.png');Image.fromarray(mask.astype('uint8')*255).save(fullmask);rec.update(segmentation_path=str(mp),segmentation_mask_path=str(fullmask),segmentation_bbox=mb)
  records[key]=rec
 save()
 if len(records)%20< len(keys):print(json.dumps({'completed':len(records),'accepted':sum(v['proposal_accepted'] for v in records.values())}),flush=True)
save();print('Finished',len(records),'observations',flush=True)
