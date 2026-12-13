import json,os,time
from pathlib import Path
import numpy as np,torch,cv2
from PIL import Image,ImageDraw
from ultralytics import FastSAM
R=Path('/home/jialianzheng');O=R/'daaam-runtime/view-quality-20261105';O.mkdir(exist_ok=True)
views={v['id']:v for v in json.loads((R/'daaam-runtime/improvements-20261102/object-views/records.json').read_text())}
model=FastSAM(str(R/'DAAAM/checkpoints/fastsam/FastSAM-x.pt'));rows=[]
for key in ['20260827_151638:O(371)','20260911_151539:O(400)']:
 v=views[key];im=Image.open(v['source_rgb']).convert('RGB');old=np.array(Image.open(R/v['mask_path']))>0;start=time.monotonic()
 result=model(np.array(im),device=4,retina_masks=True,imgsz=1024,conf=.25,iou=.9,verbose=False)[0]
 masks=result.masks.data.cpu().numpy()>0.5 if result.masks is not None else []
 candidates=[]
 for j,m in enumerate(masks):
  inter=int((m&old).sum());area=int(m.sum());oldarea=int(old.sum());iou=inter/max(1,area+oldarea-inter);coverage=inter/max(1,oldarea)
  if inter<20:continue
  candidates.append(dict(mask=j,area=area,iou=iou,seed_coverage=coverage,score=iou+.25*coverage,box=result.boxes.xyxy[j].cpu().tolist()))
 candidates.sort(key=lambda x:x['score'],reverse=True);thumbs=[]
 for c in candidates[:6]:
  m=masks[c['mask']];rgb=np.array(im);rgb[~m]=(rgb[~m]*.25+160*.75).astype('uint8');x0,y0,x1,y1=map(int,c['box']);pad=15;x0=max(0,x0-pad);y0=max(0,y0-pad);x1=min(im.width,x1+pad);y1=min(im.height,y1+pad);thumb=Image.fromarray(rgb).crop((x0,y0,x1,y1));thumb.thumbnail((330,260));canvas=Image.new('RGB',(350,300),'white');canvas.paste(thumb,((350-thumb.width)//2,25));ImageDraw.Draw(canvas).text((5,5),f"mask{c['mask']} iou{c['iou']:.2f} coverage{c['seed_coverage']:.2f}",fill='black');thumbs.append(canvas)
 sheet=Image.new('RGB',(350*max(1,min(3,len(thumbs))),300*max(1,(len(thumbs)+2)//3)),'white')
 for n,t in enumerate(thumbs):sheet.paste(t,((n%3)*350,(n//3)*300))
 name=key.replace(':','_').replace('(','').replace(')','');sheet.save(O/(name+'-proposals.jpg'));rows.append(dict(id=key,candidates=candidates[:6],elapsed_s=time.monotonic()-start));print(rows[-1],flush=True)
(O/'probe.json').write_text(json.dumps(rows,indent=2))
