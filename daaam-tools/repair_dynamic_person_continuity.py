"""Offline per-frame person detections plus bidirectional image association.
Anchored to a previously reviewed native observation; not autonomous identity truth.
"""
from pathlib import Path
import json, numpy as np, torch, cv2
from PIL import Image,ImageDraw
from transformers import AutoConfig,AutoModelForZeroShotObjectDetection,AutoProcessor
B=Path('/home/jialianzheng/daaam-runtime'); D=B/'private-dynamics-20261107/input600'; O=B/'dynamic-continuity-20261112';O.mkdir(exist_ok=True)
torch.set_num_threads(4);cv2.setNumThreads(4)
modeldir=B/'models/grounding-dino-tiny'; cache=O/'person-detections.json'
if not cache.exists():
 p=AutoProcessor.from_pretrained(modeldir,local_files_only=True);cfg=AutoConfig.from_pretrained(modeldir,local_files_only=True);cfg.disable_custom_kernels=True
 m=AutoModelForZeroShotObjectDetection.from_pretrained(modeldir,config=cfg,local_files_only=True).cuda().eval(); rows=[]
 for i in range(110,191):
  im=Image.open(D/'rgb'/f'{i:06d}.png').convert('RGB');inp=p(images=im,text='person.',return_tensors='pt').to('cuda')
  with torch.inference_mode():out=m(**inp)
  r=p.post_process_grounded_object_detection(out,input_ids=inp.input_ids,threshold=.25,text_threshold=.2,target_sizes=[im.size[::-1]])[0]
  boxes=[]
  for box,s in sorted(zip(r['boxes'].cpu().tolist(),r['scores'].cpu().tolist()),key=lambda v:-v[1]):
   a=np.array(box);area=np.prod(a[2:]-a[:2]);duplicate=False
   for v in boxes:
    b=np.array(v['box']);inter=np.prod(np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])))
    if inter/(area+np.prod(b[2:]-b[:2])-inter+1e-6)>.5:duplicate=True
   if not duplicate:boxes.append({'box':box,'score':s})
  rows.append({'frame':i,'detections':boxes});print(i,len(boxes),flush=True)
 cache.write_text(json.dumps(rows))
rows=json.loads(cache.read_text());by={r['frame']:r for r in rows};images={i:cv2.imread(str(D/'rgb'/f'{i:06d}.png')) for i in by};gray={i:cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) for i,im in images.items()}
native=json.loads((B/'private-dynamics-20261107/verified-projection-records.json').read_text());anchor=next(r for r in native if r['frame']==146);u,v=anchor['uv']
options=[d for d in by[146]['detections'] if d['box'][0]<=u<=d['box'][2] and d['box'][1]<=v<=d['box'][3]]
assert options,'No detection containing reviewed anchor'
seed=min(options,key=lambda d:(d['box'][2]-d['box'][0])*(d['box'][3]-d['box'][1]));selected={146:{**seed,'association':'reviewed_native_point_seed'}}
for step in [-1,1]:
 prev=146
 for i in range(146+step,109 if step<0 else 191,step):
  box=np.array(selected[prev]['box']);mask=np.zeros(gray[prev].shape,np.uint8);x1,y1,x2,y2=box.astype(int);mask[max(0,y1):y2,max(0,x1):x2]=255
  pts=cv2.goodFeaturesToTrack(gray[prev],150,.01,4,mask=mask)
  if pts is None:break
  nxt,st,_=cv2.calcOpticalFlowPyrLK(gray[prev],gray[i],pts,None);back,sb,_=cv2.calcOpticalFlowPyrLK(gray[i],gray[prev],nxt,None);ok=(st.ravel()>0)&(sb.ravel()>0)&(np.linalg.norm(back-pts,axis=2).ravel()<1)
  if ok.sum()<6:break
  moved=nxt[ok].reshape(-1,2);delta=np.median((nxt-pts)[ok].reshape(-1,2),axis=0);pred=box+np.tile(delta,2);scores=[]
  for d in by[i]['detections']:
   b=np.array(d['box']);inter=np.prod(np.maximum(0,np.minimum(pred[2:],b[2:])-np.maximum(pred[:2],b[:2])));iou=inter/(np.prod(pred[2:]-pred[:2])+np.prod(b[2:]-b[:2])-inter+1e-6);support=np.mean((moved[:,0]>=b[0])&(moved[:,0]<=b[2])&(moved[:,1]>=b[1])&(moved[:,1]<=b[3]))
   if iou>.25 and support>.5:scores.append((iou+support,d,float(iou),float(support)))
  scores.sort(key=lambda r:-r[0])
  if not scores or (len(scores)>1 and scores[0][0]-scores[1][0]<.15):
   if abs(i-prev)<=5:continue
   break
  _,d,iou,support=scores[0];selected[i]={**d,'association':'bidirectional_LK_and_detector','reference_frame':prev,'iou':iou,'flow_support':support,'flow_points':int(ok.sum())};prev=i
result={'recording':'20260814_094002','frames':rows,'selected':selected,'anchor_frame':146,'method':'Grounding DINO tiny person each frame + forward/backward LK association from reviewed native frame146; no filled detections','scope':'81-frame local experiment; 2D identity candidate, not validated full-video tracking or new native 3D trajectory','native_record_count':len(native)}
(O/'continuity.json').write_text(json.dumps(result,indent=2));print('SELECTED',len(selected),min(selected),max(selected))
samples=list(range(110,191,5));sheet=Image.new('RGB',(1280,((len(samples)+3)//4)*205),'white');draw=ImageDraw.Draw(sheet)
for n,i in enumerate(samples):
 im=Image.fromarray(cv2.cvtColor(images[i],cv2.COLOR_BGR2RGB));dr=ImageDraw.Draw(im)
 if i in selected:dr.rectangle(selected[i]['box'],outline='lime',width=3)
 im.thumbnail((320,180));x=n%4*320;y=n//4*205;sheet.paste(im,(x,y));draw.text((x,y+180),f'{i} linked={i in selected}',fill='black')
sheet.save(O/'contact.jpg')
