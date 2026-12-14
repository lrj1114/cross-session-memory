"""Small evidence-grounded example; selected visible pillar, not an automatic census.
Saves original RGB, actual 2D mask, neutral DAM description and depth support.
"""
import os,sys,json,time
from pathlib import Path
sys.path[:0]=['/home/jialianzheng/DAAAM/src','/home/jialianzheng/daaam-ws/src/dam']
import numpy as np,cv2,torch
from PIL import Image
from ultralytics import FastSAM
from audit_private_geometry_inputs import ROOT,OUT
torch.set_num_threads(4);start=time.monotonic();work=OUT/'local-semantic-evidence';work.mkdir(exist_ok=False);D=ROOT/'datasets/20260914_111154';model=FastSAM('/home/jialianzheng/DAAAM/checkpoints/fastsam/FastSAM-x.pt');requests=[]
for i,x,y in [(100,430,85),(105,430,85)]:
 im=Image.open(D/'rgb'/f'{i:06d}.png').convert('RGB');result=model(im,device='cuda:0',imgsz=1024,retina_masks=True,verbose=False)[0];masks=result.masks.data.cpu().numpy()>.5;boxes=result.boxes.xyxy.cpu().numpy();choices=[]
 for j,(m,b) in enumerate(zip(masks,boxes)):
  if m[y,x] and b[3]-b[1]>120 and b[2]-b[0]<160 and m.sum()>1500:choices.append((m.sum(),j))
 if not choices:continue
 _,j=min(choices);mask=masks[j];mp=work/f'{i}-mask.png';Image.fromarray(mask.astype('uint8')*255).save(mp);im.save(work/f'{i}-rgb.png');overlay=np.array(im).copy();overlay[mask]=(overlay[mask]*.6+np.array([30,180,250])*.4).astype('uint8');Image.fromarray(overlay).save(work/f'{i}-overlay.png');requests.append((i,im,Image.fromarray(mask.astype('uint8')*255),mask,boxes[j]))
del model;torch.cuda.empty_cache()
from dam import DescribeAnythingModel,disable_torch_init
disable_torch_init();dam=DescribeAnythingModel(model_path='/home/jialianzheng/DAAAM/checkpoints/dam/DAM-3B',conv_mode='v1',prompt_mode='full+focal_crop')
K=np.array(json.loads((D/'camera_info.json').read_text())['intrinsics']);poses=np.loadtxt(OUT/'candidate-data/20260914_111154/pose/poses-aligned.txt').reshape(-1,4,4);times=json.loads((D/'timestamps.json').read_text());records=[]
for i,im,maskim,mask,box in requests:
 text=dam.get_panoptic_descriptions(image_pil=im,mask_pils=[maskim],query='<image>\nDescribe the masked region concisely. State the visible object and appearance; do not infer hidden parts.',streaming=False,temperature=0,max_new_tokens=100,batch_size=1)[0];depth=np.load(D/'depth'/f'{i:06d}.npy');v,u=np.where(mask&(depth>.3)&(depth<7));z=depth[v,u];P=np.column_stack(((u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1],z));T=poses[i];P=P@T[:3,:3].T+T[:3,3];low,high=np.percentile(P,[2,98],axis=0);r=dict(frame=i,session='20260914_111154',time_unix_s=times[i],mask_path=str(work/f'{i}-mask.png'),rgb_path=str(work/f'{i}-rgb.png'),overlay_path=str(work/f'{i}-overlay.png'),source_frame_url='/frame?session=20260914_111154&index='+str(i),description=text,position_m=np.median(P,axis=0).tolist(),depth_supported_bounds_m=[low.tolist(),high.tolist()],mask_valid_depth_fraction=float(len(z)/mask.sum()),bbox_2d=box.tolist(),selection='Analyst-selected visible pillar seed; FastSAM actual mask, not autonomous category discovery',physical_identity_verified=False,complete_object_geometry=False);records.append(r);print(i,text,flush=True)
(work/'records.json').write_text(json.dumps(dict(records=records,elapsed_s=time.monotonic()-start,peak_cuda_allocated_mib=torch.cuda.max_memory_allocated()/2**20,model='local DAM-3B',limits=['Two views of selected region, not independently verified physical identity','Depth-backed extent of visible surface, not complete object box','Fresh descriptions tied to exact saved masks and RGB']),ensure_ascii=False,indent=2))
