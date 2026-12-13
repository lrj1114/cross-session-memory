"""Reusable calibrated, movable-masked local image matcher."""
import os,json
from pathlib import Path
os.environ.setdefault('TORCH_HOME','/home/jialianzheng/daaam-runtime/models/lightglue')
import numpy as np
import torch
from lightglue import SuperPoint,LightGlue
from lightglue.utils import load_image
from ultralytics import YOLO
from find_rgbd_loops import make_intr,verify,verify_single_depth
from scipy.spatial.transform import Rotation

class StaticRGBDMatcher:
 def __init__(self,datasets):
  torch.set_num_threads(3)
  self.datasets={k:Path(v) for k,v in datasets.items()};self.intr={s:make_intr(json.loads((d/'camera_info.json').read_text())) for s,d in self.datasets.items()}
  self.extractor=SuperPoint(max_num_keypoints=2048).eval().cuda();self.matcher=LightGlue(features='superpoint',mp=True).eval().cuda();self.detector=YOLO('/home/jialianzheng/daaam-runtime/models/yolo11n.pt');self.cache={}
 @torch.inference_mode()
 def frame(self,s,i):
  key=(s,i)
  if key not in self.cache:
   d=self.datasets[s];path=d/'rgb'/f'{i:06d}.png';f=self.extractor.extract(load_image(path).cuda(),resize=640);uv=f['keypoints'][0].cpu().numpy()
   boxes=self.detector.predict(str(path),device=0,conf=.2,verbose=False)[0].boxes;valid=np.ones(len(uv),bool)
   for box,cls in zip(boxes.xyxy.cpu().numpy(),boxes.cls.cpu().numpy()):
    if cls not in [0,1,2,3,5,6,7,14,15,16,17,18,19,20,21,22,23]:continue
    x1,y1,x2,y2=box;valid &= ~((uv[:,0]>=x1-8)&(uv[:,0]<=x2+8)&(uv[:,1]>=y1-8)&(uv[:,1]<=y2+8))
   if len(self.cache)>=64:self.cache.pop(next(iter(self.cache)))
   self.cache[key]=(f,uv,valid,np.load(d/'depth'/f'{i:06d}.npy'))
  return self.cache[key]
 @torch.inference_mode()
 def measure(self,a,i,b,j):
  fa,x,va,da=self.frame(a,i);fb,y,vb,db=self.frame(b,j)
  m=self.matcher({'image0':fa,'image1':fb})['matches'][0].cpu().numpy();m=m[va[m[:,0]]&vb[m[:,1]]]
  return verify(x[m[:,0]],y[m[:,1]],da,db,self.intr[a],min_pnp_ratio=.25,intr_b=self.intr[b])
 @torch.inference_mode()
 def measure_single_bidirectional(self,a,i,b,j):
  fa,x,va,da=self.frame(a,i);fb,y,vb,db=self.frame(b,j)
  matches=self.matcher({'image0':fa,'image1':fb})['matches'][0].cpu().numpy();matches=matches[va[matches[:,0]]&vb[matches[:,1]]]
  x=x[matches[:,0]];y=y[matches[:,1]]
  e=verify_single_depth(x,y,da,db,self.intr[a],intr_b=self.intr[b])
  f=verify_single_depth(y,x,db,da,self.intr[b],intr_b=self.intr[a])
  if not e or not f:return None
  # Both images independently supply 3D in opposite directions. Never admit
  # a one-way solution with missing target depth as a validated graph edge.
  delta=np.array(f['T_b_a'])@np.array(e['T_b_a'])
  translation=float(np.linalg.norm(delta[:3,3]));angle=float(np.rad2deg(Rotation.from_matrix(delta[:3,:3]).magnitude()))
  if translation>.05 or angle>.5:return None
  if min(e['independent_depth_matches'],f['independent_depth_matches'])<8:return None
  return {**e,'method':'bidirectional_single_depth_PnP','reverse_translation_m':translation,'reverse_rotation_deg':angle,'reverse_measurement':f}
