"""Grounding DINO real-image inference; no fixed physical counts."""
import time
from pathlib import Path
import torch
from transformers import AutoConfig,AutoModelForZeroShotObjectDetection,AutoProcessor
from fire_vision_core import nms
MODEL=Path('/home/jialianzheng/daaam-runtime/models/grounding-dino-tiny')
class FireDetector:
 def __init__(self,device='cuda:0',threshold=.25):
  self.device=device;self.threshold=threshold
  self.processor=AutoProcessor.from_pretrained(MODEL,local_files_only=True)
  cfg=AutoConfig.from_pretrained(MODEL,local_files_only=True);cfg.disable_custom_kernels=True
  self.model=AutoModelForZeroShotObjectDetection.from_pretrained(MODEL,config=cfg,local_files_only=True).to(device).eval()
 def detect(self,images):
  text=['fire extinguisher. fire hydrant.']*len(images);inputs=self.processor(images=images,text=text,return_tensors='pt',padding=True).to(self.device);torch.cuda.synchronize();start=time.perf_counter()
  with torch.inference_mode():outputs=self.model(**inputs)
  torch.cuda.synchronize();elapsed=time.perf_counter()-start
  results=self.processor.post_process_grounded_object_detection(outputs,input_ids=inputs.input_ids,threshold=self.threshold,text_threshold=.22,target_sizes=[im.size[::-1] for im in images]);rows=[]
  for im,result in zip(images,results):
   out=[]
   for box,score,label in zip(result['boxes'].cpu().tolist(),result['scores'].cpu().tolist(),result['text_labels']):
    label=label.lower();kind='fire_extinguisher' if 'extinguisher' in label and 'hydrant' not in label else 'fire_hydrant' if 'hydrant' in label and 'extinguisher' not in label else None
    if kind is None:continue
    box=[max(0,min(im.width,float(box[0]))),max(0,min(im.height,float(box[1]))),max(0,min(im.width,float(box[2]))),max(0,min(im.height,float(box[3])))]
    if box[2]-box[0]<3 or box[3]-box[1]<6:continue
    out.append(dict(box=box,score=float(score),concept=kind,raw_label=label))
   rows.append(nms(out,.4,class_agnostic=True))
  return rows,elapsed
