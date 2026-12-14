"""Search dual-depth cross-session camera anchors. Candidates require background review.
No endpoint prior, no automatic map or entity promotion. Each session uses its own camera calibration.
"""
import argparse,json,os,time
from pathlib import Path
os.environ.setdefault('TORCH_HOME','/home/jialianzheng/daaam-runtime/models/lightglue')
import numpy as np,cv2,torch
from lightglue import SuperPoint,LightGlue
from lightglue.utils import load_image
from find_rgbd_loops import make_intr,verify
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--target',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--step',type=int,default=120);p.add_argument('--reference-range',nargs=2,type=int);p.add_argument('--target-range',nargs=2,type=int);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
cams=[json.loads((x/'camera_info.json').read_text()) for x in [a.reference,a.target]]
intr_b=make_intr(cams[1])
intr=make_intr(cams[0]);Ps=[np.loadtxt(x/'pose/poses.txt').reshape(-1,4,4) for x in [a.reference,a.target]]
torch.set_num_threads(4);cv2.setNumThreads(4);cv2.setRNGSeed(17)
extractor=SuperPoint(max_num_keypoints=2048).eval().cuda();matcher=LightGlue(features='superpoint',mp=True).eval().cuda();features=[{},{}];depths=[{},{}];anchors=[];checked=0;start=time.monotonic()
with torch.inference_mode():
 for n,path in enumerate([a.reference,a.target]):
  bounds=[a.reference_range,a.target_range][n] or [0,len(Ps[n])]
  for i in range(*bounds,a.step):features[n][i]=extractor.extract(load_image(path/'rgb'/f'{i:06d}.png').cuda(),resize=640)
 for i,fi in features[0].items():
  for j,fj in features[1].items():
   checked+=1;m=matcher({'image0':fi,'image1':fj})['matches'][0].cpu().numpy()
   if len(m)<30:continue
   for n,k,path in [(0,i,a.reference),(1,j,a.target)]:
    if k not in depths[n]:depths[n][k]=np.load(path/'depth'/f'{k:06d}.npy')
   x=fi['keypoints'][0,m[:,0]].cpu().numpy();y=fj['keypoints'][0,m[:,1]].cpu().numpy();e=verify(x,y,depths[0][i],depths[1][j],intr,min_pnp_ratio=.25,intr_b=intr_b)
   if e:
    e.update(reference_frame=i,target_frame=j,target_pose_in_reference=(Ps[0][i]@np.linalg.inv(np.array(e['T_b_a']))).tolist(),background_verified=False)
    anchors.append(e);np.savez_compressed(a.output/f'matches-{i}-{j}.npz',reference=x,target=y);print('anchor',i,j,e['inliers'],flush=True)
  print('reference',i,'anchors',len(anchors),flush=True)
  (a.output/'anchors.json').write_text(json.dumps({'reference':str(a.reference),'target':str(a.target),'anchors':anchors,'checked_pairs':checked,'completed':False},indent=2))
(a.output/'anchors.json').write_text(json.dumps({'reference':str(a.reference),'target':str(a.target),'anchors':anchors,'checked_pairs':checked,'completed':True,'elapsed_s':time.monotonic()-start,'limits':['Dual-depth matches may be similar movable objects; fixed-background review required','Reference map is estimated, not surveyed ground truth','No coordinates changed or maps merged']},indent=2))
