"""Exact same native geometry settings/hold-out frames for historical and native poses."""
from pathlib import Path
import argparse
import json,numpy as np,cv2
from scipy.spatial import cKDTree
from evaluate_private_geometry_ablation import mesh,distances
B=Path('/home/jialianzheng/daaam-runtime');O=B/'odometry-comparison-20261106';D=B/'trajectory-fix-20261030/data';K=np.array(json.loads((O/'dataset/camera_info.json').read_text())['intrinsics']);variants=[('historical_vo_loop',B/'visual-height-20261106/mid-before'),('rgbd_ground_loop',B/'visual-height-20261106/mid-after'),('rgbd-full-v1',O/'dense-rgbd-mid'),('rgbdi-full-v1',O/'dense-rgbdi-mid')];out=[];cv2.setNumThreads(3)
parser=argparse.ArgumentParser();parser.add_argument('--variant',action='append',help='name=existing geometry output directory');parser.add_argument('--output',type=Path,default=O/'dense-fusion-comparison.json');args=parser.parse_args()
if args.variant:variants=[(s.split('=',1)[0],Path(s.split('=',1)[1])) for s in args.variant]
for name,w in variants:
 r=json.loads((w/'report.json').read_text());assert r['train_indices']==list(range(2400,2460))+list(range(2480,2540))+list(range(2560,2620));assert len(r['heldout_indices'])==60 and r['native_integrated_frames']==180
 P=np.loadtxt(r['pose_path']).reshape(-1,4,4);V,F=mesh(w/'native/backend/mesh.ply');tri=V[F,:3];tree=cKDTree(tri.mean(1));per=[]
 for i in r['heldout_indices']:
  d=np.load(D/'depth'/f'{i:06d}.npy');d=cv2.resize(d,(640,360),interpolation=cv2.INTER_NEAREST);edge=cv2.dilate(d,np.ones((3,3),np.uint8))-cv2.erode(d,np.ones((3,3),np.uint8));v,u=np.mgrid[0:360:4,0:640:4];z=d[::4,::4];valid=(z>.3)&(z<7)&np.isfinite(z)&(edge[::4,::4]<.15);zz=z[valid];pts=np.column_stack(((u[valid]-K[0,2])*zz/K[0,0],(v[valid]-K[1,2])*zz/K[1,1],zz));W=pts@P[i,:3,:3].T+P[i,:3,3];ds=distances(W[::3],tri,tree);per.append({'frame':i,'median_m':float(np.median(ds)),'p90_m':float(np.percentile(ds,90)),'within_10cm':float(np.mean(ds<.1))})
 rep={'name':name,'train_frames':180,'heldout_frames':60,'voxel_m':r['voxel_m'],'truncation_m':r['truncation_m'],'median_surface_m':float(np.median([x['median_m'] for x in per])),'median_p90_surface_m':float(np.median([x['p90_m'] for x in per])),'within_10cm':float(np.mean([x['within_10cm'] for x in per])),'vertices':len(V),'faces':len(F),'per_frame':per};out.append(rep);print(name,{k:v for k,v in rep.items() if k!='per_frame'},flush=True)
args.output.write_text(json.dumps({'variants':out,'source_frames':[2400,2639],'same_heldout_indices':True,'same_training_indices':True,'same_voxel_and_truncation':True,'metric':'Exact point-triangle distance over 16 nearest triangle centroids; depth discontinuities excluded; per-frame quantile then across-frame median','not_absolute_accuracy':True},indent=2))
