"""Held-out geometry and non-floor temporal consistency for the RGB-D floor experiment."""
from pathlib import Path
import json,time
import cv2,numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from evaluate_private_geometry_ablation import mesh,distances
import argparse
p=argparse.ArgumentParser();p.add_argument('--prefix',default='local');args=p.parse_args()
B=Path('/home/jialianzheng/daaam-runtime');O=B/'visual-height-20261106';D=B/'trajectory-fix-20261030/data';old=np.loadtxt(D/'pose/poses.txt').reshape(-1,4,4);new=np.loadtxt(O/'rgbd-ground-loop-v2/pose/poses.txt').reshape(-1,4,4);meta=json.loads((D/'camera_info.json').read_text());K=np.array(meta['intrinsics']);sc=.5;K[:2]*=sc;K[0,2]+=(sc-1)/2;K[1,2]+=(sc-1)/2
cv2.setNumThreads(3)
def cloud(i,upper=False):
 dep=np.load(D/'depth'/f'{i:06d}.npy');dep=cv2.resize(dep,(640,360),interpolation=cv2.INTER_NEAREST);v,u=np.mgrid[0:360:4,0:640:4];d=dep[::4,::4];edge=cv2.dilate(dep,np.ones((3,3),np.uint8))-cv2.erode(dep,np.ones((3,3),np.uint8));m=(d>.3)&(d<7)&np.isfinite(d)&(edge[::4,::4]<.15)
 if upper:m&=v<360*.60
 z=d[m];return np.column_stack(((u[m]-K[0,2])*z/K[0,0],(v[m]-K[1,2])*z/K[1,1],z))
obs=json.loads((O/'rgbd-ground-v1/floor-observations.json').read_text());ids=[m['frame'] for m in obs if m['holdout'] and m['frame']+5<len(old)];per=[]
for i in ids[::2]:
 j=i+5;P=cloud(i,True);target=cloud(j,True)
 if len(P)<100 or len(target)<100:continue
 tree=cKDTree(target);out={'i':i,'j':j}
 for label,poses in [('before',old),('after',new)]:
  T=np.linalg.inv(poses[j])@poses[i];moved=P@T[:3,:3].T+T[:3,3];ds,_=tree.query(moved,workers=2);out[label+'_median_m']=float(np.median(ds));out[label+'_p90_m']=float(np.percentile(ds,90))
 per.append(out)
temporal={'pairs':len(per),'before_median_nn_m':float(np.median([x['before_median_m'] for x in per])),'after_median_nn_m':float(np.median([x['after_median_m'] for x in per])),'before_p90_nn_m':float(np.median([x['before_p90_m'] for x in per])),'after_p90_nn_m':float(np.median([x['after_p90_m'] for x in per])),'per_pair':per,'scope':'Upper 60% of images, depth edges excluded; held-out floor blocks. NN consistency, not absolute localization accuracy.'};(O/'temporal-consistency.json').write_text(json.dumps(temporal,indent=2));print('Temporal', {k:v for k,v in temporal.items() if k!='per_pair'},flush=True)
reports=[]
for name in [args.prefix+'-before',args.prefix+'-after']:
 work=O/name
 while not (work/'report.json').exists():time.sleep(3)
 r=json.loads((work/'report.json').read_text());V,F=mesh(work/'native/backend/mesh.ply');tri=V[F,:3];tree=cKDTree(tri.mean(1));poses=old if name.endswith('-before') else new;per=[]
 for i in r['heldout_indices']:
  P=cloud(i);W=P@poses[i,:3,:3].T+poses[i,:3,3];ds=distances(W[::3],tri,tree);per.append({'frame':i,'median_m':float(np.median(ds)),'p90_m':float(np.percentile(ds,90)),'within_10cm':float(np.mean(ds<.1))})
 reports.append({'name':name,'train_frames':len(r['train_indices']),'heldout_frames':len(per),'native_integrated_frames':r['native_integrated_frames'],'median_surface_m':float(np.median([x['median_m'] for x in per])),'median_p90_surface_m':float(np.median([x['p90_m'] for x in per])),'fraction_within_10cm':float(np.mean([x['within_10cm'] for x in per])),'vertices':len(V),'faces':len(F),'per_frame':per});print(name,{k:v for k,v in reports[-1].items() if k!='per_frame'},flush=True)
(O/(args.prefix+'-fusion-validation.json')).write_text(json.dumps({'variants':reports,'method':'Native same 8cm/24cm TSDF; same 180 training frames,60 held-out frames in whole two-second blocks; point-triangle distances','not_surveyed_accuracy':True},indent=2))
