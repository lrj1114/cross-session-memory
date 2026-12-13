"""Held-out RGB-D to actual mesh distance; CPU preview of native local meshes."""
import json,sys
from pathlib import Path
import numpy as np,cv2
from scipy.spatial import cKDTree
from audit_private_geometry_inputs import ROOT,OUT,load,image,proj_stats

def mesh(path):
 with path.open() as f:
  for l in f:
   if l.startswith('element vertex '):nv=int(l.split()[-1])
   if l.startswith('element face '):nf=int(l.split()[-1])
   if l.strip()=='end_header':break
  V=np.loadtxt(f,max_rows=nv,usecols=range(6));F=np.loadtxt(f,max_rows=nf,usecols=(1,2,3),dtype=int)
 return V,F

def distances(points,tri,tree):
 _,ix=tree.query(points,k=min(16,len(tri)),workers=4);T=tri[ix];P=points[:,None,:];a,b,c=T[:,:,0],T[:,:,1],T[:,:,2];ab=b-a;ac=c-a;n=np.cross(ab,ac);nn=np.maximum(np.sum(n*n,axis=-1),1e-16);proj=P-n*(np.sum((P-a)*n,axis=-1)/nn)[...,None];ap=proj-a;d00=np.sum(ab*ab,-1);d01=np.sum(ab*ac,-1);d11=np.sum(ac*ac,-1);d20=np.sum(ap*ab,-1);d21=np.sum(ap*ac,-1);den=np.maximum(d00*d11-d01*d01,1e-16);u=(d11*d20-d01*d21)/den;v=(d00*d21-d01*d20)/den;inside=(u>=0)&(v>=0)&(u+v<=1);best=np.where(inside,np.sum((P-proj)**2,-1),np.inf)
 for x,y in [(a,b),(b,c),(c,a)]:
  edge=y-x;t=np.clip(np.sum((P-x)*edge,-1)/np.maximum(np.sum(edge*edge,-1),1e-16),0,1);q=x+t[...,None]*edge;best=np.minimum(best,np.sum((P-q)**2,-1))
 return np.sqrt(np.min(best,axis=1))

def run(names,tag='latest'):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.font_manager import FontProperties
 from mpl_toolkits.mplot3d.art3d import Poly3DCollection
 font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');reports=[];meshes=[]
 for name in names:
  work=OUT/name;r=json.loads((work/'report.json').read_text());d,K,_,ts,oldposes=load(r['session']);poses=np.loadtxt(r['pose_path']).reshape(-1,4,4);p=work/'native/backend/mesh.ply';V,F=mesh(p);tri=V[F,:3];tree=cKDTree(tri.mean(1));per=[]
  for i in r['heldout_indices']:
   rgb,dep=image(d,i);# Reject depth discontinuities for residual, report raw coverage separately.
   valid=(dep>.3)&(dep<7);mx=cv2.dilate(dep,np.ones((3,3),np.uint8));mn=cv2.erode(dep,np.ones((3,3),np.uint8));dep=np.where(valid&((mx-mn)<.15),dep,0);points=proj_stats(dep,K,poses[i]);points=points[::3];ds=distances(points,tri,tree);per.append(dict(frame=i,n=len(ds),median_surface_m=float(np.median(ds)),p90_surface_m=float(np.percentile(ds,90)),within_5cm=float(np.mean(ds<.05)),within_10cm=float(np.mean(ds<.1))))
  rep=dict(name=name,vertices=len(V),faces=len(F),voxel_m=r['voxel_m'],truncation_m=r['truncation_m'],input_steps=r['successful_steps'],expected_steps=r['expected_steps'],heldout_frames=len(per),median_frame_surface_m=float(np.median([x['median_surface_m'] for x in per])),median_frame_p90_m=float(np.median([x['p90_surface_m'] for x in per])),mean_fraction_within_5cm=float(np.mean([x['within_5cm'] for x in per])),mean_fraction_within_10cm=float(np.mean([x['within_10cm'] for x in per])),elapsed_s=r['elapsed_s'],per_frame=per);reports.append(rep);meshes.append((name,V,F));print(name,{k:v for k,v in rep.items() if k!='per_frame'},flush=True)
 (OUT/('fusion-ablation-'+tag+'.json')).write_text(json.dumps(dict(variants=reports,metric='Nearest triangle approximation: exact point-triangle distance over 16 nearest centroids; holdout 2-second blocks, depth edges excluded',limits=['Sensor consistency, not external map ground truth','Same trajectory may share systematic errors','Geometry-only native backend; no semantic models in this ablation']),indent=2))
 fig=plt.figure(figsize=(7*len(meshes),7),dpi=150)
 allv=np.concatenate([v[:,:3] for _,v,_ in meshes]);low=np.percentile(allv,1,axis=0);high=np.percentile(allv,99,axis=0)
 for i,(name,V,F) in enumerate(meshes):
  ax=fig.add_subplot(1,len(meshes),i+1,projection='3d');poly=Poly3DCollection(V[F,:3],facecolors=np.clip(V[F,3:6].mean(1)/255,0,1),edgecolors='none',linewidths=0);ax.add_collection3d(poly);ax.set_xlim(low[0],high[0]);ax.set_ylim(low[1],high[1]);ax.set_zlim(low[2],high[2]);ax.set_box_aspect(np.maximum(high-low,.1));ax.view_init(25,60);ax.set_axis_off();ax.set_title(name+'：实际原始网格',fontproperties=font)
 fig.suptitle('入口短段重建对照：相同范围及视角，无网页简化／无生成补全',fontproperties=font);fig.tight_layout();fig.savefig(OUT/('入口短段融合对照-'+tag+'.png'));plt.close(fig)
 # Original source image + measured depth + raw validity at fixed same frame.
 fig,axs=plt.subplots(1,3,figsize=(15,4),dpi=140);rgb,dep=image(d,100);axs[0].imshow(cv2.cvtColor(rgb,cv2.COLOR_BGR2RGB));axs[0].set_title('原始RGB（第100帧）',fontproperties=font);axs[1].imshow(np.where((dep>.25)&(dep<8),dep,np.nan),vmin=.25,vmax=8,cmap='turbo');axs[1].set_title('测量深度：0.25～8米',fontproperties=font);axs[2].imshow((dep>=.25)&(dep<=8),cmap='gray');axs[2].set_title('白色：当前范围内有效深度',fontproperties=font)
 for ax in axs:ax.axis('off')
 fig.tight_layout();fig.savefig(OUT/'入口原始RGB与深度.png');plt.close(fig)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('names',nargs='*');p.add_argument('--tag',default='latest');a=p.parse_args();run(a.names or ['verified-v020','verified-v008','verified-v008-calibrated'],a.tag)
