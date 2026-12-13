"""Scientific data thumbnails for the architecture figure; no synthetic model outputs."""
from pathlib import Path
import json,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');A=R/'technical-guide/diagram-assets';A.mkdir(exist_ok=True);n='20260914_111154';i=5324;D=R/'datasets'/n
rgb=plt.imread(D/'rgb'/f'{i:06d}.png');depth=np.load(D/'depth'/f'{i:06d}.npy')
for name,data,kw in [('rgb',rgb,{}),('depth',np.ma.masked_where(depth<=0,depth),dict(cmap='turbo',vmin=.25,vmax=8))]:
 fig=plt.figure(figsize=(4.8,2.7),dpi=110);ax=fig.add_axes([0,0,1,1]);ax.imshow(data,**kw);ax.axis('off');fig.savefig(A/(name+'.png'),dpi=110);plt.close(fig)
mesh=R/'maps'/n/'hydra_output/backend/mesh.ply'
with mesh.open() as f:
 for line in f:
  if line.startswith('element vertex '):count=int(line.split()[-1])
  if line.strip()=='end_header':break
 P=np.loadtxt(f,max_rows=count)
P=P[np.linspace(0,len(P)-1,22000,dtype=int)];Q=P[:,:3];C=np.clip(P[:,3:6]/255,0,1);poses=np.loadtxt(D/'pose/poses.txt').reshape(-1,4,4)[:,:3,3]
fig=plt.figure(figsize=(5.2,3.2),dpi=120);ax=fig.add_axes([0,0,1,1],projection='3d');ax.scatter(Q[:,0],Q[:,1],Q[:,2],c=C,s=.6,alpha=.8,depthshade=False);ax.plot(poses[:,0],poses[:,1],poses[:,2],color='#db6651',lw=.7);ax.view_init(elev=65,azim=-75);extent=np.ptp(Q,axis=0);ax.set_box_aspect(np.maximum(extent,[1,1,2]));ax.set_axis_off();fig.savefig(A/'map.png',dpi=120,facecolor='white');plt.close(fig)
fig=plt.figure(figsize=(5.2,3.0),dpi=120);ax=fig.add_axes([.01,.01,.98,.98]);ax.scatter(Q[:,0],Q[:,1],c=C,s=.35);ax.plot(poses[:,0],poses[:,1],color='#c34b53',lw=.7);ax.set_aspect('equal');ax.axis('off');fig.savefig(A/'map-top.png',dpi=120);plt.close(fig)
(A/'provenance.json').write_text(json.dumps(dict(session=n,frame_index=i,rgb=str(D/'rgb'/f'{i:06d}.png'),depth=str(D/'depth'/f'{i:06d}.npy'),depth_display_range_m=[.25,8],mesh=str(mesh),sampled_vertices=len(P),map_note='Actual cumulative full-session mesh, not time-resolved geometry',mask_note='No actual segmentation image available; any mask artwork is explicitly a conceptual vector illustration'),ensure_ascii=False,indent=2));print('Actual RGB, depth and mesh thumbnails exported')
