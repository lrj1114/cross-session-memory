"""Render a Hydra ASCII PLY mesh as metric top-down and 3-D previews."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser()
parser.add_argument('mesh',type=Path)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--title',default='Geometry validation: RGB-D + camera VO (no DAAAM semantics yet)')
parser.add_argument('--dsg',type=Path)
parser.add_argument('--poses',type=Path,default=Path('/home/jialianzheng/daaam-runtime/data/realsense-60s/pose/poses.txt'))
args=parser.parse_args()
with args.mesh.open() as f:
    count=faces=0
    for line in f:
        if line.startswith('format '):assert 'ascii' in line
        if line.startswith('element vertex '):count=int(line.split()[-1])
        if line.startswith('element face '):faces=int(line.split()[-1])
        if line.strip()=='end_header':break
    vertices=np.loadtxt(f,max_rows=count)
xyz=vertices[:,:3]
rgb=vertices[:,3:6]/255
if count>60000:
    take=np.linspace(0,count-1,60000,dtype=int);xyz=xyz[take];rgb=rgb[take]
fig=plt.figure(figsize=(14,6))
ax=fig.add_subplot(121)
ax.scatter(xyz[:,0],xyz[:,1],c=rgb,s=0.5,rasterized=True)
poses=np.loadtxt(args.poses).reshape(-1,4,4)
ax.plot(poses[:,0,3],poses[:,1,3],color='red',linewidth=1,label='Camera VO')
ax.set(xlabel='World x (m)',ylabel='World y (m)',title='Top-down RGB mesh vertices')
ax.axis('equal');ax.grid(alpha=0.2);ax.legend()
ax3=fig.add_subplot(122,projection='3d')
ax3.scatter(*xyz.T,c=rgb,s=0.6,rasterized=True)
ax3.plot(*poses[:,:3,3].T,color='red',linewidth=1)
ax3.set(xlabel='World x (m)',ylabel='World y (m)',zlabel='World z (m)',title='3-D view')
ax3.set_box_aspect(np.maximum(np.ptp(xyz,axis=0),0.1))
ax3.view_init(elev=25,azim=-60)
if args.dsg:
    import spark_dsg
    graph=spark_dsg.DynamicSceneGraph.load(str(args.dsg))
    objects=[]
    for layer in graph.layers:
        for node in layer.nodes:
            a=node.attributes
            description=str(a.metadata.get().get('description') or '')
            if (isinstance(a,spark_dsg.KhronosObjectAttributes)
                    and description.strip().lower() not in ('','unknown')
                    and not description.startswith('label_')):
                objects.append(np.asarray(a.position).reshape(3))
    if objects:
        points=np.array(objects)
        ax.scatter(points[:,0],points[:,1],s=18,c='orange',edgecolors='black',linewidths=0.4,label=f'{len(points)} described objects')
        ax3.scatter(*points.T,s=15,c='orange',edgecolors='black',linewidths=0.4)
        ax.legend()
fig.suptitle(args.title)
fig.tight_layout()
fig.savefig(args.output,dpi=180)
print(json.dumps(dict(vertices=count,faces=faces,preview=str(args.output))))
