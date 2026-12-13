"""Export an offline Plotly map viewer with caption hover text."""
import argparse
import json
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
import spark_dsg
import html
import textwrap

parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
parser.add_argument('--poses',type=Path,default=Path('/home/jialianzheng/daaam-runtime/data/realsense-60s/pose/poses.txt'))
parser.add_argument('--title',default='DAAAM — first 60 seconds, camera-only VO')
parser.add_argument('--dsg',type=Path)
parser.add_argument('--html-name',default='map-viewer.html')
parser.add_argument('--descriptions',type=Path,help='Authoritative semantic-ID to description JSON')
args=parser.parse_args()
descriptions=json.loads(args.descriptions.read_text()) if args.descriptions else {}
mesh=args.output/'hydra_output/backend/mesh.ply'
with mesh.open() as f:
    count=0
    for line in f:
        if line.startswith('format '):assert 'ascii' in line
        if line.startswith('element vertex '):count=int(line.split()[-1])
        if line.strip()=='end_header':break
    vertices=np.loadtxt(f,max_rows=count)
if len(vertices)>60000:vertices=vertices[np.linspace(0,len(vertices)-1,60000,dtype=int)]
colors=[f'rgb({int(r)},{int(g)},{int(b)})' for r,g,b in vertices[:,3:6]]
figure=go.Figure(go.Scatter3d(x=vertices[:,0],y=vertices[:,1],z=vertices[:,2],mode='markers',
    name='RGB mesh vertices',marker=dict(size=1.5,color=colors,opacity=0.85),hoverinfo='skip'))
poses=np.loadtxt(args.poses).reshape(-1,4,4)
figure.add_trace(go.Scatter3d(x=poses[:,0,3],y=poses[:,1,3],z=poses[:,2,3],mode='lines',
    name='Camera VO',line=dict(color='red',width=4)))
graph=spark_dsg.DynamicSceneGraph.load(str(args.dsg or args.output/'dsg.json'))
positions=[];texts=[]
for layer in graph.layers:
    for node in layer.nodes:
        attrs=node.attributes
        if not isinstance(attrs,spark_dsg.KhronosObjectAttributes):continue
        caption=descriptions.get(str(attrs.semantic_label)) or attrs.metadata.get().get('description') or getattr(attrs,'name','')
        positions.append(np.asarray(attrs.position).reshape(3))
        wrapped='<br>'.join(html.escape(x) for x in textwrap.wrap(caption or 'Unannotated',width=75))
        texts.append(f'Object {node.id.value}<br>{wrapped}')
if positions:
    xyz=np.array(positions)
    figure.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='markers',
        name='Objects: hover for descriptions',text=texts,hoverinfo='text',
        marker=dict(color='orange',size=5,line=dict(color='black',width=1))))
for layer_name,color,size in [('TRAVERSABILITY','cyan',3),('ROOMS','magenta',9),('BUILDINGS','purple',12)]:
    if not graph.has_layer(layer_name):continue
    layer=graph.get_layer(layer_name)
    items=list(layer.nodes)
    if not items:continue
    xyz=np.asarray([n.attributes.position for n in items])
    texts=[]
    for n in items:
        meta=n.attributes.metadata.get()
        caption=meta.get('llm_overview_zh') or meta.get('region_description') or meta.get('description') or ''
        texts.append(html.escape(f'{layer_name} {n.id.value}: {caption}'))
    figure.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='markers',
        name=f'{layer_name}: {len(items)}',text=texts,hoverinfo='text',marker=dict(color=color,size=size)))
figure.update_layout(title=args.title,
    scene=dict(aspectmode='data',xaxis_title='x (m)',yaxis_title='y (m)',zaxis_title='z (m)'),
    margin=dict(l=0,r=0,b=0,t=50),legend=dict(x=0,y=1))
path=args.output/args.html_name
figure.write_html(str(path),include_plotlyjs=True,full_html=True)
print(json.dumps(dict(viewer=str(path),mesh_vertices=count,object_markers=len(positions))))
