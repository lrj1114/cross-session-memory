"""Render actual native geometry; no old semantic coordinates are transplanted."""
import argparse,json,html
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
p=argparse.ArgumentParser();p.add_argument('--geometry',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--title',default='8月31日回环修正后的实际几何');p.add_argument('--method',default='RGB-D回环修正');a=p.parse_args()
r=json.loads((a.geometry/'report.json').read_text());assert r['native_integrated_frames']==r['expected_steps']
path=a.geometry/'native/backend/mesh.ply'
with path.open() as f:
 for line in f:
  if line.startswith('element vertex '):nv=int(line.split()[-1])
  if line.startswith('element face '):nf=int(line.split()[-1])
  if line.strip()=='end_header':break
 V=np.loadtxt(f,max_rows=nv,usecols=range(6));F=np.loadtxt(f,max_rows=nf,usecols=(1,2,3),dtype=int)
_,inv=np.unique(np.floor(V[:,:3]/.18).astype(int),axis=0,return_inverse=True);cnt=np.bincount(inv);W=np.column_stack([np.bincount(inv,weights=V[:,i])/cnt for i in range(6)]);G=inv[F];G=G[(G[:,0]!=G[:,1])&(G[:,0]!=G[:,2])&(G[:,1]!=G[:,2])];_,ix=np.unique(np.sort(G,axis=1),axis=0,return_index=True);G=G[np.sort(ix)];used,idx=np.unique(G,return_inverse=True);W=W[used];G=idx.reshape(-1,3)
P=np.loadtxt(r['pose_path']).reshape(-1,4,4)[:,:3,3];P=P[np.unique(np.r_[np.arange(0,len(P),10),len(P)-1])]
fig=go.Figure(go.Mesh3d(x=W[:,0],y=W[:,1],z=W[:,2],i=G[:,0],j=G[:,1],k=G[:,2],vertexcolor=W[:,3:6].astype('uint8'),lighting=dict(ambient=.85,diffuse=.4,specular=0),name='实际RGB-D表面',hoverinfo='skip'))
fig.add_trace(go.Scatter3d(x=P[:,0],y=P[:,1],z=P[:,2],mode='lines',line=dict(color='#2459ce',width=4),name='候选相机轨迹'))
for pt,name,color in [(P[0],'起点','#159447'),(P[-1],'终点','#2459ce')]:fig.add_trace(go.Scatter3d(x=[pt[0]],y=[pt[1]],z=[pt[2]],mode='markers+text',marker=dict(size=6,color=color),text=[name],name=name))
fig.update_layout(height=750,margin=dict(l=0,r=0,t=30,b=0),scene=dict(aspectmode='data',xaxis_title='X / m',yaxis_title='Y / m',zaxis_title='Z / m',camera=dict(eye=dict(x=0,y=-.5,z=2.2))),updatemenus=[dict(type='buttons',buttons=[dict(label='俯视',method='relayout',args=[{'scene.camera':dict(eye=dict(x=0,y=0,z=2.2),up=dict(x=0,y=1,z=0))}]),dict(label='三维',method='relayout',args=[{'scene.camera':dict(eye=dict(x=1.3,y=-1.3,z=1.1),up=dict(x=0,y=0,z=1))}])])])
page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'+html.escape(a.title)+'</title><style>body{font:16px/1.6 system-ui;color:#203c46;margin:24px}a{color:#087e82}.note{background:#fff1d8;padding:15px}</style><h1>'+html.escape(a.title)+'</h1><p><a href="当前效果与轨迹修复.html">返回修复对比与验证</a></p><p>原生Khronos/Hydra融合 '+str(r['native_integrated_frames'])+' 帧RGB-D。方法：'+html.escape(a.method)+'；几何体素'+str(r['voxel_m'])+'米。未强制平地，未强制端点重合。</p><p class="note">这是几何重建候选；未重新计算语义对象与区域，不能把旧实体位置叠上来。闭环改善不代表全程定位或建筑细节已通过验收。</p>'+fig.to_html(full_html=False,include_plotlyjs=True)+'<p>原网格 '+str(nv)+' 顶点 / '+str(nf)+' 面；网页显示 '+str(len(W))+' 顶点 / '+str(len(G))+' 面。显示做顶点聚合简化，原网格保留。</p></html>'
a.output.write_text(page);(a.geometry/'display.json').write_text(json.dumps({'source_mesh':str(path),'source_vertices':nv,'source_faces':nf,'display_vertices':len(W),'display_faces':len(G),'simplification_m':.18,'geometry_only':True},indent=2));print(a.output)
