"""Offline multi-date LiDAR preview with per-session visibility, preserving capture dates."""
from pathlib import Path
import json,numpy as np
import plotly.graph_objects as go
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');reg=json.loads((R/'session-registration.json').read_text());fig=go.Figure();colors=['#0072B2','#E69F00','#009E73'];names=[]
for i,item in enumerate(reg['sessions']):
 name=item['session'];names.append(name);a=np.load(R/'lidar-reference'/name/'ground-reference.npz');T=np.array(item['T_reference_session']);P=a['cloud'];P=P[np.linspace(0,len(P)-1,min(60000,len(P)),dtype=int)];P=P@T[:3,:3].T+T[:3,3];b=a['body_positions'];C=a['ground_corrections'];b=np.einsum('nij,nj->ni',C[:,:3,:3],b)+C[:,:3,3];b=b@T[:3,:3].T+T[:3,3];label=name[:4]+'-'+name[4:6]+'-'+name[6:8]+('（最新录制）' if i==len(reg['sessions'])-1 else '（历史）')
 fig.add_trace(go.Scatter3d(x=P[:,0],y=P[:,1],z=P[:,2],mode='markers',name=label,marker=dict(size=1.1,color=colors[i]),hoverinfo='skip'))
 fig.add_trace(go.Scatter3d(x=b[:,0],y=b[:,1],z=b[:,2],mode='lines',name=label+'轨迹',line=dict(width=4,color=colors[i])))
buttons=[dict(label='全部时期叠加',method='update',args=[{'visible':[True]*len(fig.data)}])]
for i,n in enumerate(names):buttons.append(dict(label=n[:8],method='update',args=[{'visible':[j//2==i for j in range(len(fig.data))]}]))
fig.update_layout(title='同一地点三次录制：雷达对齐预览（DAAAM语义地图另行生成）',scene=dict(aspectmode='data',xaxis_title='x / m',yaxis_title='y / m',zaxis_title='高度 / m'),updatemenus=[dict(buttons=buttons,x=.02,y=1.08)],margin=dict(l=0,r=0,b=0,t=90))
fig.write_html(str(R/'multi-session-lidar-preview.html'),include_plotlyjs=True)
