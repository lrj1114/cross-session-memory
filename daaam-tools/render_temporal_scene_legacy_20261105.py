"""Render aligned DAAAM submaps with date filtering and referenced object highlights."""
import json,html,textwrap
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
import spark_dsg as sd
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');sessions=json.loads((R/'temporal-index/sessions.json').read_text());rows=json.loads((R/'temporal-index/records.json').read_text());fig=go.Figure();colors=['#0072B2','#E69F00','#009E73'];trace_sessions=[];trace_defaults=[]
for i,s in enumerate(sessions):
 name=s['session_id'];label=s['capture_date']+(' 最新录制' if s['is_latest_recording'] else ' 历史');mesh=R/'maps'/name/'hydra_output/backend/mesh.ply'
 with mesh.open() as f:
  for line in f:
   if line.startswith('element vertex '):n=int(line.split()[-1])
   if line.strip()=='end_header':break
  P=np.loadtxt(f,max_rows=n)
 P=P[np.linspace(0,len(P)-1,min(60000,len(P)),dtype=int)]
 fig.add_trace(go.Scatter3d(x=P[:,0],y=P[:,1],z=P[:,2],mode='markers',name=label+' 网格采样',marker=dict(size=1.25,color=colors[i],opacity=.65),hoverinfo='skip'));trace_sessions.append(name);trace_defaults.append(True)
 C=np.loadtxt(R/'datasets'/name/'pose/poses.txt').reshape(-1,4,4)[:,:3,3];fig.add_trace(go.Scatter3d(x=C[:,0],y=C[:,1],z=C[:,2],mode='lines',name=label+' 相机轨迹',line=dict(color=colors[i],width=5)));trace_sessions.append(name);trace_defaults.append(True)
 objects=[r for r in rows if r['session_id']==name and r.get('position_supported',False)];P=np.array([r['position_m'] for r in objects]);texts=[html.escape(r['id'])+'<br>'+html.escape(label)+'<br>'+'<br>'.join(html.escape(x) for x in textwrap.wrap(r['description'],70)) for r in objects]
 fig.add_trace(go.Scatter3d(x=P[:,0],y=P[:,1],z=P[:,2],mode='markers',name=label+' 描述对象',marker=dict(size=4,color=colors[i],line=dict(color='black',width=.6)),text=texts,hoverinfo='text'));trace_sessions.append(name);trace_defaults.append(True)
 graph=sd.DynamicSceneGraph.load(str(R/'semantics'/name/'clustered_dsg_with_summaries.json'))
 for layer,color,size in [('TRAVERSABILITY','cyan',2),('ROOMS','magenta',8)]:
  nodes=list(graph.get_layer(layer).nodes)
  if not nodes:continue
  P=np.array([n.attributes.position for n in nodes]);texts=[html.escape(label+' '+str(n.id)+': '+(n.attributes.metadata.get().get('llm_overview_zh') or n.attributes.metadata.get().get('description',''))) for n in nodes];fig.add_trace(go.Scatter3d(x=P[:,0],y=P[:,1],z=P[:,2],mode='markers',name=label+(' 地点' if layer=='TRAVERSABILITY' else ' 自动语义区域'),marker=dict(size=size,color=color),text=texts,hoverinfo='text'));trace_sessions.append(name);trace_defaults.append('legendonly' if layer=='TRAVERSABILITY' else True)
fig.add_trace(go.Scatter3d(x=[],y=[],z=[],mode='markers+text',name='查询选中对象',marker=dict(color='red',size=12,symbol='diamond'),textposition='top center'));trace_sessions.append('highlight');trace_defaults.append(True)
buttons=[]
for scope,label in [('all','全部时期叠加'),*[(s['session_id'],s['capture_date']+('（最新录制）' if s['is_latest_recording'] else '（历史）')) for s in sessions]]:
 visible=[False if session=='highlight' else default if scope=='all' or session in [scope,'highlight'] else False for session,default in zip(trace_sessions,trace_defaults)];buttons.append(dict(label=label,method='update',args=[{'visible':visible}]))
fig.update_layout(title='同一地点的历史与最新录制：高度漂移修正后的 DAAAM 地图',scene=dict(aspectmode='data',xaxis_title='x / m',yaxis_title='y / m',zaxis_title='相对地面高度 / m'),updatemenus=[dict(buttons=buttons,x=.01,y=1.09)],margin=dict(l=0,r=0,b=0,t=95),legend=dict(x=0,y=1))
script="""const sessions=SESSION_DATA, defaults=DEFAULT_DATA; window.addEventListener('message',e=>{if(e.origin!==location.origin)return;const d=e.data||{},g=document.getElementById('temporal-map');if(d.type==='highlight'&&Array.isArray(d.position)&&d.position.length===3&&d.position.every(Number.isFinite)){Plotly.restyle(g,{x:[[d.position[0]]],y:[[d.position[1]]],z:[[d.position[2]]],text:[[String(d.id||'选中对象')]],visible:true},[sessions.length-1]);}if(d.type==='select_sessions'&&Array.isArray(d.sessions)){Plotly.restyle(g,{x:[[]],y:[[]],z:[[]],text:[[]]},[sessions.length-1]);Plotly.restyle(g,{visible:sessions.map((s,i)=>s==='highlight'||d.sessions.includes(s)?defaults[i]:false)});}});""".replace('SESSION_DATA',json.dumps(trace_sessions)).replace('DEFAULT_DATA',json.dumps(trace_defaults))
fig.write_html(str(R/'temporal-map.html'),include_plotlyjs=True,div_id='temporal-map',post_script=script)
print(json.dumps(dict(path=str(R/'temporal-map.html'),sessions=len(sessions),traces=len(fig.data))))
