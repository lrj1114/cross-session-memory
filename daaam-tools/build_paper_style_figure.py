"""Compose a paper-style result figure using actual graph/mesh/observations.
Hierarchical z offsets are display-only; inferred links and absent agent traces are disclosed.
"""
from pathlib import Path
import itertools,json,textwrap,xml.etree.ElementTree as E,base64
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.offsetbox import OffsetImage,AnnotationBbox
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.backends.backend_pdf import PdfPages
import plotly.graph_objects as go
import spark_dsg as sd
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');T=R/'technical-guide';A=T/'paper-figure-assets';A.mkdir(exist_ok=True);session='20260914_111154';D=R/'datasets'/session
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False})
graph_path=R/'semantics'/session/'clustered_dsg_with_summaries.json';g=sd.DynamicSceneGraph.load(str(graph_path));rows=json.loads((R/'temporal-index/records.json').read_text());records={r['source_node_id']:r for r in rows if r['session_id']==session};query=records['O(995)'];ts=np.array(json.loads((D/'timestamps.json').read_text()));camera=np.loadtxt(D/'pose/poses.txt').reshape(-1,4,4)[:,:3,3]
with (R/'maps'/session/'hydra_output/backend/mesh.ply').open() as f:
 for line in f:
  if line.startswith('element vertex '):n=int(line.split()[-1])
  if line.strip()=='end_header':break
 P=np.loadtxt(f,max_rows=n)
P=P[np.linspace(0,len(P)-1,35000,dtype=int)];xyz=P[:,:3];rgb=np.clip(P[:,3:6]/255,0,1)
rooms=list(g.get_layer('ROOMS').nodes);places={n.id.value:n for n in g.get_layer('TRAVERSABILITY').nodes};buildings=list(g.get_layer('BUILDINGS').nodes);colors=plt.get_cmap('tab10');room_index={str(n.id):i for i,n in enumerate(rooms)};place_edges=[];building_edges=[];shown_places=[];room_points=[]
name_source=R.parent/'improvements-20261102/region-naming/region-names.json'
region_names=json.loads(name_source.read_text())['regions'] if name_source.exists() else []
region_names=[r for r in region_names if r['session_id']==session]
names_by_id={r['region_id']:r for r in region_names}
for i,r in enumerate(rooms):
 rp=np.asarray(r.attributes.position).copy();rp[2]+=24;room_points.append(dict(id=str(r.id),p=rp.tolist()))
 children=[places[int(c)] for c in r.children() if int(c) in places];indices=np.linspace(0,len(children)-1,min(12,len(children)),dtype=int)
 for j in indices:
  p=children[j];pp=np.asarray(p.attributes.position).copy();pp[2]+=4;place_edges.append(dict(source=str(p.id),target=str(r.id),a=pp.tolist(),b=rp.tolist(),room=i));shown_places.append(dict(id=str(p.id),p=pp.tolist(),room=i))
for b in buildings:
 bp=np.asarray(b.attributes.position).copy();bp[2]+=48
 for child in b.children():
  match=next((r for r in room_points if int(child)==next(n.id.value for n in rooms if str(n.id)==r['id'])),None)
  if match:building_edges.append(dict(source=str(b.id),target=match['id'],a=bp.tolist(),b=match['p']))
valid=[]
for n in g.get_layer('OBJECTS').nodes:
 rec=records.get(str(n.id));bb=n.attributes.bounding_box
 if not rec or not rec.get('position_supported') or not bb.is_valid():continue
 dims=np.asarray(bb.dimensions);center=np.asarray(bb.world_P_center)
 if not np.isfinite(dims).all() or np.any(dims<=0) or np.max(dims)>8:continue
 region=(rec.get('nearest_semantic_region') or '').split(':')[-1];valid.append((n,rec,room_index.get(region,-1)))
selected=[valid[i] for i in np.linspace(0,len(valid)-1,min(48,len(valid)),dtype=int)]
q=next(v for v in valid if str(v[0].id)=='O(995)')
if all(str(v[0].id)!='O(995)' for v in selected):selected.append(q)
box_edges=[];boxes=[];bits=list(itertools.product([-1,1],repeat=3));pairs=[(i,j) for i in range(8) for j in range(i+1,8) if sum(a!=b for a,b in zip(bits[i],bits[j]))==1]
for node,rec,room in selected:
 bb=node.attributes.bounding_box;C=np.array(bits)*np.asarray(bb.dimensions)/2;C=C@np.asarray(bb.world_R_center).T+np.asarray(bb.world_P_center);segments=[[C[i].tolist(),C[j].tolist()] for i,j in pairs];box_edges.extend(segments);boxes.append(dict(id=str(node.id),corners=C.tolist(),segments=segments,region=room,description=rec['description'],query=str(node.id)=='O(995)'))
fig=plt.figure(figsize=(14.5,8.5),dpi=160);ax=fig.add_axes([0,0,1,1],projection='3d');ax.scatter(xyz[:,0],xyz[:,1],xyz[:,2],c=rgb,s=1.1,depthshade=False,rasterized=True);ax.plot(camera[:,0],camera[:,1],camera[:,2],c='#d16663',lw=.55,alpha=.8)
for b in boxes:
 color='#d62342' if b['query'] else colors(b['region']%10) if b['region']>=0 else '#627c90';ax.add_collection3d(Line3DCollection(b['segments'],colors=[color],linewidths=1.3 if b['query'] else .65,alpha=.95))
for e in place_edges:ax.plot(*np.array([e['a'],e['b']]).T,color=colors(e['room']%10),lw=.65,alpha=.75)
for e in building_edges:ax.plot(*np.array([e['a'],e['b']]).T,color='#7f64a6',lw=1.1,alpha=.8)
if shown_places:
 v=np.array([p['p'] for p in shown_places]);ax.scatter(v[:,0],v[:,1],v[:,2],c=[colors(p['room']%10) for p in shown_places],s=6,depthshade=False)
v=np.array([p['p'] for p in room_points]);ax.scatter(v[:,0],v[:,1],v[:,2],c=[colors(i%10) for i in range(len(v))],s=45,edgecolors='white',depthshade=False)
for p in room_points:ax.text(*p['p'],p['id'],fontsize=7,color='#526a7c')
for b in buildings:
 bp=np.asarray(b.attributes.position)+[0,0,48];ax.scatter(*bp,c='#8566ad',s=85,edgecolors='white',depthshade=False);ax.text(*bp,str(b.id)+' container',fontsize=8)
ax.view_init(elev=23,azim=-62);span=np.maximum(np.ptp(xyz,axis=0),[1,1,50]);ax.set_box_aspect(span);ax.set_axis_off();fig.savefig(A/'hierarchy-scene.png',dpi=180,transparent=True);fig.savefig(A/'hierarchy-scene.svg',transparent=True);plt.close(fig)
# Trim transparent scientific-render margins before composition; keep aspect ratio.
from PIL import Image
im=Image.open(A/'hierarchy-scene.png').convert('RGBA');bounds=im.getchannel('A').getbbox()
if bounds:
 l,t,r,b=bounds;im.crop((max(0,l-20),max(0,t-20),min(im.width,r+20),min(im.height,b+20))).save(A/'hierarchy-scene.png')
# Exact 3D content is also available as an interactive Plotly view, independent of composition.
plot=go.Figure();plot.add_trace(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='markers',marker=dict(size=1.4,color=['rgb('+','.join(map(str,map(int,c)))+')' for c in P[:,3:6]],opacity=.8),name='Actual cumulative mesh (sampled)',hoverinfo='skip'))
for b in boxes:
 xs=[];ys=[];zs=[]
 for a,z in b['segments']:xs.extend([a[0],z[0],None]);ys.extend([a[1],z[1],None]);zs.extend([a[2],z[2],None])
 plot.add_trace(go.Scatter3d(x=xs,y=ys,z=zs,mode='lines',line=dict(color='crimson' if b['query'] else '#518fb3',width=4 if b['query'] else 2),text=b['id']+': '+b['description'],hoverinfo='text',name=b['id'],showlegend=b['query'],legendgroup='object-boxes'))
for key,es,color,label in [('place',place_edges,'#6f94a8','Place → Region (display lifted)'),('building',building_edges,'#8566ad','Region → Building container (display lifted)')]:
 xs=[];ys=[];zs=[]
 for e in es:xs.extend([e['a'][0],e['b'][0],None]);ys.extend([e['a'][1],e['b'][1],None]);zs.extend([e['a'][2],e['b'][2],None])
 plot.add_trace(go.Scatter3d(x=xs,y=ys,z=zs,mode='lines',line=dict(color=color,width=2),name=label))
import html
if region_names:
 v=np.array([p['p'] for p in room_points]);labels=[p['id']+'：'+names_by_id.get(p['id'],{}).get('candidate_name','未命名') for p in room_points]
 plot.add_trace(go.Scatter3d(x=v[:,0],y=v[:,1],z=v[:,2],mode='markers+text',text=[p['id'] for p in room_points],textposition='top center',hovertext=labels,hovertemplate='%{hovertext}<br>候选名称，待核对<extra></extra>',marker=dict(size=9,color=[matplotlib.colors.to_hex(colors(i%10)) for i in range(len(v))]),name='区域候选名称（悬停查看）'))
plot.update_layout(title='2026-09-14: real saved mesh, object boxes and hierarchy',scene=dict(aspectmode='data'),margin=dict(l=0,r=0,t=55,b=0));note='<p style="font:16px system-ui;background:#fff2d5;padding:16px">仅展示9月14日单期实际图：35000网格顶点、保存的对象包围框、实际地点→区域和建筑容器关系。地点/区域/建筑层仅为可视化分别抬高4/24/48米，不是实际建筑高度。对象语义、框位置与区域边界仍未人工精度验收；不表示跨期身份或动态轨迹已实现。</p>'
if region_names:
 note+='<div style="font:16px system-ui;padding:16px"><b>区域候选名称（非正式地名；悬停彩色区域节点可查看）</b><ul>'+''.join('<li>'+html.escape(r['region_id']+'：'+r['candidate_name'])+'</li>' for r in region_names)+'</ul><p>R(0)覆盖室内外，聚类边界仍需修正。<a href="区域命名与画面核对.html">逐区原始画面核对</a> · <a href="七区名称与画面对照.png">直接看静态画面对照图</a></p></div>'
(T/'论文式层次地图-9月14日历史图.html').write_text(plot.to_html(include_plotlyjs=True,full_html=True).replace('<body>','<body>'+note))
# Whole composed figure: actual frames, a central 3D render and editable 2D callouts.
W,H=3000,2500 if region_names else 1720;doc=E.Element('mxfile',host='app.diagrams.net',type='device');d=E.SubElement(doc,'diagram',id='paper-style',name='实际数据论文式展示');m=E.SubElement(d,'mxGraphModel',page='1',pageWidth=str(W),pageHeight=str(H),grid='1',gridSize='10');root=E.SubElement(m,'root');E.SubElement(root,'mxCell',id='0');E.SubElement(root,'mxCell',id='1',parent='0');counter=0
svg=[f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',f'<rect width="{W}" height="{H}" fill="white"/>']
def cell(x,y,w,h,value,style):
 global counter
 counter+=1;c=E.SubElement(root,'mxCell',id=str(counter+1),parent='1',value=value,vertex='1',style=style);E.SubElement(c,'mxGeometry',x=str(x),y=str(y),width=str(w),height=str(h),**{'as':'geometry'})
def label(x,y,s,size=25,bold=False,w=2000):
 cell(x,y,w,size*1.8,s,f'text;html=0;align=left;fontSize={size};fontStyle={1 if bold else 0};fontFamily=Noto Sans CJK SC;strokeColor=none;fillColor=none;');svg.append(f'<text x="{x}" y="{y+size+3}" font-family="Noto Sans CJK SC,sans-serif" font-size="{size}" font-weight="{700 if bold else 400}" fill="#26394b">{html.escape(s)}</text>')
def image(p,x,y,w,h):
 raw=base64.b64encode(p.read_bytes()).decode();cell(x,y,w,h,'',f'shape=image;imageAspect=1;image=data:image/png,{raw};');svg.append(f'<image x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="xMidYMid meet" xlink:href="data:image/png;base64,{raw}"/>')
def box(x,y,w,h,title,lines,fill='#e7effc',size=24):
 cell(x,y,w,h,'',f'rounded=1;arcSize=10;fillColor={fill};strokeColor=none;');svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="22" fill="{fill}"/>');label(x+22,y+15,title,size,True,w-40)
 for i,s in enumerate(lines):label(x+22,y+66+i*34,s,size-2,False,w-40)
import html
label(60,25,'我们的RealSense录制：三维语义场景图与观测时间记忆',43,True,2850);label(60,90,'实际数据展示｜2026-09-14单期｜几何、对象框与层次来自保存结果；查询步骤为固定检索路径',25,w=2850)
indices=[100,1250,2600,4000,5324]
for j,i in enumerate(indices):
 p=D/'rgb'/f'{i:06d}.png';image(p,55,220+j*218,300,169);label(62,392+j*218,'RGB帧 '+str(i),20,w=290)
label(60,1360,'真实输入帧序列',27,True,320)
image(A/'hierarchy-scene.png',365,335,1850,910)
box(525,180,760,120,'候选对象 O(995) 的真实描述节选',['“A tall, rectangular glass door with a metallic frame ...”'],size=24)
box(1420,180,660,120,'层次记忆',['R(0)～R(6) + 建筑容器；层次仅抬高展示'],size=23)
box(2225,210,710,170,'Query｜实际可用问题',['9月14日，什么时候看到玻璃门？','限定日期后，读取匹配描述和观测区间'],fill='#e4f1e2',size=25)
box(2225,445,710,410,'读取步骤（固定管线）',['1. 选择2026-09-14录制','2. 检索glass door候选','3. 证据ID：O(995)','4. 读取已有位置与观察采样区间','5. 对照该期附近RGB帧','这不是论文完整工具调用代理'],size=25)
box(2225,925,710,210,'Answer｜直接读取时间证据',['2026-09-14 11:21:11起','至11:21:21间有多段观测采样','不是从今天倒推“几分钟前”'],fill='#e4f1e2',size=25)
image(D/'rgb'/f'{query["nearby_frame_index"]:06d}.png',510,1295,330,186)
box(870,1290,1250,200,'附近RGB证据＋源记录',['ID: 20260914_111154:O(995)；估计位置 [3.21, -5.30, 2.12] 米','区域R(0)为XY近邻启发式归属，未人工确认真实房间','附近帧不是原始DAM掩码；对象语义与坐标仍需人工精度验收'],size=24)
label(400,1515,'中心：实际累计RGB网格 + 采样对象包围框 + 实际层次关系（显示抬高）',27,True,2450)
label(55,1600,'说明：仅做真实结果可视化，没有补出动态轨迹、跨期物体身份或完整代理推理。图层高度仅为排版，非建筑实际高度。',24,w=2850)
if region_names:
 short=['入口＋林荫道路（混合）','楼旁道路与车辆停放区','低层玻璃门建筑旁开阔路面','楼体与草地间道路（有大巴）','楼旁停车路段与路口','停车场及出入口周边','林荫步行道路与楼旁绿化']
 box(2225,1190,710,430,'七区候选名称（颜色对应中心节点）',[],size=25)
 for i,r in enumerate(region_names):
  color=matplotlib.colors.to_hex(colors(i%10));cell(2250,1270+i*43,17,17,'',f'ellipse;fillColor={color};strokeColor=none;');svg.append(f'<circle cx="2258" cy="{1278+i*43}" r="8" fill="{color}"/>');label(2280,1258+i*43,r['region_id']+' '+short[i],21,w=620)
 label(55,1700,'逐区画面证据｜每区3张真实RGB；候选名称来自画面检查，尚未人工验收；R(0)为室内外混合区域',29,True,2890)
 for i,r in enumerate(region_names):
  x=55+(i%4)*740;y=1780+(i//4)*330;color=matplotlib.colors.to_hex(colors(i%10))
  box(x,y,715,300,r['region_id']+'｜'+short[i],[],fill='#f0f4fa',size=23)
  label(x+22,y+58,'候选名称；'+('混合区域，需复核边界' if i==0 else '区域边界待验收'),19,w=670)
  for j,frame in enumerate(r['frames']):
   image(D/'rgb'/f'{frame:06d}.png',x+20+j*230,y+110,215,121);label(x+20+j*230,y+235,'原始帧 '+str(frame),18,w=215)
 label(55,2450,'证据对应20260914_111154；相机至区域最近地点XY距离≤3米。视野可能跨区；三帧并不代表整个区域。',23,w=2890)
svg.append('</svg>');(T/'论文式展示图.svg').write_text('\n'.join(svg));E.ElementTree(doc).write(T/'论文式展示图.drawio',encoding='utf-8',xml_declaration=True)
report=dict(session=session,source_graph=str(graph_path),source_mesh=str(R/'maps'/session/'hydra_output/backend/mesh.ply'),sampled_vertices=len(P),rendered_object_boxes=len(boxes),regions=len(rooms),sampled_places=len(shown_places),native_place_region_edges=len(place_edges),building_container_edges=len(building_edges),display_only_z_offsets_m=dict(places=4,regions=24,building_container=48),query_record=query,source_frames=indices,agent_reasoning='Fixed implemented retrieval/readout steps; not a fabricated LLM tool trace',limitations=['Single-session static cumulative geometry','Object labels/positions and room assignments are estimates, not human ground truth','No dynamic trajectories or cross-session identity demonstrated','Central 3D render is replaceable image in draw.io; editable 3D contents in separate Plotly HTML'])
(T/'paper-style-provenance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps({k:v for k,v in report.items() if k not in ['query_record','limitations']},ensure_ascii=False,indent=2))
import subprocess
subprocess.run(['/usr/bin/python3',str(Path(__file__).with_name('render_paper_figure.py'))],check=True)
