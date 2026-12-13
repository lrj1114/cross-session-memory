"""Three-date hierarchy presentation from saved graphs; no reclustering or identity update."""
from pathlib import Path
import json,itertools,hashlib,shutil
import numpy as np
import spark_dsg as sd
from scipy.spatial import cKDTree
from plotly.offline import get_plotlyjs
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
B=Path('/home/jialianzheng');R=B/'daaam-runtime/multi-session-20261031';G=R/'technical-guide';O=B/'daaam-runtime/group-meeting-20261106/assets';O.mkdir(exist_ok=True)
rows=json.loads((B/'daaam-runtime/improvements-20261102/multimodal-index/records.json').read_text());record_map={(r['session_id'],r['source_node_id']):r for r in rows};names=json.loads((B/'daaam-runtime/improvements-20261102/region-naming/region-names.json').read_text())['regions'];names={(n['session_id'],n['region_id']):n['candidate_name'] for n in names};sessions=[];source=[]
bits=np.array(list(itertools.product([-1,1],repeat=3)));box_pairs=[(i,j) for i in range(8) for j in range(i+1,8) if np.sum(bits[i]!=bits[j])==1];palette=['#227ca5','#e39b32','#56a28c','#9b6bb0','#df7880','#7196bf','#b2a051','#6b8d75','#c87b52']
for sid,date in [('20260827_151638','2026-08-27'),('20260911_151539','2026-09-11'),('20260914_111154','2026-09-14')]:
 graph_path=R/'semantics'/sid/'clustered_dsg_with_summaries.json';g=sd.DynamicSceneGraph.load(str(graph_path));report=json.loads((graph_path.parent/'hierarchy-report.json').read_text());mesh=R/'maps'/sid/'hydra_output/backend/mesh.ply'
 with mesh.open() as f:
  for line in f:
   if line.startswith('element vertex '):n=int(line.split()[-1])
   if line.strip()=='end_header':break
  P=np.loadtxt(f,max_rows=n)
 P=P[np.linspace(0,len(P)-1,min(35000,len(P)),dtype=int)];places={p.id.value:p for p in g.get_layer('TRAVERSABILITY').nodes};rooms=list(g.get_layer('ROOMS').nodes);buildings=list(g.get_layer('BUILDINGS').nodes);objects=list(g.get_layer('OBJECTS').nodes);assert len(rooms)==report['regions'] and len(places)==report['places'] and len(buildings)==report['buildings']
 parent={int(c):str(room.id) for room in rooms for c in room.children() if int(c) in places};place_list=list(places.values());camera=np.loadtxt(R/'datasets'/sid/'pose/poses.txt').reshape(-1,4,4);distance,index=cKDTree([p.attributes.position[:2] for p in place_list]).query(camera[:,:2,3]);assignment=[parent.get(place_list[i].id.value) if distance[j]<=3 else None for j,i in enumerate(index)]
 regions=[]
 for i,room in enumerate(rooms):
  rid=str(room.id);children=[places[int(c)] for c in room.children() if int(c) in places];chosen=[children[k] for k in np.linspace(0,len(children)-1,min(12,len(children)),dtype=int)] if children else [];point=(np.asarray(room.attributes.position)+[0,0,24]).tolist();meta=room.attributes.metadata.get();frames=np.flatnonzero(np.array(assignment,dtype=object)==rid);sample=[int(frames[k]) for k in np.linspace(0,len(frames)-1,min(3,len(frames)),dtype=int)] if len(frames) else []
  regions.append({'id':rid,'numeric_id':room.id.value,'name':names.get((sid,rid),'未命名自动区域'),'color':palette[i%len(palette)],'position':point,'saved_child_places':len(children),'display_places':[{'id':str(p.id),'p':(np.asarray(p.attributes.position)+[0,0,4]).tolist()} for p in chosen],'representative_frames':sample,'frame_selection_note':'相机轨迹在3米XY内靠近该区域地点的均匀时间样本，不是人工确认区域边界','summary_zh':meta.get('llm_overview_zh') or meta.get('region_description') or ''})
 building_points=[]
 for building in buildings:
  child_ids={int(c) for c in building.children()};building_points.append({'id':str(building.id),'p':(np.asarray(building.attributes.position)+[0,0,48]).tolist(),'region_ids':[r['id'] for r in regions if r['numeric_id'] in child_ids]})
 candidates=[]
 for node in objects:
  r=record_map.get((sid,str(node.id)));bb=node.attributes.bounding_box
  if not r or not r.get('position_supported') or not bb.is_valid():continue
  dims=np.asarray(bb.dimensions);center=np.asarray(bb.world_P_center);rotation=np.asarray(bb.world_R_center)
  if not np.isfinite(dims).all() or not np.isfinite(center).all() or np.any(dims<=0) or max(dims)>8:continue
  corners=(bits*dims/2)@rotation.T+center;segments=[[corners[i].tolist(),corners[j].tolist()] for i,j in box_pairs];region=(r.get('nearest_semantic_region') or '').split(':')[-1]
  candidates.append({'id':str(node.id),'region':region if region in {r['id'] for r in regions} else None,'p':center.tolist(),'description':r['description'],'segments':segments})
 chosen=[candidates[i] for i in np.linspace(0,len(candidates)-1,min(48,len(candidates)),dtype=int)] if candidates else []
 camera_small=camera[np.linspace(0,len(camera)-1,min(700,len(camera)),dtype=int),:3,3].tolist();sessions.append({'id':sid,'date':date,'version':'三期基线层次结果；不是9月11日新重跑的后处理图','mesh':np.round(P[:,:3],3).tolist(),'colors':['rgb('+','.join(str(int(c)) for c in rgb)+')' for rgb in P[:,3:6]],'camera':camera_small,'regions':regions,'buildings':building_points,'boxes':chosen,'counts':{'places':len(places),'regions':len(rooms),'buildings':len(buildings),'objects':len(objects),'display_boxes':len(chosen),'display_places':sum(len(r['display_places']) for r in regions)}})
 source.append({'session_id':sid,'graph_path':str(graph_path),'graph_sha256':hashlib.sha256(graph_path.read_bytes()).hexdigest(),'mesh_path':str(mesh),'counts':sessions[-1]['counts'],'saved_region_child_edges':sum(len(r.children()) for r in rooms),'actual_building_region_edges':sum(len(b['region_ids']) for b in building_points),'frame_evidence_total':sum(len(r['representative_frames']) for r in regions)})
# Scientific CPU overview using exactly the same saved geometry and relation coordinates.
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc');plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False});fig=plt.figure(figsize=(15,5),dpi=150)
for i,s in enumerate(sessions):
 ax=fig.add_subplot(1,3,i+1,projection='3d');xyz=np.asarray(s['mesh']);colors=np.array([[int(x) for x in c[4:-1].split(',')] for c in s['colors']])/255;ax.scatter(*xyz.T,c=colors,s=.3,alpha=.65,depthshade=False,rasterized=True)
 for region in s['regions']:
  rp=np.asarray(region['position']);ax.scatter(*rp,c=region['color'],s=22)
  for p in region['display_places']:ax.plot(*np.array([p['p'],rp]).T,c=region['color'],lw=.35,alpha=.7)
 for b in s['buildings']:
  ax.scatter(*b['p'],c='#4d5061',s=45)
  for rid in b['region_ids']:rp=next(r['position'] for r in s['regions'] if r['id']==rid);ax.plot(*np.array([rp,b['p']]).T,c='#6c6596',lw=.7)
 ax.set_title(s['date']+'｜'+str(s['counts']['regions'])+'个自动区域',fontsize=14);ax.view_init(elev=24,azim=-62);ax.set_box_aspect(np.maximum(np.ptp(xyz,axis=0),[1,1,55]));ax.set_axis_off()
fig.text(.5,.03,'三期保存几何与真实层次关系｜节点抬高仅为分层展示，不是实际建筑高度',ha='center',fontsize=12,color='#526779');fig.subplots_adjust(left=0,right=1,top=.92,bottom=.08,wspace=0);fig.savefig(O/'三期实际层次图概览.png',facecolor='white');plt.close(fig)
js=r'''
const data=DATA,$=id=>document.getElementById(id);let selected=2;
function xyz(p){return {x:p.map(p=>p[0]),y:p.map(p=>p[1]),z:p.map(p=>p[2])}}function line(es,name,color,width,visible){const p=[];es.forEach(e=>{p.push(e[0],e[1],[null,null,null])});return {type:'scatter3d',mode:'lines',...xyz(p),name,line:{color,width},hoverinfo:'skip',visible}}
function fill(){const s=data[selected];$('region').replaceChildren();const all=document.createElement('option');all.value='';all.textContent='全部自动区域';$('region').appendChild(all);s.regions.forEach(r=>{const o=document.createElement('option');o.value=r.id;o.textContent=r.id+' · '+r.name;$('region').appendChild(o)});draw()}
async function draw(){const s=data[selected],filter=$('region').value;const regions=s.regions.filter(r=>!filter||r.id===filter),boxes=s.boxes.filter(b=>!filter||b.region===filter),traces=[{type:'scatter3d',mode:'markers',...xyz(s.mesh),name:'实际RGB几何采样',marker:{size:1.2,color:s.colors,opacity:.8},hoverinfo:'skip'}];
traces.push(line(boxes.reduce((all,b)=>all.concat(b.segments),[]),'对象包围框（展示抽样）','#3e829c',2,true));
regions.forEach(r=>{traces.push(line(r.display_places.map(p=>[p.p,r.position]),'地点 → '+r.id,r.color,2,true));traces.push({type:'scatter3d',mode:'markers',...xyz(r.display_places.map(p=>p.p)),name:r.id+'的地点（抽样）',marker:{size:3,color:r.color},hoverinfo:'skip',showlegend:false})});
const bEdges=[];s.buildings.forEach(b=>b.region_ids.forEach(id=>{const r=regions.find(r=>r.id===id);if(r)bEdges.push([r.position,b.p])}));traces.push(line(bEdges,'区域 → 建筑容器','#74639b',3,true));traces.push({type:'scatter3d',mode:'markers+text',...xyz(regions.map(r=>r.position)),text:regions.map(r=>r.id),hovertext:regions.map(r=>r.name+'；保存地点数'+r.saved_child_places),hovertemplate:'%{hovertext}<extra></extra>',textposition:'top center',marker:{size:9,color:regions.map(r=>r.color)},name:'自动区域（候选）'});traces.push({type:'scatter3d',mode:'markers',...xyz(s.buildings.map(b=>b.p)),marker:{size:12,color:'#655485',symbol:'diamond'},name:'建筑容器'});traces.push(line(s.camera.slice(1).map((p,i)=>[s.camera[i],p]),'估计相机轨迹','#c16e6e',3,'legendonly'));
await Plotly.react('map',traces,{title:s.date+'｜保存的基线层次图',scene:{aspectmode:'data',xaxis:{title:'X / 米'},yaxis:{title:'Y / 米'},zaxis:{title:'分层显示高度，非实测高度'}},height:700,margin:{l:0,r:0,b:0,t:45},legend:{x:0,y:1,font:{size:11}},uirevision:s.id},{responsive:true});$('counts').textContent='保存对象节点 '+s.counts.objects+'；地点 '+s.counts.places+'；区域 '+s.counts.regions+'；建筑容器 '+s.counts.buildings+'。显示抽样：'+s.counts.display_boxes+'个对象框、最多每区12个地点。节点数不是实物数量。';$('evidence').replaceChildren();for(const r of regions){const card=document.createElement('section'),h=document.createElement('h3');h.textContent=s.date+' · '+r.id+' · '+r.name;card.appendChild(h);const p=document.createElement('p');p.textContent='保存关联地点数 '+r.saved_child_places+'；以下原帧按相机靠近区域地点选取，不证明区域边界已正确。';card.appendChild(p);if(r.summary_zh){const d=document.createElement('details'),sm=document.createElement('summary'),body=document.createElement('p');sm.textContent='查看已有算法区域摘要（未核验）';body.textContent=r.summary_zh;d.appendChild(sm);d.appendChild(body);card.appendChild(d)}const strip=document.createElement('div');strip.className='frames';r.representative_frames.forEach(i=>{const a=document.createElement('a');a.href='/frame?session='+s.id+'&index='+i;a.target='_blank';a.rel='noopener';const img=document.createElement('img');img.src=a.href;img.loading='lazy';img.alt=s.date+' '+r.id+'附近原帧'+i;a.appendChild(img);const caption=document.createElement('span');caption.textContent='第'+i+'帧，点击看完整画面';a.appendChild(caption);strip.appendChild(a)});if(!r.representative_frames.length){const p=document.createElement('p');p.textContent='未选到满足3米邻近条件的代表帧，不补造画面。';strip.appendChild(p)}card.appendChild(strip);$('evidence').appendChild(card)}}
data.forEach((s,i)=>{const o=document.createElement('option');o.value=i;o.textContent=s.date+' · '+s.counts.regions+'个区域';$('date').appendChild(o)});$('date').selectedIndex=selected;$('date').onchange=()=>{selected=Number($('date').value);fill()};$('region').onchange=draw;fill();
'''.replace('DATA',json.dumps(sessions,ensure_ascii=False,separators=(',',':')).replace('</','<'+chr(92)+'/'))
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>三期实际层次图与区域聚合</title><style>body{font:16px/1.7 system-ui;max-width:1450px;margin:24px auto;padding:0 20px;background:#f6f8fb;color:#20354a}h1{font-size:28px}section{background:white;padding:18px;border:1px solid #dce4ed;border-radius:9px;margin:15px 0}.note{background:#fff3de;padding:14px}select{font:inherit;padding:9px;margin:7px}#map{height:700px}.frames{display:flex;gap:14px;flex-wrap:wrap}.frames a{flex:1;min-width:230px;max-width:430px}.frames img{width:100%;height:180px;object-fit:contain;background:#edf1f5}.frames span{display:block;font-size:13px}a{color:#1764ac}</style><h1>三期实际层次图与区域聚合</h1><p><a href="组会功能演示总览.html">返回演示总览</a> · <a href="成果与版本说明.html">三个日期与建图版本说明</a> · <a href="区域命名与画面核对.html">9月14日七区名称核对</a></p><p class="note">三期分别已有8、9、7个区域。旧页面只导出了9月14日的展示，现在可切换三个日期。此页读取各期原有基线层次图；9月11日新重跑尚未重做区域后处理，未替换这里的数据。不同日期的R编号不能直接视为同一区域。地点／区域／建筑节点分别抬高4／24／48米，仅用于分层展示，不是实际建筑高度。</p><section><label>录制日期<select id="date"></select></label><label>区域<select id="region"></select></label><p id="counts"></p><div id="map"></div><p>连线来自保存的地点→区域→建筑关系；对象框是保存几何的抽样。区域名称只在9月14日有画面核对候选，另两期保留“未命名”，不编造地名。区域边界、对象描述和跨期身份仍需验收。</p></section><h2>所选区域的原始画面</h2><div id="evidence"></div>'''
page+='<script>'+get_plotlyjs()+'</script><script>'+js+'</script></html>';target=G/'论文式层次地图.html';backup=G/'backups/论文式层次地图-单期版本.html';backup.parent.mkdir(exist_ok=True)
if not backup.exists():shutil.copy2(target,backup)
target.write_text(page);(G/'multidate-hierarchy-controls.js.txt').write_text(js);(G/'三期层次图来源核对.json').write_text(json.dumps({'sessions':source,'mode':'existing baseline graphs, display only; no reclustering','no_cross_date_identity_inferred':True,'no_source_graph_modified':True},ensure_ascii=False,indent=2));print(json.dumps(source,ensure_ascii=False,indent=2))
