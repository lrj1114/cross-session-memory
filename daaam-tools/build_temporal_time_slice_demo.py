"""Standalone demonstrator of measured observation times, not dynamic mesh reconstruction."""
import json
from pathlib import Path
import numpy as np
from plotly.offline import get_plotlyjs
R=Path('/home/jialianzheng/daaam-runtime/multi-session-20261031');out=R/'technical-guide';records=json.loads((R.parent/'improvements-20261102/multimodal-index/records.json').read_text());sessions=json.loads((R/'temporal-index/sessions.json').read_text());payload=[]
for s in sessions:
 name=s['session_id'];mesh=R/'maps'/name/'hydra_output/backend/mesh.ply'
 with mesh.open() as f:
  for line in f:
   if line.startswith('element vertex '):n=int(line.split()[-1])
   if line.strip()=='end_header':break
  P=np.loadtxt(f,max_rows=n)[:,:3]
 P=P[np.linspace(0,len(P)-1,min(20000,len(P)),dtype=int)];C=np.loadtxt(R/'datasets'/name/'pose/poses.txt').reshape(-1,4,4)[:,:3,3];ts=np.array(json.loads((R/'datasets'/name/'timestamps.json').read_text()));objects=[]
 for r in records:
  if r['session_id']!=name or not r['position_supported']:continue
  objects.append(dict(id=r['id'],p=r['position_m'],d=r['description'],intervals=[[a['start_unix_s'],a['end_unix_s']] for a in r['observation_intervals']],source=r['observation_source']))
 payload.append(dict(id=name,date=s['capture_date'],mesh=np.round(P,3).tolist(),camera=np.round(C,4).tolist(),timestamps=ts.tolist(),objects=objects))
js=r'''
const data=DATA, $=id=>document.getElementById(id), colors=['#1377b4','#e69520','#159870'];let session=0,ready=false,playing=false,last=0;
function stamp(t){return new Date((t+8*3600)*1000).toISOString().replace('T',' ').replace('Z',' UTC+08:00')}
function xyz(points){return {x:points.map(p=>p[0]),y:points.map(p=>p[1]),z:points.map(p=>p[2])}}
function esc(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')}
async function change(){playing=false;$('play').textContent='播放观测时间';ready=false;const s=data[session];$('time').max=s.timestamps.length-1;$('time').value=Math.floor(s.timestamps.length/2);const c=colors[session];
await Plotly.newPlot('map',[{...xyz(s.mesh),mode:'markers',type:'scatter3d',name:'整期累计网格（静态参考）',marker:{size:1,color:'#9aabb7',opacity:.22},hoverinfo:'skip'},{...xyz([]),mode:'lines',type:'scatter3d',name:'相机轨迹（截至所选时刻）',line:{width:5,color:c}},{...xyz([]),mode:'markers',type:'scatter3d',name:'此时有观测记录的片段',marker:{size:6,color:'#f58b24',line:{color:'#222',width:.5}},hoverinfo:'text',text:[]},{...xyz([]),mode:'markers',type:'scatter3d',name:'相机位置',marker:{size:9,color:'#dc2f3f',symbol:'diamond'}}],{title:s.date+'：实际观测时间切片',scene:{aspectmode:'data',xaxis:{title:'x / m'},yaxis:{title:'y / m'},zaxis:{title:'相对地面z / m'}},margin:{l:0,r:0,t:50,b:0},legend:{x:0,y:1},uirevision:s.id},{responsive:true});ready=true;update()}
function update(){if(!ready)return;const s=data[session],i=Number($('time').value),t=s.timestamps[i];const active=s.objects.filter(o=>o.intervals.some(a=>a[0]-1e-4<=t&&t<=a[1]+1e-4));$('stamp').textContent=stamp(t)+' | 输入帧 '+i+' / '+(s.timestamps.length-1)+' | 有描述且可定位的观测片段 '+active.length+' 条';const cam=s.camera.slice(0,i+1);Plotly.restyle('map',{x:[cam.map(p=>p[0]),active.map(o=>o.p[0]),[s.camera[i][0]]],y:[cam.map(p=>p[1]),active.map(o=>o.p[1]),[s.camera[i][1]]],z:[cam.map(p=>p[2]),active.map(o=>o.p[2]),[s.camera[i][2]]],text:[[],active.map(o=>esc(o.id)+'<br>'+esc(o.d)),[]]},[1,2,3]);$('rows').replaceChildren();for(const o of active.slice(0,40)){const p=document.createElement('p');p.textContent=o.id+' | '+o.d;$('rows').appendChild(p)}if(active.length>40){const p=document.createElement('p');p.textContent='列表仅显示前40条，图中显示全部当前匹配片段。';$('rows').appendChild(p)}}
for(const [i,s] of data.entries()){const o=document.createElement('option');o.value=i;o.textContent=s.date;$('session').appendChild(o)}$('session').onchange=()=>{session=Number($('session').value);change()};$('time').oninput=update;$('play').onclick=()=>{playing=!playing;$('play').textContent=playing?'暂停':'播放观测时间'};
setInterval(()=>{if(!playing||!ready)return;const i=Number($('time').value);if(i>=Number($('time').max)){playing=false;$('play').textContent='播放观测时间';return}$('time').value=Math.min(i+2,Number($('time').max));update()},200);change();
'''.replace('DATA',json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('</','<' + chr(92) + '/'))
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>DAAAM实际观测时间切片</title><style>body{font:16px system-ui;margin:24px;color:#233044}.note{background:#fff3d9;padding:16px;line-height:1.8}select,button{font:inherit;padding:8px}#time{width:100%}#map{height:720px}#rows{max-height:360px;overflow:auto}p{line-height:1.6}</style><h1>三期实际观测时间切片：带时间的三维语义图</h1><div class="note">橙色标记表示该时刻存在真实跟踪观测记录且有描述、位置支持的片段；红色是相机，轨迹显示截至当前时刻。灰色背景是<b>整期累计静态网格</b>，不会随时间重建，不能据此断言早先场景已包含后来的表面。对象标记位置也是整期保存的估计位置，<b>不是动态物体逐时刻轨迹</b>。未观测/未检索到不等于物体不存在。此页仅可视化已保存的时间记录，不能称为已完成论文完整动态4D复现。</div><p><select id="session"></select> <button id="play">播放观测时间</button></p><p id="stamp"></p><input type="range" id="time" min="0" step="1"><div id="map"></div><h2>此时有观测记录的候选片段</h2><div id="rows"></div>'''
page+='<script>'+get_plotlyjs()+'</script><script>'+js+'</script></html>';path=out/'4D时间切片演示.html';path.write_text(page);(out/'time-slice-source-report.json').write_text(json.dumps(dict(sessions=[dict(session=s['id'],frames=len(s['timestamps']),supported_described_fragments=len(s['objects'])) for s in payload],time_source='actual tracked image samples grouped into observation intervals',source_index='improvements-20261102/multimodal-index/records.json; 5552 baseline records, excluding Sep11 rerun',background='full-session cumulative static mesh sampled, NOT time-resolved mesh',position='saved per-session position, NOT per-time dynamic-object trajectory'),ensure_ascii=False,indent=2));print(path)
