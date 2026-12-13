"""Publish one fixed entry for actual shared TSDF geometry and traceable checks."""
import argparse,json,sys,hashlib,html
from pathlib import Path
sys.path.append('/home/jialianzheng/daaam-runtime/geometry-audit-deps')
import open3d as o3d
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

def main():
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--mesh-root',type=Path,required=True);p.add_argument('--measurements',type=Path,required=True);p.add_argument('--guide',type=Path,required=True);a=p.parse_args()
 m=json.loads((a.root/'input-manifest.json').read_text());status=json.loads((a.mesh_root/'status.json').read_text());assert status['completed'] and len(status['sessions'])==26
 P={s:np.loadtxt(a.root/'joint'/(s+'-poses.txt')).reshape(-1,4,4) for s in m['sessions']}
 for s in P:assert hashlib.sha256((a.root/'joint'/(s+'-poses.txt')).read_bytes()).hexdigest()==status['pose_sha256'][s]
 plans=[json.loads(x.read_text()) for x in a.measurements.glob('plan-*.json')];assert plans and len({x['fingerprint'] for x in plans})==1
 plan=plans[0];assert plan['candidate_pose_sha256']==status['pose_sha256']
 raw=[json.loads(x.read_text()) for x in sorted(a.measurements.glob('pair-*.json'))];assert len(raw)==len(plan['plan']) and all(r['fingerprint']==plan['fingerprint'] for r in raw)
 checked=[r for r in raw if r['status']=='checked'];checks=[];stats=[]
 raycast=json.loads((a.mesh_root/'mesh-holdout.json').read_text())
 mesh_checks={}
 for r in raycast['checks']:mesh_checks[(r['session_id'],r['frame'])]=r
 for n,r in enumerate(checked):
  point=(np.mean(r['world_a'],axis=0)+np.mean(r['world_b'],axis=0))/2
  name=f'sharedproof-{r["a"]}-{r["i"]}-{r["b"]}-{r["j"]}.png';dest=a.guide/name
  if not dest.exists():
   canvas=Image.new('RGB',(960,300),'white');draw=ImageDraw.Draw(canvas)
   for col,side,key in [(0,'a','i'),(1,'b','j')]:
    s,i=r[side],r[key];src=Path(m['sessions'][s]['dataset'])/'rgb'/f'{i:06d}.png'
    with Image.open(src) as im:
     w,h=im.size;thumb=im.convert('RGB').resize((480,270))
    overlay=ImageDraw.Draw(thumb);uv=np.array(r['pixels_'+side]);indices=np.linspace(0,len(uv)-1,min(len(uv),24),dtype=int)
    for k in indices:
     x,y=uv[k]*[480/w,270/h];overlay.ellipse((x-2,y-2,x+2,y+2),outline='#ffe945',width=1)
    canvas.paste(thumb,(col*480,30));draw.text((col*480+5,7),f'{s} / frame {i}',fill='black')
   canvas.quantize(colors=192).save(dest,optimize=True)
  checks.append(dict(a=r['a'],b=r['b'],i=r['i'],j=r['j'],position=point.tolist(),median_m=r['median_m'],p90_m=r['p90_m'],landmarks=r['landmarks'],passed=r['passed'],image=name,mesh_a=mesh_checks[(r['a'],r['i'])],mesh_b=mesh_checks[(r['b'],r['j'])]))
 for s,T in P.items():
  rows=[r for r in checked if s in (r['a'],r['b'])];ids=[r['i'] if r['a']==s else r['j'] for r in rows if r['passed']]
  dist=cKDTree(T[ids,:3,3]).query(T[:,:3,3])[0] if ids else np.full(len(T),1e6)
  lengths=np.linalg.norm(np.diff(T[:,:3,3],axis=0),axis=1);coverage=float(np.sum(lengths[(dist[:-1]<10)&(dist[1:]<10)])/lengths.sum())
  mesh_rows=[r for r in raycast['checks'] if r['session_id']==s]
  stats.append(dict(mesh_checked=len(mesh_rows),mesh_passed=sum(r['passed'] for r in mesh_rows),session=s,checked=len(rows),passed=sum(r['passed'] for r in rows),nearby_route_fraction=coverage,max_pair_median_m=max([r['median_m'] for r in rows],default=None)))
 mesh=o3d.io.read_triangle_mesh(str(a.mesh_root/'shared-mesh.ply'));original=dict(vertices=len(mesh.vertices),triangles=len(mesh.triangles))
 if len(mesh.triangles)>220000:mesh=mesh.simplify_quadric_decimation(220000)
 V=np.asarray(mesh.vertices);F=np.asarray(mesh.triangles);C=np.clip(np.asarray(mesh.vertex_colors)*255,0,255).astype(np.uint8)
 traces=[go.Mesh3d(x=V[:,0],y=V[:,1],z=V[:,2],i=F[:,0],j=F[:,1],k=F[:,2],vertexcolor=C,name='26期共同TSDF表面',hoverinfo='skip',lighting=dict(ambient=.85,diffuse=.6),flatshading=False)]
 for s,T in P.items():
  xyz=T[::8,:3,3];traces.append(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='lines',line=dict(width=3),name=s,visible=False,hovertemplate=s+'<br>x=%{x:.2f}m y=%{y:.2f}m z=%{z:.2f}m<extra></extra>'))
 xyz=np.array([r['position'] for r in checks]);traces.append(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='markers',marker=dict(size=4,color=[r['median_m'] for r in checks],colorscale=[[0,'#128a82'],[.5,'#dd9c35'],[1,'#cf3d4c']],cmin=0,cmax=.3,colorbar=dict(title='地标中位差 / m')),name='保留画面核验',visible=False,customdata=list(range(len(checks))),text=[f"{r['a']} ↔ {r['b']}<br>中位差 {r['median_m']:.3f}m；P90 {r['p90_m']:.3f}m<br>点击看对应原图" for r in checks],hovertemplate='%{text}<extra></extra>'))
 consensus=json.loads((a.mesh_root/'consensus-route.json').read_text());route=consensus['points'];xyz=np.array([r['position'] for r in route])
 traces.append(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='lines+markers',line=dict(color='#174fc1',width=6),marker=dict(size=3,color=['#174fc1' if r['majority_supported'] else '#db862b' for r in route]),name='多期共识参考路线',visible=False,text=[f"{r['support']}期支持；相机位置P90分散 {r['spread_p90_m']:.2f}米" for r in route],hovertemplate='%{text}<extra></extra>'))
 split=json.loads((a.mesh_root/'surface-consensus.json').read_text());areas=[r for d in split['directions'] for r in d['areas']];xyz=np.array([r['center'] for r in areas])
 traces.append(go.Scatter3d(x=xyz[:,0],y=xyz[:,1],z=xyz[:,2],mode='markers',marker=dict(size=6,color=[r['p90_m'] for r in areas],cmin=0,cmax=.6,colorscale=[[0,'#128a82'],[.5,'#dd9c35'],[1,'#cf3d4c']]),name='13期与另13期表面分歧',visible=False,text=[f"10米网格：表面距离P90 {r['p90_m']:.2f}米；{r['within_30cm_fraction']:.0%}样本在30厘米内" for r in areas],hovertemplate='%{text}<extra></extra>'))
 traces.append(go.Scatter3d(x=[-75],y=[20],z=[1.5],mode='markers+text',marker=dict(size=7,color='#be6029'),text=['两期额外覆盖的出入口'],textposition='top center',name='突出部分来源',hovertemplate='8月18日16:48与8月27日10:59<br>点击查看连续原图；局部精度仍待验收<extra></extra>'))
 fig=go.Figure(traces);fig.update_layout(margin=dict(l=0,r=0,t=0,b=0),paper_bgcolor='#f0f5f3',scene=dict(aspectmode='data',xaxis_title='x / 米',yaxis_title='y / 米',zaxis_title='z / 米',camera=dict(eye=dict(x=1.25,y=-1.3,z=1.7))),showlegend=False)
 regional=json.loads((a.root/'joint/validation.json').read_text())['sessions']
 raycast=json.loads((a.mesh_root/'mesh-holdout.json').read_text())
 assert raycast['mesh_sha256']==hashlib.sha256((a.mesh_root/'shared-mesh.ply').read_bytes()).hexdigest()
 graph=json.loads(fig.to_json());summary=dict(sessions=stats,attempted=len(raw),checked=len(checked),passed=sum(r['passed'] for r in checked),mesh=original,mesh_status=status,regional_passed=sum(r['passed'] for r in regional),regional_checked=len(regional),mesh_depth_passed=raycast['passed'],mesh_depth_checked=raycast['observations'],reliability_accepted=False,role='Fresh reserved frames after strategy selection; automatic natural-feature checks, not surveyed landmarks',limits=plan['limits'])
 summary['consensus_route']=consensus
 summary['split_surface_consensus']=split
 summary['extension_audit']=json.loads((a.mesh_root/'bulge-audit.json').read_text())
 (a.guide/'共同地图核验.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
 passed=summary['passed'];failed=len(checked)-passed
 table=''.join(f'<tr><td>{s["session"]}</td><td>{s["passed"]} / {s["checked"]}</td><td>{s["mesh_passed"]} / {s["mesh_checked"]}</td><td>{s["nearby_route_fraction"]:.0%}</td><td>{s["max_pair_median_m"]:.3f} m</td></tr>' for s in stats)
 page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>26期共同三维地图与地标核验</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f3f6f5;color:#193d46;font:16px system-ui}header{padding:25px 32px;background:#193d46;color:white}h1{margin:0 0 12px;font-size:28px}main{padding:22px;max-width:1700px;margin:auto}.cards{display:grid;grid-template-columns:repeat(4,1fr);gap:15px}.card,.panel{background:white;border:1px solid #d7e2df;border-radius:10px;padding:20px;margin-bottom:18px}.card b{display:block;font-size:32px;color:#087f82}.notice{border-left:5px solid #d59a33;background:#fff5df;padding:16px;line-height:1.8;margin:16px 0}.tools{display:flex;gap:10px;flex-wrap:wrap;margin:14px 0}button,select{font:inherit;padding:10px 14px;border:1px solid #b8cccc;border-radius:6px;background:white;color:#173d45;cursor:pointer}button.primary{background:#087f82;color:white}#map{height:650px;min-height:420px;border-radius:10px;overflow:hidden}p{line-height:1.7}img{max-width:100%;height:auto}table{width:100%;border-collapse:collapse}th,td{text-align:left;border-bottom:1px solid #dbe4e1;padding:10px}summary{cursor:pointer;font-weight:600;padding:10px}a{color:#087b82}.small{font-size:14px;color:#58717a}@media(max-width:700px){.cards{grid-template-columns:1fr 1fr}#map{height:480px}main{padding:10px}}</style>
<header><h1>26期共同三维地图与地标核验</h1><div>固定入口：localhost:8766/#fusion · 2026-11-13 · 从原始 RGB-D 重新融合</div></header><main>
<div class="cards"><div class="card"><b>26</b>期进入同一 TSDF</div><div class="card"><b>__FRAMES__</b>帧实际融合</div><div class="card"><b>__CHECKS__</b>对保留画面可核验</div><div class="card"><b>__FAILED__</b>对自动核验超差</div></div>
<div class="notice"><strong>这是实际共同三维几何，仍是待验收候选。</strong>同一空间体素融合多期深度，不是把旧网格平移后叠放。自动核验通过 __PASSED__ / __CHECKS__ 对，另有 __UNVERIFIED__ 对未取得足够匹配；这些数量不是测绘精度，也不等于所有路段已经通过。自然纹理可能包含阴影误配，固定地标身份和外部坐标仍需独立确认。</div>
<div class="notice"><strong>可靠性验收未完成：</strong>整区域留出检查通过 __REGIONAL__；实际融合表面的保留深度检查通过 __RAYCAST__。局部对应通过不能替代整条路线验收；下方保留全部失败项，未按结果放宽门槛。</div>
<section class="panel"><h2>先看表面，再看轨迹和误差</h2><div class="tools"><button class="primary" id="surface">看共同彩色表面</button><button id="paths">26期轨迹放在一起</button><button id="consensus">多期共识参考路线</button><button id="landmarks">看保留画面核验</button><button id="split">分组表面分歧</button><button id="top">二维俯视</button><button id="perspective" class="primary" aria-pressed="true">三维视角</button><select id="session"><option value="all">全部26期</option></select></div><p class="small">前五项选择检查内容，后二项切换观察方向。<a href="园区总地图.html">返回园区总地图：查看对象、区域与时间历史 →</a></p><p id="modeHelp" class="small" role="status" aria-live="polite">当前：共同彩色表面。</p><div id="map"></div><p class="small">坐标单位为米，方向不是正北。路面、路沿与近处结构来自有效深度；未观测到的楼体和空洞不补面。显示网格经过简化，完整融合网格保留在服务器。当前 __VERTS__ 顶点、__TRIS__ 三角面；体素 __VOXEL__ 米。</p></section>
<section class="panel" id="extension"><h2>突出的一块从哪里来？</h2><p><strong>采集者已确认：</strong>“那是我人为制造的意外”。保留这块作为真实的意外样本；该确认说明区域应保留，几何精度仍按原门槛检查。<a href="额外区域采集者说明.json">查看来源说明</a></p><p>图中橙色标记指向两期额外覆盖的车辆出入口附近，约在共同坐标 x=-75、y=20 米；地图可旋转，所以不固定称“左下角”。主要对应8月18日16:48与8月27日10:59。连续原图可见雨棚、百叶外墙、垃圾分类棚和弧形路沿，支持这两次确实采集了额外出入口范围。</p><img loading="lazy" src="shared-extension-sequence.png" alt="两期出入口附近的连续原始画面"><p>12对额外画面尝试中，3对取得双侧深度测量，与当前共同位姿的平移差分别约5.3、7.6、16.3厘米，其余9对证据不足。说明这块有真实场景来源，但不代表整个突出区域都已精确验收；暂不凭外形删掉，也不把它算成26期共同覆盖。</p></section><section class="panel"><h2>本轮路段修正：哪些真正采用了？</h2><p><strong>最新开发结果：</strong>对局部修正窗口按真实时间做8秒平滑过渡后，最新开发候选在原1,441对检查中通过1,439对，剩2对超差，最大中位差约0.502米。该候选尚未重新进行RGB-D融合，也未通过新画面独立验收；这些检查已用于开发诊断。当前显示的冻结网格仍有6对超差，不能把候选的2对写成当前网格已改善。</p><p>8月18日上午与8月19日上午的问题路段，新增搜索5个日期、935对画面；双侧深度测量得到5对，连续支持不足，未采用。双向单侧深度PnP分支同样未取得足够连续支持。</p><p>另以3,104条局部RGB-D测量重估逐帧运动，排除了保留画面。重新做26期联合优化后，最大目标差由1.588米变为1.662米，没有改善；该候选未替换当前地图。原有6对失败仍保留，不按外形删几何、不放宽门槛。</p><p><a href="路段修正审计.json">查看本轮处理记录</a></p></section><section class="panel"><h2>共同路线如何拟合</h2><p>先按26期轨迹的相互距离选最有代表性的实际录制作为路线顺序参考，再在附近同方向路段按每期一票取稳健中心。蓝色点有过半日期支持，橙色点支持不足；悬停可看支持期数和位置分散范围。没有把各期相机轨迹拉成同一条线，也没有强制起终点相接。这条线描述常走路线；每次走法不同，分散范围不等于地图定位误差。</p><p>共同三维表面使用真实深度重新融合；参考路线只用于解释和浏览，不拿它反过来充当几何真值。</p></section><section class="panel"><h2>独立保留画面：点击地图中的点查看</h2><p>这批画面没有用于本轮跨期约束拟合。黄色点是自动对应的自然特征，需结合固定结构检查；路面阴影、车辆和重复纹理不能直接当作确认的固定地标。</p><div class="tools"><select id="checkFilter"><option value="failed">先看超差对应</option><option value="mesh">查看融合表面检查失败</option><option value="all">查看全部可核验对应</option></select><select id="checkSelect"></select></div><p id="checkLabel"></p><img id="proof" loading="lazy" alt="两期保留画面与匹配特征"><p id="checkNumbers"></p></section>
<section class="panel"><h2>13期与另外13期是否重建出相同表面？</h2><p>按日期交替分成两组，各自从原始RGB-D重建，保持共同坐标，不做额外ICP贴合。__SPLIT__。</p><p>点击“分组表面分歧”，黄色和红色区域需要复核。两组仍使用全日期拟合的位姿，因此这是不同日期观测的表面重复性检查，不是独立定位真值。未覆盖区域、植被和真实变化也会产生距离；30厘米仅用于显示分歧，没有放宽之前的验收门槛。</p></section><section class="panel"><h2>各期核验覆盖</h2><p>“附近路线比例”指路线在通过检查的相机位置 10 米以内的比例，只说明证据分布；不是这段路线处处达到同样精度。没有匹配、没有深度的区域保持未验证。</p><table><thead><tr><th>录制</th><th>通过 / 可检查对应</th><th>表面深度通过 / 观测</th><th>附近路线比例</th><th>最差对应中位差</th></tr></thead><tbody>__TABLE__</tbody></table></section>
<details class="panel"><summary>方法、版本和验收边界</summary><p>沿用原始相机标定并按 SDK 畸变模型重采样；屏蔽可移动类别；每 5 帧抽取 1 帧，按修正后的逐帧位姿融入同一 TSDF。没有把首尾强行贴合，没有压平地面。原始实体库保留源地图版本；园区总地图另用有版本校验的局部近似转换显示对象，保留待定位与未复核状态，不因此确认身份或几何精度。</p><p>自动对应检查阈值：每对中位三维差小于 0.15 米、P90 小于 0.30 米、至少 20 个可用对应。整区域留出试验与当前观测条件下的核验不同，两项结果分别保留；未通过项目不会因渲染更好看而改成通过。</p><p><a href="共同地图核验.json">下载本页核验统计</a> · <a href="26期统一坐标检查.html">查看此前区域留出检查</a> · <a href="https://www.open3d.org/docs/release/tutorial/pipelines/rgbd_integration.html">Open3D TSDF 方法说明</a></p></details></main>
<script>__PLOTLY__</script><script>
const figure=__FIGURE__, checks=__DATA__, sessionNames=__SESSIONS__, markerIndex=27;let mode='surface';
const map=document.getElementById('map'),session=document.getElementById('session'),select=document.getElementById('checkSelect');
for(const s of sessionNames){let o=document.createElement('option');o.value=s;o.textContent=s;session.append(o)}
const modeDescriptions={surface:'当前：共同彩色表面。显示多期RGB-D融合的道路与周边结构；查看对象和时间历史请返回园区总地图。',paths:'当前：26期相机轨迹。线条表示录制时相机走过的路线；下拉框可只看一期。',consensus:'当前：多期共识参考路线。蓝色为多数录制支持的参考路线，橙色为支持不足处；不是规划巡逻路线或地标真值。',landmarks:'当前：保留画面核验。彩色圆点是跨期几何检查位置，不是实体；绿到红表示误差由小到大，点击看对应原图。',split:'当前：分组表面分歧。比较两个13期组的重建结果，暖色表示表面差异较大；不是安全风险等级。'};
function drawMode(){const s=session.value,visible=figure.data.map((_,i)=>i===0?mode!=='paths':i===markerIndex?mode==='landmarks':i===28?mode==='consensus':i===29?mode==='split':i===30?['surface','consensus'].includes(mode):mode==='paths'&&(s==='all'||sessionNames[i-1]===s));for(const id of Object.keys(modeDescriptions)){const button=document.getElementById(id);button.className=id===mode?'primary':'';button.setAttribute('aria-pressed',String(id===mode));}document.getElementById('modeHelp').textContent=modeDescriptions[mode];Plotly.restyle(map,{visible});}
function setCamera(top){for(const id of ['top','perspective']){const active=(id==='top')===top;document.getElementById(id).className=active?'primary':'';document.getElementById(id).setAttribute('aria-pressed',String(active));}Plotly.relayout(map,{'scene.camera':top?{eye:{x:0,y:0,z:2.5},up:{x:0,y:1,z:0},projection:{type:'orthographic'}}:{eye:{x:1.25,y:-1.3,z:1.7},up:{x:0,y:0,z:1},projection:{type:'perspective'}}});}
document.getElementById('split').onclick=()=>{mode='split';drawMode()};document.getElementById('consensus').onclick=()=>{mode='consensus';drawMode()};document.getElementById('surface').onclick=()=>{mode='surface';drawMode()};document.getElementById('paths').onclick=()=>{mode='paths';drawMode()};document.getElementById('landmarks').onclick=()=>{mode='landmarks';drawMode()};session.onchange=()=>{mode='paths';drawMode()};
document.getElementById('top').onclick=()=>setCamera(true);document.getElementById('perspective').onclick=()=>setCamera(false);
function showCheck(i){const r=checks[i];if(!r)return;document.getElementById('checkLabel').textContent=r.a+' 第'+r.i+'帧 ↔ '+r.b+' 第'+r.j+'帧';document.getElementById('proof').src=r.image;document.getElementById('checkNumbers').textContent=(r.passed?'此对自动检查通过':'此对超差，待复核')+'；'+r.landmarks+'个对应；中位差 '+r.median_m.toFixed(3)+' 米；P90 '+r.p90_m.toFixed(3)+' 米。融合表面深度检查：前一期 '+(r.mesh_a.passed?'通过':'未通过')+'，后一期 '+(r.mesh_b.passed?'通过':'未通过')+'。';select.value=String(i)}
function filterChecks(){select.replaceChildren();const filter=document.getElementById('checkFilter').value;checks.forEach((r,i)=>{if(filter==='failed'&&r.passed)return;if(filter==='mesh'&&r.mesh_a.passed&&r.mesh_b.passed)return;const o=document.createElement('option');o.value=i;o.textContent=r.a+' ↔ '+r.b+' · '+r.median_m.toFixed(3)+'m';select.append(o)});if(select.options.length)showCheck(Number(select.value));}
select.onchange=()=>showCheck(Number(select.value));document.getElementById('checkFilter').onchange=filterChecks;
Plotly.newPlot(map,figure.data,figure.layout,{responsive:true,displaylogo:false}).then(()=>{drawMode();map.on('plotly_click',e=>{const p=e.points[0];if(p.curveNumber===30){document.getElementById('extension').scrollIntoView({behavior:'smooth',block:'start'});return;}if(p.curveNumber===markerIndex){document.getElementById('checkFilter').value='all';filterChecks();showCheck(Number(p.customdata));document.getElementById('proof').scrollIntoView({behavior:'smooth',block:'center'});}});});filterChecks();
</script></html>'''
 replacements={'__FRAMES__':f'{status["integrated_frames"]:,}','__CHECKS__':str(len(checked)),'__FAILED__':str(failed),'__PASSED__':str(passed),'__UNVERIFIED__':str(len(raw)-len(checked)),'__VERTS__':f'{original["vertices"]:,}','__TRIS__':f'{original["triangles"]:,}','__VOXEL__':str(status['voxel_m']),'__TABLE__':table,'__PLOTLY__':get_plotlyjs(),'__FIGURE__':json.dumps(graph,ensure_ascii=False),'__DATA__':json.dumps(checks,ensure_ascii=False),'__SESSIONS__':json.dumps(list(P))}
 replacements.update(__REGIONAL__=f"{summary['regional_passed']} / {summary['regional_checked']} 个非参考期",__RAYCAST__=f"{summary['mesh_depth_passed']} / {summary['mesh_depth_checked']} 个画面观测")
 replacements['__SPLIT__']='；'.join(f"方向 {i+1}：中位距离 {d['median_m']:.3f} 米、P90 {d['p90_m']:.3f} 米、{d['within_30cm_fraction']:.1%} 表面采样在另一组表面30厘米内" for i,d in enumerate(split['directions']))
 for key,value in replacements.items():page=page.replace(key,value)
 (a.guide/'26期共同三维地图.html').write_text(page)
 print(json.dumps({k:v for k,v in summary.items() if k not in ['sessions','mesh_status','consensus_route','split_surface_consensus','extension_audit']},ensure_ascii=False))

if __name__=='__main__':main()
