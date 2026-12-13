"""Publish actual reconstruction comparisons, evidence, and explicit limitations.
Does not replace production maps, graph identities, or query index coordinates.
"""
from pathlib import Path
import json,shutil,itertools,html,sys,time
import numpy as np,plotly.graph_objects as go
from evaluate_private_geometry_ablation import mesh
from audit_private_geometry_inputs import ROOT,OUT,SESSIONS
GUIDE=ROOT/'technical-guide';ASSETS=GUIDE/'geometry-improvement-assets';ASSETS.mkdir(exist_ok=True)
CSS='body{font:16px/1.7 system-ui,sans-serif;color:#23364b;margin:0;background:#f4f7fa}main{max-width:1200px;margin:auto;padding:25px}h1{font-size:26px}section{background:white;padding:20px;margin:20px 0;border-radius:10px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #dae1e8;padding:9px;text-align:left}img{max-width:100%}a{color:#1767a0}.warning{background:#fff4dc;padding:15px}.row{display:flex;gap:16px;flex-wrap:wrap}.row>div{flex:1;min-width:250px}iframe{width:100%;height:650px;border:1px solid #dae1e8}button,select{font:inherit;padding:8px;margin:4px}code{word-break:break-all}'
def doc(title,body):return '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>'+title+'</title><style>'+CSS+'</style><main>'+body+'</main></html>'
def simplemesh(path,voxel=.18):
 V,F=mesh(path);_,inv=np.unique(np.floor(V[:,:3]/voxel).astype(int),axis=0,return_inverse=True);count=np.bincount(inv);W=np.column_stack([np.bincount(inv,weights=V[:,i])/count for i in range(6)]);G=inv[F];keep=(G[:,0]!=G[:,1])&(G[:,1]!=G[:,2])&(G[:,0]!=G[:,2]);G=G[keep];_,ix=np.unique(np.sort(G,axis=1),axis=0,return_index=True);G=G[np.sort(ix)];used,idx=np.unique(G,return_inverse=True);return W[used],idx.reshape(-1,3),dict(source_faces=len(F),display_faces=len(G),display_voxel_m=voxel)
def box_trace(low,high):
 pts=np.array(list(itertools.product(*zip(low,high))));xs=[];ys=[];zs=[]
 for a,b in itertools.combinations(range(8),2):
  if np.count_nonzero(pts[a]!=pts[b])!=1:continue
  xs.extend([pts[a,0],pts[b,0],None]);ys.extend([pts[a,1],pts[b,1],None]);zs.extend([pts[a,2],pts[b,2],None])
 return go.Scatter3d(x=xs,y=ys,z=zs,mode='lines',line=dict(color='#ed7e25',width=5),name='核对画面中的石柱：可见深度范围',hoverinfo='name')
def view(name,path,local=False):
 target=GUIDE/('重建改进-'+name+'.html');reportfile=OUT/('display-'+name+'.json')
 if target.exists() and reportfile.exists() and json.loads(reportfile.read_text()).get('source_mtime_ns')==path.stat().st_mtime_ns:return target.name
 V,F,stats=simplemesh(path,.08 if local else .18);fig=go.Figure(go.Mesh3d(x=V[:,0].round(4),y=V[:,1].round(4),z=V[:,2].round(4),i=F[:,0],j=F[:,1],k=F[:,2],vertexcolor=np.rint(V[:,3:6]).astype('uint8'),flatshading=False,lighting=dict(ambient=.9,diffuse=.35,specular=0),name='实际几何',hoverinfo='skip'))
 if local:
  rec=json.loads((OUT/'local-semantic-evidence/records.json').read_text())['records'][0];lo,hi=rec['depth_supported_bounds_m'];fig.add_trace(box_trace(lo,hi));center=(np.array(lo)+hi)/2;fig.add_trace(go.Scatter3d(x=[center[0]],y=[center[1]],z=[hi[2]+.6],mode='markers+text',text=['石柱：原始画面已核对'],marker=dict(size=4,color='#ed7e25'),textposition='top center',name='画面核对示例'))
 fig.update_layout(height=640,margin=dict(l=0,r=0,b=0,t=15),paper_bgcolor='#f5f7fa',scene=dict(aspectmode='data',camera=dict(eye=dict(x=1.3,y=1.3,z=.9)),xaxis=dict(visible=False),yaxis=dict(visible=False),zaxis=dict(visible=False)),showlegend=False)
 target.write_text(doc('实际几何候选：'+name,'<p>实际数据重建；可拖动旋转、滚轮放大。'+('橙框仅为所选柱子可见深度的范围，不是完整实物包围框。' if local else '全段仍有缺失，未通过整体质量验收。')+'</p>'+fig.to_html(full_html=False,include_plotlyjs=True,config=dict(displaylogo=False,responsive=True))))
 reportfile.write_text(json.dumps(dict(**stats,source=str(path),source_mtime_ns=path.stat().st_mtime_ns,production_changed=False),indent=2));return target.name
def publish():
 for p in OUT.glob('*.png'):shutil.copy2(p,ASSETS/p.name)
 sem=json.loads((OUT/'local-semantic-evidence/records.json').read_text());rec=sem['records'][0]
 for k in ['rgb_path','mask_path','overlay_path']:shutil.copy2(rec[k],ASSETS/Path(rec[k]).name)
 # Keep one root-level source image for Markdown clients that disallow nested paths.
 shutil.copy2(rec['overlay_path'],GUIDE/'入口石柱实际分割证据.png')
 localname=view('入口候选',OUT/'verified-v008-calibrated/native/backend/mesh.ply',True)
 full=[]
 for sid in SESSIONS:
  p=OUT/('full-'+sid)/'native/backend/mesh.ply';report=OUT/('full-'+sid)/'report.json'
  if sid==SESSIONS[-1]:p=OUT/('full-'+sid)/'registration-safe-mesh.ply'
  if p.exists() and report.exists():full.append((sid,view(sid,p)))
 ablation=json.loads((OUT/'fusion-ablation.json').read_text())
 # prefer verified snapshots; old initial report preserved separately
 variants=ablation['variants'];rows=''.join('<tr><td>'+html.escape(v['name'])+'</td><td>'+str(v['voxel_m'])+'</td><td>'+f"{v['median_frame_surface_m']*100:.2f}"+'</td><td>'+f"{v['mean_fraction_within_5cm']*100:.1f}%"+'</td></tr>' for v in variants if v['name'].startswith('verified'))
 body='<h1>私有数据重建改进：结果与真实证据</h1><p><a href="/map.html">原地图</a> · <a href="跨期实体记忆.html">原跨期候选</a></p><div class="warning">这是独立的几何改进候选，原生产地图／场景图／跨期身份未替换。已有局部改善，但全段缺面、真实对象质量和独立定位精度尚未验收。</div>'
 body+='<section><h2>1. 原图中有，不代表深度里有</h2><img src="geometry-improvement-assets/入口原始RGB与深度.png"><p>白色为0.25～8米内有效深度。三期抽样中约52%～55%的像素落入这个范围，其余包括远距离、无效深度。不能用填洞伪造没测到的表面，也不能把远处全部当成无效测量。</p></section>'
 body+='<section><h2>2. 入口短段真实重建对照</h2><img src="geometry-improvement-assets/入口短段融合对照.png"><table><tr><th>方案</th><th>体素/米</th><th>留出帧表面距离中位数/厘米</th><th>5厘米内比例</th></tr>'+rows+'</table><p>相同入口240帧，180帧融合、60帧按整块留出。表面距离是传感数据一致性，不是测绘精度。仅细化体素未改善全部指标，加入外参微调才在该短段改善。</p><iframe src="'+localname+'" loading="lazy"></iframe></section>'
 body+='<section><h2>3. 从实际画面核对的一根石柱</h2><div class="row"><div><img src="geometry-improvement-assets/100-rgb.png"><p>原始第100帧</p></div><div><img src="geometry-improvement-assets/100-overlay.png"><p>FastSAM真实分割；本轮人工选定这个可见目标，再由模型描述。</p></div></div><p><b>画面核对描述：</b>入口右侧的深灰色石柱，表面有横向接缝。局部区域名称“入口短段”为本轮人工选定，未冒称自动识别房间。</p><details><summary>DAM本次真实输出（仍可能有推断错误）</summary>'+html.escape(rec['description'])+'</details><p>分割与本次描述使用相同原图、相同掩码，原图/掩码已保存。可见深度范围不是完整物体几何；没有据此确认跨期身份。</p><a href="'+rec['source_frame_url']+'" target="_blank">打开对应完整原始画面</a></section>'
 qdata=dict(session=rec['session'],frame=rec['frame'],time_unix_s=rec['time_unix_s'],position=rec['position_m'],url=rec['source_frame_url'])
 body+='<section><h2>4. 可追溯查询示例</h2><p>这是读取保存证据的固定查询，未调用语言模型自由推理。</p><select id="question"><option value="what">这次核对的对象是什么？</option><option value="when">何时观察到这根柱子？</option><option value="where">它的估计位置在哪里？</option></select><button id="ask">查证据</button><p id="answer"></p><script>const evidence='+json.dumps(qdata)+';document.getElementById("ask").onclick=function(){const q=document.getElementById("question").value;let text=q==="what"?"核对目标：入口右侧深灰色石柱。":q==="when"?"保存观测时间："+new Date(evidence.time_unix_s*1000).toLocaleString("zh-CN",{timeZone:"Asia/Shanghai"})+"（北京时间，仅该证据帧，不表示完整存在区间）。":"可见深度点估计中心（候选地图坐标，米）："+evidence.position.map(x=>x.toFixed(2)).join(", ")+"；不是测绘定位。";document.getElementById("answer").textContent=text+" 来源："+evidence.session+"，第"+evidence.frame+"帧。"};document.getElementById("ask").click();</script></section>'
 if full:
  body+='<section><h2>5. 全段几何候选</h2><p>每期完整融合，仍保留缺面与测量噪声；此处未把旧对象坐标直接搬到新地图上，避免错配。页面按日期加载。</p><select id="full-date">'+''.join('<option value="'+f+'"'+(' selected' if s==SESSIONS[-1] else '')+'>'+s+'</option>' for s,f in full)+'</select><iframe id="full-map" src="'+full[-1][1]+'" loading="lazy"></iframe><script>document.getElementById("full-date").onchange=function(){document.getElementById("full-map").src=this.value}</script></section>'
 body+='<section><h2>6. 被拒绝的改进和仍未通过的事项</h2><p>9月14日精细配准候选在一批验证对应上改善，但新帧复核由43.9厘米变为51.6厘米，拒绝采用。此页全段几何已撤销该候选整体变换，保留原跨期配准；局部重建改善不能当跨期质量通过。现有回环支持主要集中于8月一次局部重访，不能强行闭合三期。完整细腻建筑模型、可靠跨期实体、动态轨迹和缺失判断仍未验收。</p><p>详细记录：<a href="重建改进实测报告.md">实测报告</a>。</p></section>'
 # Production guide server intentionally exposes only flat filenames.
 for p in ASSETS.glob('*.png'):
  dest=GUIDE/('改进证据-'+p.name);shutil.copy2(p,dest);body=body.replace('geometry-improvement-assets/'+p.name,dest.name)
 (GUIDE/'重建改进与验证.html').write_text(doc('私有数据重建改进',body));print('Published',len(full),'full geometries and local evidence',flush=True)
if __name__=='__main__':publish()
