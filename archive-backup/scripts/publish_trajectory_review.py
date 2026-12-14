"""Publish versioned trajectory experiments from measured artifacts, not endpoint-only verdicts."""
import argparse,base64,html,json
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--guide',type=Path,required=True);p.add_argument('--atlas-root',type=Path,required=True);a=p.parse_args();root=a.root
specs=[('20260831_151648','validation.json','candidate','geometry','同一期RGB-D回环约束','34对双深度候选：16对拟合集合，优化器选用3对；18对留出检查。仅覆盖局部重访。','0831-loop.jpg'),('20260819_093909','cross-validation.json','cross-candidate','cross-geometry','跨日期RGB-D背景辅助修复','以8月27日估计地图作参考；入口、道路与返回入口的双深度对应。15组拟合集合、12组留出约束。参考图误差可能传入，不能当测绘真值。','0819-background.jpg')]
reports=[]
for sid,validation,candidate,geometry,label,description,picture in specs:
 f=root/sid/validation
 if not f.exists():continue
 d=json.loads(f.read_text());meta=json.loads((root/sid/candidate/'trajectory_metadata.json').read_text());d.update(session=sid,label=label,description=description,picture=picture,geometry_complete=(root/sid/geometry/'report.json').exists())
 old=np.loadtxt(Path(meta['source'])/'pose/poses.txt').reshape(-1,4,4);new=np.loadtxt(root/sid/candidate/'pose/poses.txt').reshape(-1,4,4)
 d['old']=old[::10,:3,3].tolist()+[old[-1,:3,3].tolist()];d['new']=new[::10,:3,3].tolist()+[new[-1,:3,3].tolist()];reports.append(d)
sid='20260821_151407';f=root/sid/'body-validation.json'
if f.exists():
 m=json.loads(f.read_text())['methods'];source=Path('/home/jialianzheng/daaam-runtime/all-sessions-20261106')/sid/'droid-dataset';old=np.loadtxt(source/'pose/poses.txt').reshape(-1,4,4);new=np.loadtxt(root/sid/'body-geometry/pose/poses.txt').reshape(-1,4,4)
 # For this comparison only, express both trajectories in the old initial camera frame.
 ts=np.array(json.loads((source/'timestamps.json').read_text()));nt=json.loads((root/sid/'body-geometry/timestamps.json').read_text());i=int(np.argmin(abs(ts-nt[0])));new=(old[i]@np.linalg.inv(new[0]))@new
 reports.append(dict(session=sid,label='保存轨迹＋相机外参/时间校准候选',description='从实测机器人轨迹换算相机位置，不加平地约束。排除8帧无轨迹时间支持的图像，共6248帧。局部深度残差比DROID大，闭合改善不能替代全程质量验收。',before=m['droid'],after=m['body_geometry'],picture=sid+'/body-preview.png',geometry_complete=(root/sid/'body-geometry-map/report.json').exists(),old=old[::10,:3,3].tolist()+[old[-1,:3,3].tolist()],new=new[::10,:3,3].tolist()+[new[-1,:3,3].tolist()],candidate_gate_passed=None,scope='Held-out local RGB-D motions and depth samples; not surveyed absolute accuracy.'))
def image(name):
 f=root/name
 return '<img alt="实际结果证据" src="data:image/'+('png' if f.suffix=='.png' else 'jpeg')+';base64,'+base64.b64encode(f.read_bytes()).decode()+'" style="max-width:100%">' if f.exists() else ''
css='body{font:16px/1.7 system-ui;margin:0;background:#f4f6f5;color:#203c46}main{max-width:1200px;margin:auto;padding:24px}section{background:white;border:1px solid #d5e1dd;border-radius:10px;padding:22px;margin:18px 0}h1{font-size:28px}h2{font-size:22px}.note{background:#fff1d8;padding:14px}table{border-collapse:collapse;width:100%}td,th{padding:9px;border-bottom:1px solid #ddd;text-align:left}canvas{width:100%;background:#f0f4f2}a{color:#087e82}'
body='<main><h1>现在的效果与轨迹修复</h1><p>固定入口 localhost:8766 · 2026-11-13实验更新</p><section><h2>为什么以前说修复过，仍有偏移？</h2><p>之前修复了部分局部位姿跳变，没有验证所有日期的全程回环。原方法选择只比较局部RGB-D一致性，不能代表整条路线准确。现在明确分开局部质量、重访一致性和跨日期对齐。</p><p class="note">同一园区的固定结构应该能对齐；起止拍摄位置和走过的路线可以不同。不会为了让26条线一样而强制闭合或形变。目前仍未完成26期统一坐标几何合图。</p><h2>怎么查看？</h2><ol><li>先看下面三期的修复前后与实际重建表面。</li><li>“实体与事件记忆”中，有新几何的日期默认显示已重建候选；取消“查看最新已重建几何”可对照旧对象库地图。</li><li>新几何不叠加未经重算的旧物体位置。查看旧实体证据请切回旧版或进入实体页。</li><li>绿点为起点、蓝点为终点；点路线查附近采样原图，不能仅凭线是否闭合判定好坏。</li></ol></section>'
for k,d in enumerate(reports):
 body+='<section><h2>'+d['session']+'：'+html.escape(d['label'])+'</h2><p>'+html.escape(d['description'])+'</p><table><tr><th>指标</th><th>旧版</th><th>候选</th></tr>'
 for key,label in [('endpoint_m','首尾距离（不是定位误差）'),('z_range_m','Z范围（不是海拔）'),('heldout_translation_median_m','留出约束残差中位数'),('depth_median_m','原始深度投影残差中位数')]:
  body+='<tr><td>'+label+'</td><td>'+f"{d['before'][key]:.3f} m"+'</td><td>'+f"{d['after'][key]:.3f} m"+'</td></tr>'
 body+='</table><p>8月21日的留出项是局部RGB-D运动；另两期是重访/跨期相对位姿。三者不能横向当作统一绝对精度比较。</p><p>红：旧轨迹，蓝：新候选。以起始相机对齐作对照，不强制首尾重合。</p><canvas id="comparison-'+str(k)+'" width="1050" height="420"></canvas>'+image(d['picture'])
 if d['session']=='20260821_151407':body+='<p class="note">独立跨日期复核：返回段两处相对位置残差由75.45/83.52米降为1.58/0.64米，未用这些对应拟合轨迹。途中另有一处约3.22米差异；参考图也有误差，仍非全程精度通过。</p>'
 if d['geometry_complete']:body+='<p><a href="轨迹修复几何-'+d['session']+'.html">打开这版实际重建三维表面</a> · 全部支持帧融合完成，语义与实体位置未重建。</p>'
 else:body+='<p class="note">整期几何正在融合，尚未发布完成地图。</p>'
 body+='</section>'
registration_file=root/'20260821_151407/rigid-registration-review.json'
if registration_file.exists():
 registration=json.loads(registration_file.read_text())
 body+='<section><h2>为什么轨迹改善了，还不能直接合图？</h2><p>最新补查：把8月21日新轨迹与8月27日参考图的9处相机位置对应作同一个刚体变换。全部对应参与拟合后，残差中位数 '+f"{registration['all_anchor_fit_median_m']:.2f}"+' 米，最大 '+f"{registration['all_anchor_fit_max_m']:.2f}"+' 米。按整片空间区域留出再检查，最大残差 '+f"{registration['heldout_max_m']:.2f}"+' 米，未通过现有0.30米内部门槛。</p><p>这说明稀疏对应下的全图配准仍不能可靠外推；参考图也有误差。这些数值不是测绘定位误差，也不是26期全部配准的结果。单期首尾接近与多期建筑对齐是两个检查。</p></section>'
body+='<section><h2>仍未完成的验收</h2><ul><li>26期统一坐标配准：需要沿整条路线分布的固定背景约束，当前仍为独立地图。</li><li>建筑与墙柱是否重影、局部是否缺面，还需结合原始深度与重访画面逐段检查。</li><li>本轮新几何未重算物体语义、区域和实体位置；旧实体库版本保留，避免混用坐标。</li><li>首尾较近、局部残差较小，都不能代表绝对测绘精度或跨期身份已经确认。</li></ul></section><section><h2>26期旧实体库所用位姿诊断</h2><p>有新候选的日期在图集可切换新旧版本。下表保留旧实体库来源，便于追溯。</p><table><tr><th>录制</th><th>旧首尾/m</th><th>旧Z范围/m</th><th>更新</th></tr>'
for d in json.loads((a.atlas_root/'trajectory-evidence/audit.json').read_text()):
 state='本页有新几何候选' if any(r['session']==d['session'] for r in reports) else d['status'];body+='<tr><td>'+d['session']+'</td><td>'+f"{d['endpoint_distance_m']:.2f}"+'</td><td>'+f"{d['z_range_m']:.2f}"+'</td><td>'+html.escape(state)+'</td></tr>'
body+='</table></section></main>'
script='''<script>const R=__DATA__;for(let k=0;k<R.length;k++){const cv=document.getElementById('comparison-'+k),c=cv.getContext('2d'),d=R[k];for(let view=0;view<2;view++){const rows=[d.old,d.new].map(p=>p.map((x,i)=>view?[i/(p.length-1),x[2]]:[x[0],x[1]])),all=rows.flat(),lo=[Math.min(...all.map(x=>x[0])),Math.min(...all.map(x=>x[1]))],hi=[Math.max(...all.map(x=>x[0])),Math.max(...all.map(x=>x[1]))];let sx=450/Math.max(.01,hi[0]-lo[0]),sy=330/Math.max(1,hi[1]-lo[1]);if(!view)sx=sy=Math.min(sx,sy);for(let j=0;j<2;j++){c.strokeStyle=['#c9675f','#2459ce'][j];c.lineWidth=2;c.beginPath();rows[j].forEach((p,i)=>{const x=30+view*525+(p[0]-lo[0])*sx,y=375-(p[1]-lo[1])*sy;i?c.lineTo(x,y):c.moveTo(x,y)});c.stroke()}c.fillStyle='#203c46';c.font='16px sans-serif';c.fillText(view?'Z随录制进度（米）':'XY平面（等比例）',30+view*525,25)}} </script>'''.replace('__DATA__',json.dumps([{k:d[k] for k in ['old','new']} for d in reports]).replace('<','\\u003c'))
page='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>当前效果与轨迹修复</title><style>'+css+'</style>'+body+script+'</html>'
(root/'当前效果与轨迹修复.html').write_text(page);(a.guide/'当前效果与轨迹修复.html').write_text(page)
(root/'review-summary.json').write_text(json.dumps([{k:v for k,v in d.items() if k not in ['old','new','heldout_edges','raw_depth_samples']} for d in reports],indent=2))
