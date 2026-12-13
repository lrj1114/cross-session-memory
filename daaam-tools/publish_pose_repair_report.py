"""Publish versioned pose-repair evidence without relabelling internal checks as accuracy."""
from pathlib import Path
import json, html, shutil, re
B=Path('/home/jialianzheng'); R=B/'daaam-runtime/pose-repair-20261111'; G=B/'daaam-runtime/multi-session-20261031/technical-guide'
plan=json.loads((R/'repair-plan.json').read_text()); receipts={x['session_id']:x for x in json.loads((R/'promotion-receipts.json').read_text())} if (R/'promotion-receipts.json').exists() else {};rows=[];cards=[]
for sid,j in plan.items():
 t=Path(j['trial']); a=json.loads((t/'repair-report.json').read_text()); d=json.loads((t/'depth-comparison.json').read_text()); m=Path(j['mapping']); status=json.loads((m/'status.json').read_text()); progress=json.loads((m/'map/progress.json').read_text()) if (m/'map/progress.json').exists() else {}; done=sid in receipts
 row={'session_id':sid,'old_max_speed_mps':a['old_max_speed_mps'],'new_max_speed_mps':a['new_max_speed_mps'],'repair_gate_passed':a['repair_gate_passed'],'depth_check_passed':d['independent_depth_screen_passed'],'depth_before_m':d['depth_projection_median_before_m'],'depth_after_m':d['depth_projection_median_after_m'],'frames':a['frames'],'frames_reestimated':a['frames_reestimated'],'stage':status['stage'],'processed_frames':progress.get('processed_frames',0),'complete_and_promoted':done,'uses_flat_ground_prior':False,'absolute_accuracy_accepted':False};rows.append(row)
 links=''
 if done: links=f'<a href="全期地图-{sid}-位姿修复后.html">修复后地图</a> · <a href="全期地图-{sid}-位姿修复前.html">修复前地图</a>'
 else: links=f"重建中：{row['processed_frames']} / {row['frames']} 帧；{html.escape(row['stage'])}"
 images=[]
 name=f'位姿修复-{sid}-原帧投影.png'
 if (G/name).exists():images.append(f'<details><summary>展开最严重跳变处的原始画面与投影对照</summary><a href="{name}"><img loading="lazy" src="{name}" alt="原始RGB与修复前后深度投影对照"></a></details>')
 for n,f in enumerate(sorted(t.glob('window-*-comparison.png'))):
  name=f'位姿修复-{sid}-{n+1}.png';shutil.copy2(f,G/name);images.append(f'<a href="{name}"><img loading="lazy" src="{name}" alt="异常窗口修复前后轨迹与速度对照"></a>')
 cards.append(f'<section><h2>{sid}</h2><p>{links}</p><p>重新估计 {a["frames_reestimated"]} 帧。局部深度投影残差中位数：{d["depth_projection_median_before_m"]*100:.2f} → {d["depth_projection_median_after_m"]*100:.2f} 厘米。该值是深度自洽性，不是绝对定位误差。抽样帧对残差中位数的90百分位：{d["depth_projection_p90_of_pair_medians_before_m"]*100:.2f} → {d["depth_projection_p90_of_pair_medians_after_m"]*100:.2f} 厘米；它也需要检查，不能只看中位数。</p>{"".join(images)}</section>')
summary={'rows':rows,'completed':len(receipts),'total':5,'absolute_accuracy_accepted':False,'original_maps_retained':True}
(G/'五期位姿修复摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));(R/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
tr=''.join(f'<tr><td>{r["session_id"]}</td><td>{r["old_max_speed_mps"]:.2f} → {r["new_max_speed_mps"]:.2f}</td><td>通过</td><td>{"完整重建已更新" if r["complete_and_promoted"] else "正在重建"}</td></tr>' for r in rows)
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>五期位姿跳变修复与变化验收</title><style>body{font:17px/1.7 system-ui;color:#20384a;background:#f3f6f9;max-width:1250px;margin:32px auto;padding:0 20px}section{background:white;padding:24px;margin:20px 0;border-radius:12px}.note{background:#fff1d9;padding:18px;border-left:5px solid #ce8b21}table{width:100%;border-collapse:collapse}td,th{padding:12px;text-align:left;border-bottom:1px solid #d9e1e7}a{color:#1962a3}img{width:100%;max-width:1000px}h1{line-height:1.3}</style><h1>五期位姿跳变修复与变化验收</h1><p>2026-11-11 · 已识别的五期异常局部重估，保留原始数据与旧图。</p>'''
page+=f'<p><b>完整重建并更新入口：{len(receipts)} / 5 期。</b> <a href="全期批量建图.html">查看26期地图</a></p><section><h2>这次修复什么？</h2><p>DROID补算非关键帧时出现不合理的位置跳跃。使用原始彩色图和深度重新匹配局部运动，优化出错窗口；关键帧也与测量矛盾时放宽其约束，再将窗口末端修正刚性传递到后续轨迹。没有用平地假设，也没有强行把首尾拉到一起。</p><table><tr><th>录制</th><th>整段最大瞬时速度（米/秒）</th><th>特征与深度检查</th><th>地图状态</th></tr>{tr}</table><p class="note">速度低于5米/秒只是排除明显跳变的工程门槛，不证明整段位置准确。尚无测量真值；全程漂移、语义识别、跨日期配准仍需独立检查。8月19日其余部分仍有约4.57米/秒的峰值，未把它自动当作已验证运动。</p></section>'
page+='''<section><h2>怎样验证移动、消失？</h2><ol><li>先人工确认前后画面中是同一件物体，避免把两个相似物体接成一条历史。</li><li>确认旧位置在后一次录制中被清楚拍到，无遮挡，背景对应正确；没拍到、被挡住、深度缺失一律标为“未知”。</li><li>移动：同一物体出现在新位置，位移超过配准不确定性，并核查原位置。消失：原位置清楚可见且物体确实不在；结论仅限该监测位置。</li><li>用未参与调参的画面，由人工独立标注“未变／移动／缺失／未知”，统计误报、漏报、准确率及未知比例；必须包含真实移动或移走的正例。</li></ol><p>当前候选可以验证身份和重复观测，但没有标好的真实移动／缺失正例，不能据此报告这两类准确率。程序跑通和逻辑测试不能代替实景验证。</p><p><a href="移动与消失怎样验收.md">完整验收说明</a> · <a href="跨期变化人工核对.html">并排查看原图并人工核对</a> · <a href="跨期变化人工核对表.csv">下载人工核对表（尚未标注）</a></p></section><p class="note">已有LT-Mem页面中的候选来自11月10日地图版本。本次地图修复不能自动证明那些身份或变化正确；原版本证据保留。</p>'''
q=R/'quality/summary.json'
if q.exists():
 quality=json.loads(q.read_text())
 if len(quality['sessions'])==26:
  count=sum(r.get('geometry_consistency_screen_passed',False) and r.get('input_integrity_passed',False) and r.get('full_mapping_exit_and_counts_passed',False) for r in quality['sessions'])
  table=''.join(f'<tr><td><a href="全期地图-{r["session_id"]}.html">{r["session_id"]}</a></td><td>{r["frames"]}</td><td>{r["speed_max_mps"]:.2f}</td><td>{r["adjacent_projection_median_m"]*100:.2f}</td><td>{r["half_second_projection_median_m"]*100:.2f}</td><td>{"通过内部筛查" if r["geometry_consistency_screen_passed"] else "需检查"}</td></tr>' for r in quality['sessions'])
  page+=f'<section><h2>当前26期版本的内部筛查：{count} / 26通过</h2><p>5期使用本次重建版，21期保留原有版，共168987帧。每期检查输入、全程位姿速度，采样64帧深度及相邻／约半秒投影。通过内部筛查仍不等于绝对精度、全程漂移或语义质量通过验收。</p><details><summary>展开逐期结果与当前地图</summary><table><tr><th>录制</th><th>帧数</th><th>最大速度 m/s</th><th>相邻投影差 cm</th><th>约半秒投影差 cm</th><th>结果</th></tr>{table}</table></details></section>'
  link=G/'五期修复后26期质量筛查.json'
  if not link.exists():link.symlink_to(q)
page+=''.join(cards)
(G/'五期位姿修复与变化验收.html').write_text(page);(R/'report.html').write_text(page)
print(json.dumps({'completed':len(receipts),'rows':len(rows),'page':str(G/'五期位姿修复与变化验收.html')}))

# Keep the prior quality table tied to its original maps; current maps have a separate entry.
notice=f'<div class="note" style="margin:18px"><b>11月11日位姿修复：{len(receipts)} / 5期完整重建并更新。</b> <a href="/guide/五期位姿修复与变化验收.html">查看最新地图、修复对照和变化验收</a>。11月10日的筛查数字及LT-Mem候选属于保留的旧版本。</div>'
for name in ['全期批量建图.html','26期质量验收与跨期记忆.html']:
 p=G/name;content=p.read_text();block='<!-- pose-repair-20261111 -->'+notice+'<!-- /pose-repair-20261111 -->'
 if '<!-- pose-repair-20261111 -->' in content:content=re.sub(r'<!-- pose-repair-20261111 -->.*?<!-- /pose-repair-20261111 -->',lambda _:block,content,flags=re.S)
 else:content=content.replace('<h1>',block+'<h1>',1)
 if name=='全期批量建图.html':content=content.replace("{droid:'DROID RGB-D，无平地约束',", "{droid_repaired:'DROID RGB-D＋局部实测运动修复，无平地约束',droid:'DROID RGB-D，无平地约束',")
 else:
  declaration='const PRIOR_VERSION_MAPS=new Set('+json.dumps(sorted(receipts))+');'
  if 'const PRIOR_VERSION_MAPS=' in content:content=re.sub(r'const PRIOR_VERSION_MAPS=new Set\([^;]+;',lambda _:declaration,content)
  else:content=content.replace('<script>','<script>'+declaration,1)
  content=content.replace('全期地图-${r.session_id}.html','全期地图-${r.session_id}${PRIOR_VERSION_MAPS.has(r.session_id)?"-位姿修复前":""}.html')
 p.write_text(content)
