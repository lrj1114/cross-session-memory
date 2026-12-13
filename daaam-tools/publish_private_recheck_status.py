"""Finite read-only publisher for one recheck job; exits after final state."""
from pathlib import Path
import json,time,shutil,sys,traceback
B=Path('/home/jialianzheng');P=B/'daaam-runtime/private-recheck-20261106';run=Path(json.loads((P/'current-run.json').read_text())['run_dir']);G=B/'daaam-runtime/multi-session-20261031/technical-guide';jsonfile=G/'正常录制重跑状态.json'
html='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>正常录制完整建图重跑</title><style>body{max-width:1200px;margin:28px auto;padding:0 20px;font:17px/1.8 system-ui;color:#20354a;background:#f5f8fb}section{background:white;padding:22px;border:1px solid #dce4ed;border-radius:10px;margin:18px 0}a{color:#1764ac}pre{white-space:pre-wrap;overflow-wrap:anywhere}.warn{background:#fff3de;padding:14px}iframe{width:100%;height:760px;border:1px solid #dce4ed}img{max-width:100%}table{width:100%;border-collapse:collapse}td{padding:10px;border-bottom:1px solid #ddd}</style><h1>9月11日正常轨迹录制：完整建图重跑</h1><p>本次重跑已下载的6,223帧完整录制；不是新下载的第四个日期。先检查输入，再运行分割、跟踪、几何融合和DAM描述。</p><p class="warn">使用一张4090，但服务器上有其他用户的GPU上下文，不称独占单卡性能测试。输入轨迹未出现严重发散，不等于地图绝对精度通过。区域聚类、特征重算和跨期匹配不在本次计时内。</p><section><h2 id="stage">读取状态…</h2><p id="progress"></p><p id="preflight"></p><p id="updated"></p><details><summary>完整实测数据与限制</summary><pre id="raw"></pre></details></section><section><h2>实际输入画面抽样</h2><img src="正常录制重跑输入.png" alt="该期全段12张原始RGB画面抽样"></section><section id="result" hidden><h2>本轮地图</h2><p><a href="正常录制重跑地图.html" target="_blank" rel="noopener">打开本轮新地图 →</a> · <a href="组会功能演示总览.html">原有结果总览 →</a></p><p>地图来自本轮实际融合结果；仍有缺面、估计位姿误差和未核验对象描述。不会覆盖原三期地图或索引。</p></section><script>
async function refresh(){try{const r=await fetch('正常录制重跑状态.json?now='+Date.now());if(!r.ok)throw Error(r.status);const d=await r.json();const names={input_preflight:'检查输入',mapping:'建图运行中',map_validation:'建图已结束，正在核对输出',complete:'本轮运行结束：查看实测结果',failed:'本轮运行失败，原因见下方记录'};document.getElementById('stage').textContent=names[d.status.stage]||d.status.stage;const p=d.progress;document.getElementById('progress').textContent=p?'已处理 '+p.processed_frames+' / '+p.total_frames+' 帧；运行中的前端进度速度 '+p.stream_fps.toFixed(2)+' FPS（非最终完整主链速度）。':'等待首批帧处理；初始化时间也会单独记录。';const a=d.preflight;document.getElementById('preflight').textContent=a?'输入检查：RGB／深度文件齐全，时间递增、位姿有限；抽样可用深度像素比例中位数 '+(100*a.usable_depth_fraction_median).toFixed(1)+'%。':'';document.getElementById('updated').textContent='状态更新时间：'+d.published_at;document.getElementById('raw').textContent=JSON.stringify(d.result||d.status,null,2);document.getElementById('result').hidden=!d.viewer_ready;if(d.result){const x=d.result;document.getElementById('progress').textContent='前端／几何输入计数：'+x.input_frames+' / '+x.native_fused_inputs+'；主链 '+(x.main_loop_fps||0).toFixed(2)+' FPS；含模型初始化的建图进程总耗时 '+(x.mapping_process_wall_s_including_model_initialization/60).toFixed(2)+' 分钟。'}}catch(e){document.getElementById('stage').textContent='暂时无法读取状态：'+e.message}}refresh();setInterval(refresh,10000);
</script></html>'''
(G/'正常录制重跑.html').write_text(html)
from datetime import datetime
from zoneinfo import ZoneInfo
for _ in range(720):
 try:
  status=json.loads((run/'status.json').read_text());data={'status':status,'progress':json.loads((run/'map/progress.json').read_text()) if (run/'map/progress.json').exists() else None,'preflight':json.loads((run/'input-preflight.json').read_text()) if (run/'input-preflight.json').exists() else None,'result':json.loads((run/'result.json').read_text()) if (run/'result.json').exists() else None,'viewer_ready':False,'published_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}
  if (run/'input-contact.png').exists() and not (G/'正常录制重跑输入.png').exists():shutil.copy2(run/'input-contact.png',G/'正常录制重跑输入.png')
  if status['stage']=='complete':
   source=run/'map/map-viewer.html';content=source.read_text().replace('Camera VO','估计相机轨迹（保存轨迹换算）').replace('RGB mesh vertices','RGB几何表面采样').replace('Objects: hover for descriptions','对象候选：悬停看描述')
   (G/'正常录制重跑地图.html').write_text(content);data['viewer_ready']=True
  temp=jsonfile.with_suffix('.tmp');temp.write_text(json.dumps(data,ensure_ascii=False,indent=2));temp.replace(jsonfile)
  if status['stage'] in ['complete','failed']:break
 except (FileNotFoundError,json.JSONDecodeError):pass
 time.sleep(10)
else:raise RuntimeError('Publisher reached bounded 2h time limit')
