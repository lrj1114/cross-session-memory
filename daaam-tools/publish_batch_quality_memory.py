"""Publish new batch evidence without replacing the old three-session memory."""
from pathlib import Path
import json,shutil,html,base64,io,csv,textwrap
from PIL import Image
B=Path('/home/jialianzheng/daaam-runtime');R=B/'recovery-quality-20261110';G=B/'multi-session-20261031/technical-guide';web=R/'web';quality=json.loads((R/'quality/summary.json').read_text());memory=json.loads((R/'ltmem/manifest.json').read_text());jump=json.loads((R/'pose-jumps.json').read_text());summary=json.loads((B/'all-sessions-20261106/summary.json').read_text())
# Visual review is explicit: three context crops per session inspected, no object GT.
notes={
'20260813_152548':'白色设施被描述为冰箱，但裁剪不足以确认类别。',
'20260814_094002':'玻璃门与盆栽可见；部分框只覆盖局部叶片或门框。',
'20260814_152853':'柱子和盆栽大类可见；标牌裁剪混入立式设备。',
'20260817_093652':'人物遮挡盆栽；部分金属杆候选只显示局部。',
'20260817_152825':'白色设施局部被描述为桌子，证据不足；标牌与盆栽混在同一局部。',
'20260818_093717':'入口玻璃门可见；杆件候选只有门框局部。',
'20260818_151821':'盆栽及门框可见；杆件候选含大量背景。',
'20260818_164820':'标牌与人物重叠；把手裁剪只含局部。',
'20260819_093909':'标牌可见；门与盆栽候选视野较窄。另有明显位姿跳变。',
'20260819_151927':'多个杆件描述可能指门框碎片，不代表独立实物。',
'20260820_093735':'长椅描述对应局部设备/底座画面，图文证据不一致。',
'20260820_111857':'标牌、杆件局部可见，目标完整范围不足。',
'20260820_151939':'长椅描述的画面更像立式设备局部，需复核识别或投影。',
'20260821_093123':'标牌和盆栽大类可见；椅子候选只显示局部，无法确认。',
'20260821_151407':'标牌、盆栽可见；柱子候选裁剪偏向门区域。',
'20260824_093516':'柱子候选裁剪缺乏完整柱体；门与标牌大类可见。',
'20260824_151650':'标牌可见；多个杆件候选可能重复描述门框局部。',
'20260825_093309':'柱子、标牌、盆栽大类可见，但盆栽候选包含标牌背景。',
'20260827_093335':'标牌与盆栽可见；杆件候选主要是门框局部。',
'20260827_105939':'电视描述只对应设施局部，不能确认完整类别。',
'20260827_151638':'门、标牌可见；盆栽画面有模糊。另有位姿跳变。',
'20260831_151648':'标牌被裁小；盆栽和玻璃门背景可见。另有位姿跳变。',
'20260901_110012':'白色设施可能被误描述为柱子；杆件只含局部。另有位姿跳变。',
'20260902_093505':'同一帧标牌出现多个片段，不可按片段数当实物数。',
'20260911_151539':'标牌可见；盆栽裁剪偏小，完整目标范围未确认。',
'20260914_111154':'白色柱子描述的裁剪含过曝玻璃/门区，证据不充分。另有位姿跳变。'}
for r in quality['sessions']:
 r.update(semantic_sample_review={'samples':3,'status':'needs_review','note':notes[r['session_id']],'not_a_labelled_accuracy_benchmark':True},overall_quality_acceptance_passed=False)
(R/'quality/summary.json').write_text(json.dumps(quality,ensure_ascii=False,indent=2));(web/'批量质量验收.json').write_text(json.dumps({'quality':quality,'memory':memory,'pose_jumps':jump,'batch':{k:summary[k] for k in ['recordings','complete','failed']},'total_fused_frames':sum(r.get('map_frames',0) for r in summary['rows'])},ensure_ascii=False))
# Detailed original frames are separate, lazy-loaded JSON assets; no reconstruction used.
framekeys={}
for path in web.glob('批量记忆-*.json'):
 d=json.loads(path.read_text())
 for obs in d['observations']:
  key=obs['session_id']+'-'+str(obs['frame_index']);name='批量原帧-'+key+'.json';obs['full_frame_asset']=name
  if key not in framekeys:
   im=Image.open(obs['source_rgb']).convert('RGB');im.thumbnail((800,450));stream=io.BytesIO();im.save(stream,format='JPEG',quality=82);payload={'session_id':obs['session_id'],'frame_index':obs['frame_index'],'timestamp':obs['timestamp'],'source_rgb':obs['source_rgb'],'image':'data:image/jpeg;base64,'+base64.b64encode(stream.getvalue()).decode()};(web/name).write_text(json.dumps(payload,ensure_ascii=False));framekeys[key]=True
 path.write_text(json.dumps(d,ensure_ascii=False))
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>26期地图验收与LT-Mem证据</title><style>
body{font:17px/1.65 system-ui,sans-serif;background:#f4f7fb;color:#20364b;margin:0}main{max-width:1250px;margin:auto;padding:30px}h1{font-size:30px}h2{margin-top:30px}.card,article{background:white;border:1px solid #dae2eb;border-radius:12px;padding:22px;margin:16px 0}.note{background:#fff2d9;border-left:5px solid #c28b30;padding:16px}.stats{display:flex;gap:12px;flex-wrap:wrap}.stats b{background:#e6f2ef;padding:14px;border-radius:8px}table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:10px;border-bottom:1px solid #dbe1e9;text-align:left}a{color:#176ba3}input,select,button{font:inherit;padding:8px;max-width:100%;margin:5px}button{cursor:pointer}img{max-width:100%;max-height:440px;object-fit:contain}.evidence{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}pre{white-space:pre-wrap;font-size:13px}details{margin:12px 0}.fail{color:#9c4c16}.ok{color:#14736b}</style><main><p class="note"><b>2026-11-13补充：</b>此前检查主要衡量相邻帧内部一致性，不等于全程无漂移。8月19日、8月21日、8月31日已有重新融合的几何候选；全程精度、语义坐标与26期统一配准仍待验收。本页对象与地图链接保留原版本。<a href="当前效果与轨迹修复.html">查看最新修复结果与26期轨迹诊断</a></p>
<h1>26期：地图生成、质量检查与跨期记忆</h1><p>更新于2026-11-10。这里展示本轮DROID位姿地图；旧三期保存轨迹版本与23组候选仍单独保留。</p><div id="stats" class="stats">读取结果…</div>
<p class="note"><b>26期建图完成，不等于26期质量合格。</b>本轮完成输入与采样几何一致性检查；21期通过内部几何筛查，5期发现位姿跳变。语义抽样仍有局部裁剪、图文不一致和重复片段，因此没有把任何一期标为完整质量验收通过。跨期身份、真实移动和消失仍未确认。</p>
<section class="card"><h2>先看各期地图与问题</h2><p>投影差：把一帧的深度点投影到下一帧，和下一帧测量深度比较。单位为厘米，仅反映局部一致性，不是定位真值误差。每期均匀抽样64帧，另检查全程位姿速度。</p><details><summary>展开26期逐项检查与地图链接</summary><div style="overflow:auto"><table><thead><tr><th>录制／地图</th><th>帧数</th><th>有效深度</th><th>相邻投影差</th><th>几何筛查</th><th>语义抽样问题</th></tr></thead><tbody id="quality"></tbody></table></div></details><details><summary>展开5期位姿跳变的实际数值</summary><pre id="jumps"></pre></details></section>
<section class="card"><h2>LT-Mem：按日期看观测与候选历史</h2><p>原始对象观测全部归档；只有通过局部深度支持的静态样本进入本轮记忆更新。2组候选属于标牌和盆栽，可查看原始画面。不是器材数量统计，也不是全部物体已成功关联。</p><p class="note">本轮5次关联形成2组候选；与旧版本23组不能直接比较准确率。新地图坐标不同，先做图像与深度的局部背景对应，至少两组独立对应在目标附近吻合才允许匹配。25期全图刚性对齐未通过门槛，未强行合图。</p><label>截至录制 <select id="date"></select></label><label><input type="checkbox" id="linked" checked>仅看跨期候选</label><input id="search" placeholder="搜索英文描述或类别"><button id="filter">筛选</button><p id="count"></p><select id="entity" style="width:100%"></select><div id="detail"></div></section>
<p><a href="/guide/跨期实体记忆.html">旧三期记忆页面（旧版本23组）</a> · <a href="/guide/全期批量建图.html">全部地图入口</a> · <a href="/guide/26期修复与验收报告.md">详细报告与处理边界</a></p></main><script>
const $=id=>document.getElementById(id);let data,index;const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function refresh(){const cut=$('date').value,q=$('search').value.toLowerCase();const items=index.entities.filter(e=>e.sessions.some(s=>s<=cut)&&(!$('linked').checked||e.sessions.filter(s=>s<=cut).length>1)&&(!q||(e.description+' '+e.category).toLowerCase().includes(q)));$('count').textContent=`匹配${items.length}个候选；身份均未确认。未被重新看到，不代表消失。`;$('entity').innerHTML=items.map(e=>`<option value="${e.key}">${esc(e.category)} · ${e.sessions.filter(s=>s<=cut).join(' → ')} · ${esc(e.key)}</option>`).join('');if(items.length)show();else $('detail').textContent='该筛选范围没有记录。可取消“仅看跨期候选”查看单期证据。'}
async function show(){const key=$('entity').value,cut=$('date').value;if(!key)return;const d=await fetch('批量记忆-'+key+'.json').then(r=>r.json());if(key!==$('entity').value)return;const obs=d.observations.filter(o=>o.session_id<=cut);$('detail').innerHTML='<h3>候选历史 · 身份未确认</h3><div class="evidence">'+obs.map((o,i)=>{const ev=d.transitions.find(t=>t.source_id===o.id);return `<article><b>${esc(o.session_id)}</b><p>第${o.frame_index}帧 · ${new Date(o.timestamp*1000).toLocaleString('zh-CN',{timeZone:'Asia/Shanghai'})}</p><img src="${o.crop_data_url}" alt="原始RGB局部，包含背景"><p>这是原图局部，不是经确认的对象分割。</p><button data-frame="${i}">展开未裁剪的原始画面</button><div id="frame-${i}"></div><details><summary>模型原始描述</summary><p>${esc(o.description)}</p></details><p>记忆事件：${ev?.event?.event_type==='APPEAR'?'首次录入（不表示现实中新出现）':ev?.event?.event_type==='NONE'?'未确认位置变化':esc(ev?.event?.event_type||'保持未知')}</p><details><summary>关联与变化证据</summary><pre>${esc(JSON.stringify(ev,null,2))}</pre></details></article>`}).join('')+'</div>';$('detail').querySelectorAll('[data-frame]').forEach(b=>b.onclick=async()=>{const i=+b.dataset.frame;const f=await fetch(obs[i].full_frame_asset).then(r=>r.json());const img=document.createElement('img');img.src=f.image;img.alt='未裁剪的原始RGB';$('frame-'+i).replaceChildren(img);b.disabled=true;});}
(async()=>{[data,index]=await Promise.all([fetch('批量质量验收.json').then(r=>r.json()),fetch('批量记忆索引.json').then(r=>r.json())]);const m=index.manifest;$('stats').innerHTML=`<b>26期已生成地图 · ${data.total_fused_frames.toLocaleString()}帧</b><b>${m.source_object_observations.toLocaleString()}条源对象观测</b><b>${m.depth_supported_static_observations_processed.toLocaleString()}条静态样本进入记忆</b><b>${m.multi_session_candidate_tracks}组跨期候选 · 0组确认</b>`;$('quality').innerHTML=data.quality.sessions.map(r=>`<tr><td><a href="/guide/全期地图-${r.session_id}.html" target="_blank" rel="noopener">${r.session_id}</a></td><td>${r.frames}</td><td>${(r.sampled_depth_valid_fraction_median*100).toFixed(1)}%</td><td>${(r.adjacent_projection_median_m*100).toFixed(2)}</td><td class="${r.geometry_consistency_screen_passed?'ok':'fail'}">${r.geometry_consistency_screen_passed?'内部筛查通过，待独立验收':'发现位姿跳变，需修复'}</td><td>${esc(r.semantic_sample_review.note)}</td></tr>`).join('');$('jumps').textContent=JSON.stringify(data.pose_jumps,null,2);$('date').innerHTML=m.sessions.map(s=>`<option>${s}</option>`).join('');$('date').value=m.sessions.at(-1);refresh();})().catch(e=>$('stats').textContent='读取失败：'+e.message);$('date').onchange=refresh;$('linked').onchange=refresh;$('filter').onclick=refresh;$('entity').onchange=show;
</script></html>'''
page=page.replace('本轮5次关联形成2组候选',f"本轮{memory['association_proposals']}次关联形成{memory['multi_session_candidate_tracks']}组候选")
page=page.replace('let data,index;', 'let data,index;let viewGeneration=0;').replace("async function show(){const key=","async function show(){const generation=++viewGeneration;const key=").replace("if(key!==$('entity').value)return;","if(generation!==viewGeneration||key!==$('entity').value||cut!==$('date').value)return;").replace("const img=document.createElement('img');img.src=f.image;","if(generation!==viewGeneration)return;const img=document.createElement('img');img.src=f.image;")
initial=json.dumps([json.loads((web/'批量质量验收.json').read_text()),json.loads((web/'批量记忆索引.json').read_text())],ensure_ascii=False).replace('<',r'\u003c')
page=page.replace('<script>','<script>const INITIAL_BATCH_DATA='+initial+';')
page=page.replace("Promise.all([fetch('批量质量验收.json').then(r=>r.json()),fetch('批量记忆索引.json').then(r=>r.json())])",'Promise.resolve(INITIAL_BATCH_DATA)')
(web/'26期质量验收与跨期记忆.html').write_text(page)
for p in web.iterdir():
 target=G/p.name
 if target.is_symlink() and target.resolve()==p.resolve():continue
 if target.exists():raise FileExistsError('Refusing to overwrite unrelated guide file: '+str(target))
 target.symlink_to(p.resolve())
# CSV is convenient for reviewing thresholds without browser formatting.
with (R/'quality/summary.csv').open('w',newline='') as f:
 keys=['session_id','frames','input_integrity_passed','full_mapping_exit_and_counts_passed','sampled_depth_valid_fraction_median','adjacent_projection_median_m','half_second_projection_median_m','speed_max_mps','geometry_consistency_screen_passed','objects','depth_supported_memory_candidates','overall_quality_acceptance_passed'];w=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');w.writeheader();w.writerows(quality['sessions'])
print(json.dumps({'published_entities':len(list(web.glob('批量记忆-*.json'))),'original_frames':len(framekeys),'url':'http://127.0.0.1:8766/guide/26期质量验收与跨期记忆.html'},ensure_ascii=False),flush=True)
