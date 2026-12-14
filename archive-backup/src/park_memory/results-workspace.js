/* A single entry point; each result keeps its original evidence and data scope. */
'use strict';
(() => {
 const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
 const mount=location.pathname.startsWith('/online/')?'/online':'';
 const online=path=>mount+path;
 const guide=name=>'/guide/'+encodeURIComponent(name);
 const views=[
  {id:'inspection',label:'本期巡检回看',scope:'第26期 · 新版DAM',note:'视频、地图、实体、器材组与底层数据；沿用当前回看界面。'},
  {id:'cumulative',label:'25期底库→26期更新',url:online('/cumulative-update.html'),scope:'实际记忆更新实验 · 复用已保存DAM输入',note:'从已有25期底库接入第26期，查看旧记录复用、新增、待核验、地图格子与真实SQLite写入。定位采用冻结离线坐标。'},
  {id:'summary',label:'成果总览与资料',scope:'所有已有结果的范围与来源',note:'按来源分别统计；统一入口不把不同版本的数据或数量混在一起。'},
  {id:'episodes',label:'26期归档与事件',url:online('/episode-history.html'),scope:'26期 · 历史DAAAM归档',note:'逐期源帧、累积覆盖、实体与事件。旧归档重建不代表26期都运行了新版DAM。'},
  {id:'campus',label:'园区总地图',url:guide('园区总地图.html'),scope:'历史对象合并 · 按录制期数着色',note:'仅保留有清晰目标图的有效对象；起点门厅作为一个整体设施。颜色表示独立录制期数，点击可查历史。'},
  {id:'evolution',label:'跨期实体与变化',url:guide('实体变化记忆.html'),scope:'历史全量库 · 身份候选与前后证据',note:'跨期候选、状态修订、变化线索和来源恢复。候选不计入已确认实物历史。'},
  {id:'layers',label:'记忆 L0–L3',url:guide('前四层记忆.html'),scope:'已有分层记忆快照',note:'来源、地图版本、状态和观测账本；这份分层快照不是当前DAM库的实时镜像。'},
  {id:'fusion',label:'共同几何与质量',url:guide('26期共同三维地图.html'),scope:'26期RGB-D联合融合与质量检查',note:'实际网格、轨迹与保留画面检查。定位通过比例和表面覆盖率均不等于独立测量精度。'},
  {id:'mechanism',label:'记忆与存储说明',url:online('/memory-mechanism.html'),scope:'当前实现说明',note:'SQLite、JSON字段、外部图片与网格、质量筛选、器材组和模型训练情况。'},
  {id:'pipeline',label:'技术流程图',url:online('/current-pipeline.html'),scope:'一条增量主线 · 已完成与未贯通分别标注',note:'从第一期底档开始，按顺序查看后续一期如何处理和更新；当前尚未完成26期连续累计。'},
  {id:'realtime',label:'实时计算入口',url:online('/realtime.html'),scope:'独立新运行 · 原始RGB-D接入',note:'打开仅查看状态；只有明确点击开始才启动新计算。当前输入来自已录制RGB-D，尚未连接机器人实时相机。'},
 ];
 const materials=[
  ['旧方法视频与实体接续','/online/','已有保存回放，保留历史ID接续与逐帧证据。'],
  ['全部历史实体与观测',guide('园区实体与事件记忆.html'),'全库检索与观测来源；数量为记录数量。'],
  ['单期复核样例',guide('安全对象复核样例.html'),'精选图像核对样例。'],
  ['配准检查',guide('26期统一坐标检查.html'),'历史配准证据与拒绝原因。'],
  ['两期共同坐标几何',guide('两期共同坐标几何.html'),'两期几何的历史检查。'],
  ['轨迹修复对比',guide('当前效果与轨迹修复.html'),'轨迹与几何版本对照。'],
  ['逐期地图与质量',guide('26期质量验收与跨期记忆.html'),'各期覆盖和质量检查。'],
  ['动态跟踪实验',guide('动态跟踪直观演示.html'),'已有动态实验，区别于已确认的园区变化。'],
  ['较早版本实现说明',guide('当前实现说明.html'),'历史阶段说明；当前实现以本工作台技术流程为准。'],
 ];
 const css=document.createElement('style');css.textContent=`
 .workspace-tabs{position:sticky;top:0;z-index:20;padding:10px 30px;background:#f6f9f7;display:flex;gap:7px;overflow-x:auto;flex-wrap:nowrap;scrollbar-width:thin}.workspace-tabs a{font-size:12px;white-space:nowrap;padding:8px 12px}.workspace-tabs a[aria-selected=true]{background:#087f83;color:white;border-color:#087f83}.workspace-head{display:flex;align-items:flex-start;justify-content:space-between;gap:18px;margin:0 0 15px}.workspace-head p{color:#607b6b;margin:7px 0;font-size:12px}.workspace-scope{font-size:11px;color:#256b51;background:#e8f2ed;border:1px solid #cce0d2;border-radius:5px;padding:4px 8px;display:inline-block}.workspace-external{font-size:12px;white-space:nowrap}.workspace-frame{display:block;width:100%;height:calc(100vh - 240px);min-height:660px;border:1px solid #dce6df;border-radius:12px;background:#fff}.workspace-loading{padding:20px;background:#fff;border-radius:10px;color:#607b6b;font-size:13px}.result-cards{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px;margin:18px 0}.result-card{background:#fff;border:1px solid #dce6df;border-radius:11px;padding:18px;min-width:0}.result-card strong{font-size:28px;color:#246c50;display:block}.result-card h3{font-size:15px}.result-card p{font-size:12px;color:#607b6b;margin:8px 0}.result-card button,.result-card a{font-size:12px}.result-materials{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:14px 0}.result-materials a{display:block;padding:15px;background:#fff;border:1px solid #dce6df;border-radius:9px;text-decoration:none}.result-materials strong{display:block;font-size:13px}.result-materials small{display:block;color:#607b6b;margin-top:7px}.workspace-boundaries{padding:14px 18px;border-left:3px solid #bd8a36;background:#fff6e6;font-size:12px;color:#775d32}.workspace-boundaries p{margin:5px 0}.workspace-source{overflow-wrap:anywhere;font:11px ui-monospace,monospace;color:#688271}.workspace-frame-error{color:#92552c}@media(max-width:1000px){.result-cards,.result-materials{grid-template-columns:repeat(2,minmax(0,1fr))}.workspace-tabs{padding:9px 16px}}@media(max-width:650px){.workspace-tabs{padding:8px 12px}.workspace-head{display:block}.workspace-head h1{font-size:21px}.workspace-external{display:inline-block;margin-top:8px}.result-cards,.result-materials{grid-template-columns:1fr}.workspace-frame{height:78vh;min-height:620px}.result-card{padding:15px}}
 `;document.head.appendChild(css);
 const nav=document.querySelector('body > nav'),inspection=document.getElementById('inspection-workspace'),workspace=document.getElementById('results-workspace');
 nav.className='workspace-tabs';nav.setAttribute('role','tablist');nav.setAttribute('aria-label','园区记忆全部成果');
 nav.innerHTML=views.map(v=>'<a role="tab" id="result-tab-'+v.id+'" aria-controls="'+(v.id==='inspection'?'inspection-workspace':'results-workspace')+'" aria-selected="false" href="#results='+v.id+'" data-result-view="'+v.id+'">'+v.label+'</a>').join('');
 document.querySelector('header strong').textContent='园区记忆 · 巡检与历史成果工作台';
 document.querySelector('header small').textContent='统一入口 · 各份数据保留来源与范围';
 const banner=document.createElement('div');banner.className='notice';banner.innerHTML='<strong>前25期底库接第26期的更新测试已完成。</strong> <a href="#results=cumulative" data-result-view="cumulative">查看旧实体复用、新增记录、地图增量和数据库写入 →</a>';inspection.prepend(banner);
 const frames=new Map();let active='inspection',summaryPromise=null;
 function metadata(v){return '<div class="workspace-head"><div><h1>'+esc(v.label)+'</h1><p>'+esc(v.note)+'</p><span class="workspace-scope">'+esc(v.scope)+'</span></div>'+(v.url?'<a class="workspace-external" target="_blank" rel="noopener" href="'+esc(v.url)+'">单独打开此结果 ↗</a>':'')+'</div>'}
 async function summary(host){
  host.innerHTML='<p class="workspace-loading">正在核对当前运行、历史数据库与总地图快照…</p>';
  try{
   if(!summaryPromise)summaryPromise=fetch(online('/api/results/summary'),{cache:'no-store'}).then(async r=>{const d=await r.json();if(!r.ok)throw Error(d.error||'读取失败');return d}).catch(e=>{summaryPromise=null;throw e});
   const data=await summaryPromise,n=data.native_dam,h=data.historical,m=data.total_map.counts||{},g=data.geometry;
   const number=v=>v==null?'未保存':Number(v).toLocaleString('zh-CN');
   const cards=[['新版 DAM · 第26期',number(n.processed_frames)+' 帧',number(n.usable_records)+' 条有效巡检记录；'+number(n.semantic_revisions)+' 条描述修订，'+number(n.groups)+' 个候选组。','inspection'],['26期完整历史归档',number(h.observations)+' 条观测',number(h.entities)+' 个实体记录；原始图片、时间、逐期地图及事件均可回查。','episodes'],['园区总地图',data.total_map.merge?number(data.total_map.merge.static_entities)+' 个合并设施':number(m.observations)+' 条安全观测',data.total_map.quality?'未纳入 '+number(data.total_map.quality.excluded_observations)+' 条来源（含待复核项）；完整入口按整体设施整合，清晰小目标可复核恢复。':data.total_map.merge?'由 '+number(data.total_map.merge.static_source_entities)+' 条设施记录合并；按独立录制期数着色，保留原图与来源。':'历史安全对象子集与26期共同几何。','campus'],['事后 RGB-D 几何修正',number(g.valid_frames)+' / '+number(g.total_frames)+' 帧','使用后续帧信息；'+number(g.missing_frames)+' 帧仍缺几何，不代表独立精度验收。','inspection'],['观测与变化分开保存',number(h.change_candidates)+' 条变化线索',number(h.ordinary_observations)+' 条普通观测片段；已确认物理变化仍为0。','evolution'],['定位与处理性能',n.source_fps==null?'未保存':Number(n.source_fps).toFixed(2)+' 帧/秒','原始在线地图定位通过 '+number(n.original_localized_frames)+' / '+number(n.processed_frames)+' 帧；该比例不是定位准确率。','pipeline']];
   host.innerHTML='<div class="result-cards">'+cards.map(([title,value,note,id])=>'<article class="result-card"><h3>'+esc(title)+'</h3><strong>'+esc(value)+'</strong><p>'+esc(note)+'</p><button data-result-view="'+id+'">查看结果 →</button></article>').join('')+'</div><div class="workspace-boundaries">'+data.boundaries.map(t=>'<p>'+esc(t)+'</p>').join('')+'</div><h2 style="margin-top:24px">其他已有成果与核验资料</h2><div class="result-materials">'+materials.map(([title,url,note],i)=>'<a href="'+esc(url)+'" data-result-material="'+i+'"><strong>'+esc(title)+' →</strong><small>'+esc(note)+'</small></a>').join('')+'</div><details><summary>统计来源与版本</summary><p class="workspace-source">新版运行 '+esc(n.run_id)+'；历史库 '+esc(h.database)+'；总图对象来源 '+esc(data.total_map.source_database)+'</p><p class="muted">此处为当前整期归档的统计，和巡检页截至播放时刻的计数不同。候选组是可重建索引；查看不启动模型推理或修改原始证据。</p><a target="_blank" rel="noopener" href="'+online('/api/results/summary')+'">查看统计 JSON ↗</a></details>';
   host._summary=data;
  }catch(e){host.innerHTML='<p class="workspace-loading workspace-frame-error">成果统计暂未读取：'+esc(e.message)+'。其他结果标签仍可直接打开。</p><button id="retry-results-summary">重新读取统计</button>';host.querySelector('button').onclick=()=>summary(host)}
 }
 function viewForUrl(url){
  if(url.origin!==location.origin)return null;
  if(url.pathname==='/'&&url.hash){const old={inspection:'inspection',online:'summary',overview:'campus',episodes:'episodes',evolution:'evolution',layers:'layers',fusion:'fusion',progress:'summary',mechanism:'mechanism'};return views.find(v=>v.id===old[url.hash.slice(1)])}
  return views.find(v=>v.url&&new URL(v.url,location.href).pathname===url.pathname)||((url.pathname.endsWith('/comparison.html'))?views[0]:null);
 }
 function embed(frame,v){
  try{
   const doc=frame.contentDocument;if(!doc?.body||doc.URL==='about:blank')return;
   doc.querySelectorAll('body > header,body > nav').forEach(el=>el.hidden=true);
   const style=doc.createElement('style');style.textContent='body>header,body>nav{display:none!important}body{margin:0!important}'+(v.id==='pipeline'?'':'body>main{max-width:none!important;margin-top:0!important}');if(v.id==='campus')style.textContent+='body>main>.heading{display:none!important}';doc.head.appendChild(style);
   if(!doc._workspaceLinks){doc.addEventListener('click',e=>{const a=e.target.closest('a');if(!a||e.defaultPrevented||e.ctrlKey||e.metaKey||e.shiftKey||e.altKey||e.button!==0)return;let u;try{u=new URL(a.href,doc.URL)}catch(_){return}const target=viewForUrl(u);if(!target)return;if(target.id===v.id&&u.pathname===new URL(doc.URL).pathname)return;e.preventDefault();show(target.id,true,target.id==='inspection'?null:u.href);if(target.id==='inspection'){const at=u.searchParams.get('time'),id=u.searchParams.get('entity');if(at!==null)window.COMPARISON_TEST?.seek(Number(at));if(id)window.COMPARISON_TEST?.selectEntity('new',id)}});doc._workspaceLinks=true}
   frame.dataset.loaded='true';frames.get(v.id)?.loading?.remove();
  }catch(_){frames.get(v.id)?.loading?.remove()}
 }
 function show(id,write=true,contextUrl=null){
  const v=views.find(v=>v.id===id)||views[0];active=v.id;
  nav.querySelectorAll('[data-result-view]').forEach(a=>{const on=a.dataset.resultView===active;a.setAttribute('aria-selected',String(on));a.tabIndex=on?0:-1});
  inspection.hidden=active!=='inspection';workspace.hidden=active==='inspection';
  if(active==='inspection'){window.COMPARISON_TEST?.resumeWorkspace();}else{window.COMPARISON_TEST?.suspendWorkspace();}
  for(const {panel,frame} of frames.values()){panel.hidden=true;try{frame?.contentDocument?.querySelectorAll('video,audio').forEach(media=>media.pause())}catch(_){}}
  if(active!=='inspection'){
   let entry=frames.get(active);
   if(!entry){const panel=document.createElement('section');panel.setAttribute('aria-labelledby','result-tab-'+active);panel.innerHTML=metadata(v);workspace.append(panel);entry={panel};frames.set(active,entry);
    if(active==='summary'){const host=document.createElement('div');host.id='results-summary';panel.append(host);summary(host)}else{const loading=document.createElement('p');loading.className='workspace-loading';loading.textContent='正在读取已有结果…';panel.append(loading);const frame=document.createElement('iframe');frame.className='workspace-frame';frame.title=v.label;frame.name='result-'+v.id;frame.addEventListener('load',()=>embed(frame,v));entry.frame=frame;entry.loading=loading;frame.src=contextUrl||v.url;panel.append(frame)}
   }else if(contextUrl&&entry.frame&&entry.frame.src!==contextUrl){entry.frame.src=contextUrl}
   entry.panel.hidden=false;
  }
  if(write){const u=new URL(location.href);u.hash='results='+active;window.history.pushState({result:active},'',u);}
 }
 function openMaterial(index,write=true){
  const item=materials[index];if(!item)return;if(active!=='summary')show('summary',write);
  const panel=frames.get('summary').panel;let block=panel.querySelector('#workspace-material');
  if(!block){block=document.createElement('section');block.id='workspace-material';block.style.marginTop='22px';block.innerHTML='<div class="workspace-head"><div><h2 id="material-heading"></h2><p id="material-note"></p><select id="material-select" aria-label="选择其他核验资料">'+materials.map(([title],i)=>'<option value="'+i+'">'+esc(title)+'</option>').join('')+'</select></div><a id="material-external" class="workspace-external" target="_blank" rel="noopener">单独打开 ↗</a></div><iframe class="workspace-frame" title="其他核验资料" name="result-material"></iframe>';panel.append(block);block.querySelector('select').onchange=e=>openMaterial(Number(e.target.value));const frame=block.querySelector('iframe');frame.onload=()=>embed(frame,{id:'material'});}
  block.hidden=false;block.querySelector('#material-heading').textContent=item[0];block.querySelector('#material-note').textContent=item[2];block.querySelector('#material-select').value=String(index);block.querySelector('#material-external').href=item[1];const frame=block.querySelector('iframe');const href=new URL(item[1],location.href).href;if(frame.src!==href)frame.src=href;
  if(write){const u=new URL(location.href);u.hash='results=summary&material='+index;window.history.pushState({result:'summary',material:index},'',u);block.scrollIntoView({block:'start',behavior:'smooth'})}
 }
 document.addEventListener('click',e=>{const material=e.target.closest('[data-result-material]');if(material&&!e.defaultPrevented&&!e.ctrlKey&&!e.metaKey){e.preventDefault();openMaterial(Number(material.dataset.resultMaterial));return}const a=e.target.closest('[data-result-view]');if(!a||e.defaultPrevented||e.ctrlKey||e.metaKey)return;e.preventDefault();show(a.dataset.resultView)});
 nav.addEventListener('keydown',e=>{const items=[...nav.querySelectorAll('a')],index=items.indexOf(document.activeElement);if(index<0)return;let next;if(e.key==='ArrowRight')next=(index+1)%items.length;if(e.key==='ArrowLeft')next=(index+items.length-1)%items.length;if(e.key==='Home')next=0;if(e.key==='End')next=items.length-1;if(next!==undefined){e.preventDefault();items[next].focus();show(items[next].dataset.resultView)}});
 const fromHash=()=>{const q=new URLSearchParams(location.hash.slice(1));show(q.get('results')||'inspection',false);if(active==='summary'&&q.has('material'))openMaterial(Number(q.get('material')),false);else{const block=frames.get('summary')?.panel.querySelector('#workspace-material');if(block)block.hidden=true}};
 window.addEventListener('hashchange',fromHash);window.addEventListener('popstate',fromHash);
 window.RESULTS_WORKSPACE={show,views,openMaterial,get active(){return active},get frames(){return [...frames.keys()]}};
 fromHash();
})();
