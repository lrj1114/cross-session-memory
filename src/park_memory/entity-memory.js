/* Shared, read-only entity memory view for current DAM and historical episodes. */
'use strict';
window.EntityMemory = (() => {
 const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
 const mount = location.pathname.startsWith('/online/') ? '/online' : '';
 const href = s => s && s.startsWith('/') ? mount+s : '';
 const stamp = n => n == null ? '未保存' : new Date(n*1000).toLocaleString('zh-CN', {timeZone:'Asia/Shanghai',hour12:false});
 const cache = new Map(), pending = new Map(), tabs = new Map();
 const styles = document.createElement('style');
 styles.textContent = '.entity-memory{margin:14px 0;padding:12px;border:1px solid #b6d1c6;border-radius:8px;background:#f4f9f5;color:#345c4e}.entity-memory p{margin:6px 0;font-size:12px}.entity-memory h4{font-size:14px;margin:0}.entity-memory .memory-tabs{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0}.entity-memory button{font-size:12px}.memory-counts{font-weight:600}.memory-candidates{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.memory-card{padding:10px;background:white;border:1px solid #d7e3dc;border-radius:7px;min-width:0}.memory-card img{width:100%;height:auto;max-height:230px;object-fit:contain;display:block;background:#eaf0eb;margin-top:8px}.memory-card small{display:block;overflow-wrap:anywhere;font-size:11px}.memory-card details{font-size:11px}.memory-event{border-left:3px solid #91b1a5;padding:8px 10px;margin:10px 0;background:white}.memory-event time{font-size:11px;display:block}.memory-event p{margin:4px 0}.memory-status{padding:7px 9px;background:#fff4dd;color:#805d24;border-radius:5px}.memory-link{display:inline-block;margin:7px 12px 3px 0;font-size:12px}.memory-empty{padding:10px 0;color:#647d6e}@media(max-width:750px){.memory-candidates{grid-template-columns:1fr}}';
 document.head.appendChild(styles);
 function card(o, candidate=false, link=null, source=false) {
  const detail = link ? '<details><summary>关联依据与限制</summary><p>文字相似度 '+(link.text_similarity==null?'未计算':Number(link.text_similarity).toFixed(3))+'；图像相似度 '+(link.image_cosine==null?'未计算':Number(link.image_cosine).toFixed(3))+'；近似共同坐标距离 '+(link.distance_m==null?'未知':Number(link.distance_m).toFixed(2)+' m')+'。这些值不是身份准确率。</p><p>'+esc(link.reason)+'</p><small>关联记录 '+esc(link.id)+'</small></details>' : '';
  return '<article class="memory-card" data-memory-observation="'+esc(o.id)+'"><strong>第 '+esc(o.episode_number)+' 期 · '+esc(o.session_id)+'</strong><small>'+esc(stamp(o.first))+' — '+esc(stamp(o.last))+'</small><small>归档记录 #'+esc(o.entity_id.slice(-8))+(candidate?' · 同一实物尚未确认':source?' · 本期同源记录':' · 已确认身份关联')+'</small><a target="_blank" rel="noopener" href="'+esc(href(o.image_url))+'"><img loading="lazy" src="'+esc(href(o.image_url))+'" alt="第 '+esc(o.episode_number)+' 期归档代表原图；未补造目标框"></a><details><summary>该期原始描述与来源</summary><p>'+esc(o.description)+'</p><small>'+esc(o.source_id)+'</small><small>代表源帧 '+esc(o.representative_frame)+'；历史档案没有保存此帧的完整目标框。</small></details>'+detail+'<a class="memory-link" target="_blank" rel="noopener" href="'+esc(href(o.archive_url))+'">打开该期记录及事件 ↗</a></article>';
 }
 function render(host, data, tab='history', limit=12) {
  host.classList.add('entity-memory');
  const c=data.counts||{}, candidates=data.unverified_candidates||[],group=data.archive_group_candidates||[],events=data.events||[];
  const bridge=data.source_bridge,changes=events.filter(e=>e.kind==='change_candidate'),operations=events.filter(e=>e.kind==='memory_operation'),sightings=events.filter(e=>e.kind==='observation_episode');
  const overview='<h4>跨期实体记忆</h4><p class="memory-counts">已确认关联的其他期数 '+(c.confirmed_cross_episode_sessions||0)+' · 待核验候选 '+candidates.length+' 条 / '+(c.candidate_sessions||0)+' 期</p>'+
   '<p class="memory-status">'+esc(bridge?.reason||'当前为历史归档记录；跨期实物身份以明确确认依据为准。')+'</p>'+
   '<p>'+(c.confirmed_cross_episode_sessions?'下方列出已确认关联的历史记录。':'当前尚无已确认的跨期身份；不能据此断定它只在本期出现。')+'</p>'+
   '<div class="memory-tabs"><button data-memory-tab="history"'+(tab==='history'?' class="primary"':'')+'>跨期记录与候选（'+candidates.length+'）</button><button data-memory-tab="events"'+(tab==='events'?' class="primary"':'')+'>变化线索（'+changes.length+'）</button><button data-memory-tab="writes"'+(tab==='writes'?' class="primary"':'')+'>记忆写入（'+(operations.length?'1组':'0')+'）</button>'+(sightings.length?'<button data-memory-tab="observations"'+(tab==='observations'?' class="primary"':'')+'>普通观测摘要（'+sightings.length+'）</button>':'')+'</div>';
  let body;
  if(tab==='events'||tab==='observations'||tab==='writes') {
   const eventCard=e=>'<article class="memory-event" data-memory-event="'+esc(e.id)+'"><strong>'+esc(e.label)+'</strong><time>源画面 '+esc(stamp(e.start))+(e.end!==e.start?' — '+esc(stamp(e.end)):'')+'</time>'+(e.available_at!=null?'<time>描述在回看轴上可用 '+esc(stamp(e.available_at))+'</time>':'')+(e.model_completed_wall_at!=null?'<time>重跑实际模型完成 '+esc(stamp(e.model_completed_wall_at))+'</time>':'')+'<small>'+(e.origin==='current_dam_run'?'本次 DAM 运行':'历史归档来源')+'</small>'+(e.image_url?'<a target="_blank" rel="noopener" href="'+esc(href(e.image_url))+'">查看对应原图 ↗</a>':'')+'</article>';
   if(tab==='writes'){
    body=operations.length?'<article class="memory-event memory-write-group"><strong>本条记录的建档与描述补全</strong><p>这是一组处理记录，包含 '+operations.length+' 个后台步骤；同一段画面会经历建档、跟踪和描述补全，不代表发生了 '+operations.length+' 次巡检或实体变化。</p><details class="memory-write-steps"><summary>展开 '+operations.length+' 条处理步骤与各自来源</summary>'+operations.map(eventCard).join('')+'</details></article>':'<p class="memory-empty">此条没有可读取的写入处理记录。</p>';
   }else if(tab==='events'){
    body='<p>变化线索需要说明实体前后发生了什么变化，并给出对应证据。</p>'+(changes.length?changes.map(e=>eventCard(e)+'<p>'+esc(e.reason||'存在待核实差异。')+'</p>').join(''):'<p class="memory-empty">这条记录尚无已保存的变化线索。看见标志牌、建立记录和补全描述，均未据此判断实体发生变化。</p>');
   }else{
    body='<p>以下只表示画面中看见了相关目标，没有识别出具体动作或变化。</p>'+sightings.map(e=>'<article class="memory-event"><strong>普通观测摘要</strong><time>'+esc(stamp(e.start))+'</time></article>').join('');
   }
   if(data.episode_events_url)body+='<a class="memory-link" target="_blank" rel="noopener" href="'+esc(href(data.episode_events_url))+'">查看本期变化线索与普通观测 ↗</a>';
  } else {
   body=(data.anchor?'<details class="memory-source"><summary>本期同源归档证据 · #'+esc(data.anchor.entity_id.slice(-8))+'</summary><div class="memory-candidates">'+card(data.anchor,false,null,true)+'</div></details>':'')+
    '<div class="memory-candidates">'+(data.confirmed_history||[]).filter(o=>o.id!==data.anchor?.id).map(o=>card(o)).join('')+'</div>';
   if(group.length)body+='<details><summary>历史库中暂归一组、尚未确认身份的记录（'+group.length+'）</summary><div class="memory-candidates">'+group.slice(0,limit).map(o=>card(o,true)).join('')+'</div></details>';
   body+='<h4 style="margin-top:14px">待核验跨期候选</h4><p>逐条对照原图；候选尚未计入该实体的确认历史或事件。没有候选框时保留原图，不用投影点替代准确目标框。</p>'+
    (candidates.length?'<div class="memory-candidates">'+candidates.slice(0,limit).map(row=>card(row.observation,true,row.link)).join('')+'</div>':'<p class="memory-empty">当前没有可列出的直接跨期关联候选。</p>')+
    (candidates.length>limit?'<button data-memory-more="true">显示更多候选（还有 '+(candidates.length-limit)+' 条）</button>':'');
  }
  host.innerHTML=overview+body+'<p style="font-size:11px;color:#6f8577">'+esc(data.note||'候选关联不等于同一实物。')+'</p>';
  host.onclick=e=>{const b=e.target.closest('button');if(!b)return;if(b.dataset.memoryTab){e.stopPropagation();if(host._memoryEndpoint)tabs.set(host._memoryEndpoint,b.dataset.memoryTab);render(host,data,b.dataset.memoryTab,limit)}if(b.dataset.memoryMore){e.stopPropagation();render(host,data,tab,limit+12)}};
  host._memoryData=data;
 }
 async function load(host, endpoint, preferredTab='history') {
  if(!host)return;
  host._memoryEndpoint=endpoint;
  preferredTab=tabs.get(endpoint)||preferredTab;
  if(cache.has(endpoint)){render(host,cache.get(endpoint),preferredTab);return}
  host.innerHTML='<p>正在读取跨期实体与事件记忆…</p>';
  try {
   if(!pending.has(endpoint))pending.set(endpoint,fetch(href(endpoint),{cache:'no-store'}).then(async r=>{const d=await r.json();if(!r.ok)throw Error(d.error||'读取失败');cache.set(endpoint,d);return d}).finally(()=>pending.delete(endpoint)));
   const data=await pending.get(endpoint);
   if(host.isConnected)render(host,data,preferredTab);
  } catch(e) {if(host.isConnected)host.innerHTML='<p>跨期记忆暂时无法读取：'+esc(e.message)+'</p>'}
 }
 function loadStorage(host, endpoint) {
  if(!host)return;
  host.innerHTML='<details class="raw-storage"><summary>底层存储数据 · 实体 / 地图 / 事件</summary><div class="raw-storage-body"><p>展开后按需读取 SQLite 原始行。</p></div></details>';
  const details=host.querySelector('details'),body=host.querySelector('.raw-storage-body');
  let loaded=false,rawRows=[];
  async function page(offset=0){
   try{
    const response=await fetch(href(endpoint)+'?offset='+offset+'&limit=20',{cache:'no-store'}),data=await response.json();
    if(!response.ok)throw Error(data.error||'读取失败');
    if(!host.isConnected)return;
    rawRows=offset?[...rawRows,...data.raw_observations]:data.raw_observations;
    const block=(title,value,open=false)=>'<details'+(open?' open':'')+'><summary>'+esc(title)+'</summary><pre class="storage-json">'+esc(JSON.stringify(value,null,2))+'</pre></details>';
    body.innerHTML='<p><strong>实际存储：SQLite 数据库</strong>；data / payload 列保存 JSON 文本。图片及大型网格另存为文件，JSON 导出供网页读取。</p><p class="eid">'+esc(data.source_database)+'</p><p>以下是数据库原始值；读出不改写实体或确认事件。坐标单位为米，时间戳为 Unix 秒。</p>'+block('实体行 · online_entities.data',data.raw_entity,true)+block('地图坐标、附近已存格子与几何版本',data.map_storage)+block('事件行 · online_events（'+data.raw_events.length+'）',data.raw_events)+block('描述修订 · online_semantic_revisions（'+data.raw_semantic_revisions.length+'）',data.raw_semantic_revisions)+block('所属候选组与持久化位置',{database:data.group_database,groups:data.entity_groups})+block('逐帧原始观测 · 已加载 '+rawRows.length+' / '+data.observations_total,rawRows)+(data.next_offset!==null?'<button data-storage-next="'+data.next_offset+'">继续读取 20 条原始观测</button>':'')+block('字段中文说明',data.field_notes)+block('实际表结构',data.schema)+'<p><a target="_blank" rel="noopener" href="'+esc(href(endpoint))+'">打开原始 JSON 接口 ↗</a></p>';
    body.querySelector('[data-storage-next]')?.addEventListener('click',e=>page(Number(e.currentTarget.dataset.storageNext)));
    host._storageData=data;loaded=true;
   }catch(e){body.textContent='底层数据读取失败：'+e.message;loaded=false;}
  }
  details.addEventListener('toggle',()=>{if(details.open&&!loaded){loaded=true;page()}});
 }
 const rawStyle=document.createElement('style');rawStyle.textContent='.raw-storage{margin:14px 0;border:1px solid #b6d1c6;border-radius:8px;padding:12px}.raw-storage summary{cursor:pointer;font-weight:600}.raw-storage .storage-json{max-height:340px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;background:#f1f5f3;padding:10px;font-size:11px}.raw-storage details{margin:9px 0}.raw-storage p{font-size:12px;overflow-wrap:anywhere}';document.head.appendChild(rawStyle);
 return {load,render,loadStorage};
})();
