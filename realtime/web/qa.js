'use strict';

const $ = id => document.getElementById(id);
function make(parent, tag, text, cls='') {
  const el = document.createElement(tag);
  el.textContent = text;
  el.className = cls;
  parent.append(el);
  return el;
}
function button(parent, label, click, cls='') {
  const b = make(parent, 'button', label, cls);
  b.type = 'button';
  b.onclick = click;
  return b;
}

const icons = {
  calendar:'M4 5h16q1 0 1 1v14H3V6q0-1 1-1M3 10h18M7 3v4m10-4v4',
  map:'m3 6 6-3 6 3 6-3v15l-6 3-6-3-6 3ZM9 3v15m6-12v15',
  cube:'m12 2 9 5v10l-9 5-9-5V7ZM3 7l9 5 9-5m-9 5v10M7.5 4.5l9 5',
  layers:'m2 7 10-5 10 5-10 5Zm0 5 10 5 10-5M2 17l10 5 10-5',
  external:'M6 18 18 6M7 6h11v11',
  down:'m6 9 6 6 6-6',
  plus:'M5 12h14M12 5v14',
  minus:'M5 12h14',
  focus:'M3 9V4h5m8 0h5v5m0 6v5h-5m-8 0H3v-5M16 12a4 4 0 1 0-8 0 4 4 0 1 0 8 0',
  search:'M17 10a7 7 0 1 0-14 0 7 7 0 0 0 14 0m-2 5 6 6',
  close:'M6 6l12 12M6 18 18 6',
  bulb:'M9 21h6m-6-4c0-3-4-3.5-4-8a7 7 0 0 1 14 0c0 4.5-4 5-4 8ZM12 17v-5l-2-2m2 2 2-2',
  history:'M3 4v6h6M3 10a9 9 0 1 1 1.5 7M12 7v5l3 2',
  checklist:'M8 5H4v16h16V5h-4M8 3h8v4H8Zm0 11 3 3 5-6',
  image:'M3 4h18v16H3ZM3 17l6-6 5 5 3-3 4 4m-4-9a1.5 1.5 0 1 0-3 0 1.5 1.5 0 1 0 3 0',
  pin:'M20 10c0 5-8 12-8 12S4 15 4 10a8 8 0 1 1 16 0ZM15 10a3 3 0 1 0-6 0 3 3 0 1 0 6 0',
  send:'m3 10 18-7-7 18-3-8ZM11 13 21 3',
  chat:'M4 4h16v13H9l-5 4ZM8 9h8m-8 4h5',
  arrow:'M4 12h16m-7-7 7 7-7 7',
};
function icon(el, name) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg','svg');
  svg.setAttribute('viewBox','0 0 24 24');
  svg.setAttribute('aria-hidden','true');
  svg.classList.add('icon');
  const line = document.createElementNS(svg.namespaceURI,'path');
  line.setAttribute('d', icons[name]);
  svg.append(line);
  el.prepend(svg);
}
document.querySelectorAll('[data-icon]').forEach(el => icon(el,el.dataset.icon));

let data, map, details, target, focused, newest, editing;
let picking = false, pending = false, threadNo = 0, photoNo = 0, photo = '', scope = {};
let tab = 'events', date = '', events = [], observations = [];
const byId = new Map(), entities = new Map(), sessions = new Map();
const park = {id:'park', name:'全园', code:''};
const isObject = row => row?.kind === 'Observation';
const isEvent = row => row?.kind === 'Episode';
const isExploration = row => isEvent(row) && row.class_name === 'new_area' && !!row.area_id;
const newer = (a,b) => b.start_s-a.start_s;
const unique = rows => [...new Map(rows.map(o=>[o.entity_id,o])).values()];
const locationName = row => (byId.get(row.place_id)?.name || '区域未定')+(row.adjacent?'旁':'');
const stamp = row => '第 ' + row.seq_no + ' 次巡逻 · ' + (row.date ? row.date+' '+row.time : '时间未记录');
const visible = row => !date || row.date === date;
const related = (e,o) => e.links.find(l => l.entity_id===o.entity_id);

async function api(endpoint, input) {
  const res = await fetch('/api/qa/'+endpoint, input ? {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(input)
  } : {cache:'no-store'});
  const val = await res.json();
  if (!res.ok) throw Error(val.error || '服务不可用');
  return val;
}
const safe = fn => async () => {
  try { await fn(); } catch (e) { $('status').textContent = e.message; }
};

const workspace = document.querySelector('main');
function chatOpen() {
  return workspace.classList.contains('chat-open');
}
function showingMap() {
  return workspace.classList.contains('map-focus');
}
function updateChatToggle() {
  const toggle = $('resize-chat');
  // As the map comes into view, keep the entire message scroller above
  // the sticky composer, including the selected evidence and its controls.
  const hidden = workspace.scrollHeight - workspace.clientHeight - workspace.scrollTop;
  workspace.classList.toggle('map-focus',chatOpen() && hidden > 2);
  $('chat').style.marginBottom = showingMap() ? hidden+'px' : '';
  const label = showingMap() ? '返回对话' : chatOpen() ? '收起对话' : '展开对话';
  if (toggle.title === label) return;
  toggle.setAttribute('aria-expanded',chatOpen());
  toggle.setAttribute('aria-label',label);
  toggle.title = label;
  toggle.querySelector('span').textContent = label;
}
function expandChat(open) {
  workspace.classList.toggle('chat-open',open);
  workspace.scrollTop = open ? workspace.scrollHeight : 0;
  updateChatToggle();
}
workspace.addEventListener('scroll',updateChatToggle);
window.addEventListener('resize',()=>{
  if (chatOpen() && !picking && !showingMap()) expandChat(true);
  else updateChatToggle();
});
$('question').addEventListener('focus',()=>{ if (showingMap()) expandChat(true); });
$('resize-chat').onclick = () => {
  const open = !chatOpen() || showingMap();
  const scroll = $('scroll');
  const atEnd = scroll.scrollHeight-scroll.clientHeight-scroll.scrollTop < 2;
  const last = $('thread').lastElementChild;
  const readingLast = last && last.getBoundingClientRect().top < scroll.getBoundingClientRect().bottom;
  if (picking) pickMode(false);
  expandChat(open);
  if (last && (atEnd || (!open && readingLast))) showTurn(last);
};

function pickMode(on) {
  if (picking===on) return;
  if (chatOpen()) {
    workspace.scrollTop = on ? 0 : workspace.scrollHeight;
    updateChatToggle();
  }
  picking = on;
  $('picking').hidden = !on;
  $('pick').setAttribute('aria-pressed',on);
  $('map').classList.toggle('picking',on);
}
function attachTarget(row, session) {
  if (pending) return;
  const item = row===park ? null : isEvent(row) ? byId.get(row.place_id) : row;
  if (!item && !session) return;
  scope = item ? (isObject(item) ? {entity_id:item.entity_id} : {place_id:item.id}) : {};
  if (session) scope.session_id = session.session_id;
  updateInput();
  pickMode(false);
  $('question').focus({preventScroll:true});
}
function targetLabel(input) {
  const row = byId.get(input.place_id) || entities.get(input.entity_id);
  const session = sessions.get(input.session_id);
  const label = row ? row.code + ' ' + row.name : '';
  return [label, session && '第 '+session.seq_no+' 期 '+session.date].filter(Boolean).join(' · ');
}
function updateInput() {
  $('scope').hidden = !Object.keys(scope).length;
  $('scope').querySelector('span').textContent = targetLabel(scope);
  $('photo').hidden = !photo;
  $('attachments').hidden = !photo && $('scope').hidden;
  $('question').placeholder = photo ? '想查找图中哪些物体或事件？' :
    scope.entity_id ? '这个物体关联哪些事件？' :
    scope.place_id ? '这里发生过什么事件？' : '向 G1 提问，按回车发送…';
  prompts();
}
function clearPhoto() {
  photoNo++;
  photo = '';
  $('upload').value = '';
  $('photo').querySelector('img').removeAttribute('src');
  updateInput();
}
function clearScope() {
  scope = {};
  updateInput();
  const url = new URL(location.href);
  for (const key of ['place_id','entity_id','session_id']) url.searchParams.delete(key);
  history.replaceState(null,'',url);
}

function selectTarget(row, {center=false, record=null, day='', section='events'}={}) {
  target = row;
  focused = record;
  date = day;
  tab = section;
  if (row === park) {
    events = data.events;
    observations = data.observations;
  } else if (isObject(row)) {
    events = data.events.filter(e=>related(e,row));
    observations = data.observations.filter(o=>o.entity_id===row.entity_id);
  } else if (isExploration(row)) {
    events = data.events.filter(e=>e.area_id===row.area_id);
    observations = [];
  } else {
    const place = isEvent(row) ? row.place_id : row.id;
    events = data.events.filter(e=>e.place_id===place);
    observations = data.observations.filter(o=>o.place_id===place);
  }
  if (map.eventSession) events = events.filter(e=>e.session_id===map.eventSession);
  map.show(target,focused,center);
  summary();
  records();
}

function choose(row, center=false) {
  if (isEvent(row)) locate(row);
  else {
    selectTarget(row,{center});
    markProof(row);
  }
  if (picking) attachTarget(row);
}

function shownObjects() {
  if (date || isObject(target) || !data.current_objects) return observations.filter(visible);
  if (target===park) return map.objects;
  if (isExploration(target)) return [];
  return map.objects.filter(o=>o.place_id===(isEvent(target) ? target.place_id : target.id));
}

function summary() {
  const box = $('summary'), obj = isObject(target), loose = isEvent(target);
  box.replaceChildren();
  const head = make(box,'div','','summary-head');
  const extension = isExploration(target);
  const visit = sessions.get(map.eventSession);
  const h = make(head,'h2',target===park ? '全园' : extension ? '新区域探索与复访' : loose ? '区域未定' : compactName(target));
  icon(h,obj?'cube':'pin');
  make(head,'span',target===park ? visit ? '第 '+visit.seq_no+' 期事件' : '全部期次' : extension ? '扩图' : obj ? target.code : loose ? '分区外' : '区域 '+target.code.slice(1),'type');
  if (!loose && (target!==park || visit)) {
    const bring = button(head,'带入提问',()=>{
      const matches = data.sessions.filter(s=>s.date===date);
      attachTarget(target, tab==='events' && visit ? visit : matches.length===1 ? matches[0] : null);
    },'primary');
    bring.id = 'bring';
    icon(bring,'chat');
  }
  const all = [...observations,...events].sort(newer);
  const objects = unique(shownObjects());
  const singles = objects.filter(o=>o.entity_kind!=='group');
  const names = [...new Set(singles.map(o=>o.name).filter(n=>n!=='未分类'))];
  const desc = target===park ? (visit ? visit.date+' '+visit.time+' · '+events.length+' 条事件' : events.length+' 条历史事件')+'。切换期次只筛选事件。'
    : obj ? locationName(target)+' · '+(target.text || target.name)
    : extension ? '区域编号 '+target.area_id+' · 地图版本 '+target.map_revision
    : loose ? '记录保留了地图坐标，尚未归入现有区域。'
      : names.length ? '记录了'+names.slice(0,5).join('、')+(names.length>5?'等 '+names.length+' 类物体。':'。') : '此区域暂无单体观测。';
  const description = make(box,'p',desc,'description');
  description.title = desc;
  const stats = make(box,'div','','metrics');
  function stat(name,value) {
    const item = make(stats,'div','');
    make(item,'span', name);
    make(item,'b', value);
  }
  if (extension) {
    const discovery = events.find(e=>e.area_status==='confirmed');
    stat('首次扩图',discovery ? '第 '+discovery.seq_no+' 期' : '未收录');
  } else stat(obj ? '累计观测' : data.current_objects && !date ? '当前物体' : '记忆物体', obj ? new Set(observations.map(o=>o.session_id)).size+' 期 / '+observations.length+' 次' :
    singles.length+' 个'+(objects.length>singles.length ? ' / '+(objects.length-singles.length)+' 组' : ''));
  stat(obj ? '首次观测' : '巡逻记录', obj ? (observations[0]?.date?.slice(5) || '—') : new Set(all.map(r=>r.session_id)).size+' 次');
  stat('最近记录', all[0]?.date?.slice(5) || '—');
  const dates = [...new Set(all.map(r=>r.date).filter(Boolean))];
  $('date').parentElement.hidden = !!visit;
  $('date').replaceChildren(new Option('全部日期',''));
  for (const d of dates) $('date').add(new Option(d,d));
  $('date').value = date;
}

function records() {
  const obj = isObject(target);
  const list = $('records');
  list.replaceChildren();
  const useEvents = tab==='events';
  $('events').setAttribute('aria-pressed',useEvents);
  $('objects').setAttribute('aria-pressed',!useEvents);
  $('objects').querySelector('b').textContent = obj ? '观测记录' : data.current_objects && !date ? (data.current_parking?.length ? '当前物体与组' : '当前物体') : '物体与组';
  const ev = events.filter(visible), obs = shownObjects();
  const items = obj ? obs : unique(obs);
  $('events').querySelector('span').textContent = ev.length;
  $('objects').querySelector('span').textContent = items.length;
  const rows = (useEvents ? ev : items).sort(newer);
  if (!rows.length) {
    make(list,'p', useEvents ? '所选范围暂无关联事件' : '所选范围暂无物体观测','empty');
    if (date) button(list,'查看全部日期',()=>{ $('date').value=''; $('date').onchange(); },'link');
    else if (useEvents && items.length) button(list,'查看物体观测',()=>$('objects').click(),'link');
  }
  for (const row of rows) {
    const active = focused?.id===row.id;
    const el = button(list,'',()=>{
      if (!useEvents && !obj) return choose(row,true);
      if (isObject(row)) {
        // The same entity can move to a different place between patrols.
        target = row;
        summary();
      }
      focused = row;
      map.show(target,row,true);
      records();
      markProof(row);
    },'record'+(active?' active':''));
    el.dataset.id = row.id;
    const meta = make(el,'span','','meta');
    make(meta,'time', stamp(row));
    make(meta,'span', row.status_label, 'review '+row.status);
    if (row.position_source === 'historical_ledger') make(meta,'span','历史坐标');
    const heading = make(el,'span','','record-heading');
    make(heading,'strong',row.name);
    make(heading,'small',row.code);
    if (row.track_id!=null) make(heading,'small','轨迹 #'+row.track_id);
    if (row.adjacent) make(heading,'small','分区旁');
    if (row.reviewed_frame) make(heading,'small','原片复核');
    if (row.position_source==='reviewed_reprojection') make(heading,'small','原片重定位');
    if (row.visit_count) make(heading,'small',row.visit_count+' 期可见');
    if (obj && useEvents) make(heading,'small',related(row,target).label,'relation');
    if (row.text!==row.name) make(el,'span',row.text,'record-text');
    if (active && row.end_time && row.end_time!==row.time) make(el,'small','记录至 '+(row.end_date!==row.date ? row.end_date+' ' : '')+row.end_time,'end');
    if (active && useEvents && row.links.length) {
      const links = make(list,'div','','linked');
      for (const link of row.links) {
        const o = entities.get(link.entity_id);
        if (o) button(links,link.label+' · '+o.name+' '+o.code,()=>choose(o,true));
      }
    }
  }
  const active = list.querySelector('.active');
  list.scrollTop = active ? active.offsetTop-6 : 0;
}

function markProof(row) {
  for (const el of document.querySelectorAll('#thread [data-id]'))
    el.classList.toggle('active',el.dataset.id === row.id);
}
function showEventSession(value) {
  const control = $('event-session');
  control.value = value;
  control.classList.toggle('filtered',!!value);
  map.eventSession = value==='all' ? '' : value;
  map.layers.events = map.eventsToggle.checked = !!value;
  if (value && map.areaToggle) map.layers.exploration = map.areaToggle.checked = true;
}
$('event-session').onchange = () => {
  const value = $('event-session').value;
  showEventSession(value);
  selectTarget(park,{section:value ? 'events' : 'objects'});
  markProof({});
};
function locate(row) {
  if (isEvent(row) && map.eventSession && map.eventSession!==row.session_id) showEventSession(row.session_id);
  if (isEvent(row)) selectTarget(isExploration(row) ? row : byId.get(row.place_id)||row, {center:true, record:row});
  else selectTarget(row,{center:true, record:row, section:'objects'});
  markProof(row);
}
function jump(answer, citation, showMap=true) {
  const row = byId.get(citation.id);
  if (!row || data.snapshot!==answer.snapshot) {
    $('status').textContent = '这条引用属于其他索引快照，请重新检索后定位。';
    return;
  }
  pickMode(false);
  locate(row);
  // Locating a record exposes the full map temporarily. Opening a photo
  // leaves both scroll positions untouched when the viewer closes.
  if (!showMap) return;
  workspace.scrollTop=0;
  updateChatToggle();
  const turn = document.getElementById('turn-'+answer.id);
  const proof = turn?.querySelector('.proof.active');
  if (proof) proof.scrollIntoView({block:'nearest'});
}
$('date').onchange = () => {
  date = $('date').value;
  if (!isObject(target)) summary();
  const observation = isObject(target) && observations.filter(visible).at(-1);
  if (observation && observation.id !== target.id) {
    target = observation;
    focused = tab==='objects' ? observation : null;
    map.show(target,focused,true);
    summary();
    markProof(observation);
  }
  if (focused && !visible(focused)) {
    focused = null;
    map.show(target,null,false);
    markProof({});
  }
  records();
};
for (const id of ['events','objects']) $(id).onclick = () => {
  if (!target) return;
  tab = id;
  records();
};
$('picking').onclick = () => pickMode(false);
$('pick').onclick = () => pickMode(!picking);
document.addEventListener('keydown', e=>{
  if (e.key==='Escape') { pickMode(false); map?.menu(false); }
});

function findRecords() {
  const q = $('keyword').value.toLowerCase().replace(/\s/g,'');
  const box = $('results');
  box.replaceChildren();
  for (const [label,rows] of [['区域',data.places],['当前物体',map.objects],['历史事件',data.events.filter(e=>!map.eventSession || e.session_id===map.eventSession)]]) {
    const filtered = rows.filter(r=>[r.name,r.code,r.text,r.track_id!=null?'#'+r.track_id:'',...(r.aliases||[])].some(s=>s?.toLowerCase().replace(/\s/g,'').includes(q)));
    if (!filtered.length) continue;
    make(box,'h3',label+' · '+filtered.length);
    for (const row of filtered) {
      const b = button(box,'',()=>{ $('finder').close(); choose(row,true); });
      make(b,'b',row.code);
      make(b,'span',row.name);
      if (row.kind) make(b,'small',locationName(row)+' · '+row.date+(row.track_id!=null?' · #'+row.track_id:''));
    }
  }
  if (!box.childElementCount) make(box,'p','没有符合条件的记录','empty');
  box.scrollTop=0;
}
$('search').onclick = () => {
  if (!map) return;
  $('keyword').value='';
  findRecords();
  $('finder').showModal();
  $('keyword').focus();
};
$('keyword').oninput = findRecords;

function reset() {
  expandChat(false);
  threadNo++;
  newest = null;
  $('thread').replaceChildren();
  $('thread').hidden = true;
  $('welcome').hidden = false;
  $('question').value = '';
  $('question').style.height='';
  $('status').textContent = '';
  clearScope();
  clearPhoto();
  pickMode(false);
  $('question').focus({preventScroll:true});
}
function recent(add) {
  let items=[];
  try {
    items=JSON.parse(localStorage.getItem('park.questions')||'[]');
    if (add) {
      items=[{id:add.id,q:add.question},...items.filter(t=>t.id!==add.id)].slice(0,12);
      localStorage.setItem('park.questions',JSON.stringify(items));
    }
  } catch { items=[]; }
  $('recent').replaceChildren();
  if (!items.length) make($('recent'),'p','还没有提问记录','empty');
  for (const x of items) button($('recent'),x.q,safe(()=>load(x.id,true)));
}
async function load(id, includeParents=false) {
  const turns = [];
  do {
    const row = await api('answer?id='+encodeURIComponent(id));
    turns.unshift(row);
    id = row.parent;
  } while (includeParents && id);
  $('library').close();
  reset();
  expandChat(true);
  let root;
  for (const row of turns) root=addTurn(row);
  showTurn(root);
}
function url(r,i,j){return '/api/qa/evidence?id='+encodeURIComponent(r.id)+'&citation='+i+'&frame='+j}
// Keep the overlays and the photo in one coordinate system at either size.
function proofImage(parent, x, j, src) {
  const frame = make(parent,'span','','proof-frame');
  const img = make(frame,'img','');
  img.alt = x.title+' 证据图 '+(j+1);
  img.loading = 'lazy';
  img.decoding = 'async';
  img.onerror = () => {
    frame.classList.add('unavailable');
    frame.textContent = '图片暂不可用';
  };
  img.onload = () => {
    // Fit a non-widescreen image without clipping a target at the edge.
    frame.style.width = Math.min(100,100*img.naturalWidth/img.naturalHeight*9/16)+'%';
    const drawBox = (box, cls='', title='') => {
      if (!Array.isArray(box) || box.length!==4 || !box.every(Number.isFinite)) return;
      const marker = make(frame,'i','',cls);
      if (title) marker.title = title;
      const [l,t,right,bottom] = box.map((v,k)=>100*v/(k%2?img.naturalHeight:img.naturalWidth));
      Object.assign(marker.style,{left:l+'%',top:t+'%',width:(right-l)+'%',height:(bottom-t)+'%'});
    };
    if (x.kind==='Observation' && !x.attributes?.frame_boxes?.[j]) drawBox(x.attributes?.bbox_2d);
    else {
      const boxes = x.attributes?.frame_boxes?.[j];
      if (Array.isArray(boxes)) {
        for (const item of boxes) drawBox(item.bbox, item.kind==='vehicle'?'box-vehicle':'box-person', item.label);
      }
    }
  };
  img.src = src;
}
function evidence(r,i,selected) {
  const x = r.citations[i];
  $('proof-title').textContent = [x.title,x.time_label,x.status_label==='verified'?'已核实':x.status_label].filter(Boolean).join(' · ');
  $('proof-text').textContent = x.text;
  $('pictures').replaceChildren();
  if (x.attributes?.position_source === 'historical_ledger') $('proof-title').textContent += ' · 历史坐标';
  x.evidence_refs.forEach((ref,j)=>{
    const holder = make($('pictures'),'div','');
    const a = make(holder,'a','');
    a.href = url(r,i,j);
    a.target = '_blank';
    a.rel = 'noopener';
    proofImage(a,x,j,a.href);
    const frame = x.attributes?.evidence_frames?.[j];
    const labels = [...new Set((x.attributes?.frame_boxes?.[j]||[]).map(b=>b.label).filter(Boolean))];
    const note = x.entity_id?.startsWith('zone:two_wheelers:') && frame!=null
      ? ' · 第 '+frame+' 帧 · '+labels.join('、') : '';
    make(holder,'small', '证据图 '+(j+1)+note+' · 点击查看原始分辨率');
    if (j===selected) holder.classList.add('selected');
  });
  $('evidence').showModal();
  $('evidence').scrollTop = 0;
  if (selected) $('pictures').children[selected].scrollIntoView({block:'nearest'});
}
function proofPreview(el,r,i) {
  const x = r.citations[i], count = x.evidence_refs?.length;
  const preview = make(el,'div','','proof-preview');
  if (!count) {
    make(preview,'small','暂无证据图');
    return;
  }
  // Some reviewed sequences are chronological. Start at the annotated
  // frame if the source identifies it, leaving the saved frame IDs intact.
  const frames = x.attributes?.evidence_frames;
  let j = Array.isArray(frames) && frames.length===count ? frames.indexOf(x.attributes.frame) : -1;
  if (j<0) j=0;
  const photo = button(preview,'',()=>{
    if (r.snapshot===data.snapshot) jump(r,x,false);
    evidence(r,i,j);
  },'original');
  const position = make(preview,'span','','proof-index');
  position.hidden = count===1;
  function show(step) {
    j = (j+step+count)%count;
    photo.replaceChildren();
    proofImage(photo,x,j,url(r,i,j));
    position.textContent = (j+1)+' / '+count;
    photo.title = '放大查看 '+x.code+' 第 '+(j+1)+' 张证据图，共 '+count+' 张';
    photo.setAttribute('aria-label',photo.title);
  }
  if (count>1) {
    for (const [delta,label] of [[-1,'上一张'],[1,'下一张']]) {
      const arrow = button(preview,'',()=>show(delta),'proof-step');
      icon(arrow,'arrow');
      arrow.title = label;
      arrow.setAttribute('aria-label',x.code+' '+label);
    }
  }
  show(0);
}
function controls(r,bar){
  bar.replaceChildren();make(bar,'small','这条回答');
  for(const [status,label] of [['correct','正确'],['error','有误'],['uncertain','待核']]){
    button(bar,label,()=>{
      editing={r,bar};$('original').textContent=r.question;$('rating').value=status;
      $('category').value=r.review?.category||'intent';$('note').value=r.review?.note||'';
      $('correction').value=r.review?.correction||'';$('rating').onchange();$('review-error').textContent='';
      $('editor').showModal();
    },(status==='error'?'bad ':'')+(r.review?.status===status?'sel':''));
  }
  if(r.review)make(bar,'small',r.review.status==='resolved'?'已关闭':'标注已保存');
}

function addTurn(r, image='') {
  newest = r;
  $('thread').hidden = false;
  $('welcome').hidden = true;
  const root = make($('thread'),'article','','turn');
  root.id = 'turn-'+r.id;
  const user = make(root,'div','','user');
  if (image) {
    const img = make(user,'img','');
    img.src = image;
    img.alt = '本轮图片线索';
  } else if (r.input.image_match) make(user,'small','已使用图片线索');
  if (r.input.selected && r.snapshot===data.snapshot && targetLabel(r.input))
    make(user,'small',targetLabel(r.input));
  make(user,'div',r.question);
  const response = make(root,'div','','response');
  const avatar = document.querySelector('.avatar').cloneNode(true);
  response.append(avatar);
  const text = make(response,'div','','reply');
  const content = make(text,'div','','answer');
  const occurrences = new Map();
  for (const s of r.answer.split(/(\b[EO]\d{2,4}\b)/)) {
    const refs = r.citations.filter(c=>c.code===s);
    if (!refs.length) { content.append(document.createTextNode(s)); continue; }
    const n = occurrences.get(s)||0;
    const c = refs[Math.min(n,refs.length-1)];
    occurrences.set(s,n+1);
    const ref = button(content,s,()=>jump(r,c));
    ref.dataset.id = c.id;
    ref.title = c.place_name+' · '+c.time_label;
  }
  const more=button(text,'展开完整回答',()=>{
    const open = content.classList.toggle('expanded');
    more.textContent = open ? '收起回答' : '展开完整回答';
  },'link expand');
  const refresh = () => {
    more.hidden = !content.classList.contains('expanded') && content.scrollHeight<=content.clientHeight+2;
  };
  refresh();
  new ResizeObserver(refresh).observe(content);
  if (r.human_suggestion) make(text,'p','上次标注建议（尚未写入事实）　'+r.human_suggestion,'suggestion');
  if (r.choices.length) {
    const choices = make(text,'div','','choices');
    for (const o of r.choices) button(choices,o.label,()=>submit(o.question,{parent:r.id}));
  }
  if (r.citations.length) {
    const proofs = make(text,'div','','proofs');
    const gallery = r.citations.some(c=>c.evidence_refs?.length);
    const heading = make(proofs,'div','','proof-heading');
    make(heading,'strong', '证据 '+r.citations.length);
    if (gallery) {
      proofs.classList.add('gallery');
      make(heading,'small','点击图片放大，点击编号定位');
    }
    r.citations.forEach((x,i)=>{
      const el=make(proofs,'div','','proof');
      el.dataset.id=x.id;
      if (gallery) proofPreview(el,r,i);
      const locateButton=button(el,'',()=>jump(r,x),'locate');
      icon(locateButton,'pin');
      make(locateButton,'b',x.code);
      make(locateButton,'span',x.title.split(' · ').slice(1).join(' · '));
      if (x.time_label && (gallery || r.citations.some(c=>c.code===x.code && c.id!==x.id))) {
        const label = x.time_label.replace('次巡逻','期').replace(/\b\d{4}-(?=\d\d-\d\d)/,'');
        make(locateButton,'small',label);
      }
      locateButton.title = [x.relation,x.place_name,x.time_label,x.status_label,x.text].join(' · ');
    });
  }
  const util = make(text,'div','','util');
  if (r.intent==='vlm_tool_agent' && !r.trace_version) {
    // The original records mix model suggestions with the filters that ran.
    // Keep the saved answer intact without presenting those guesses as facts.
    make(util,'p','旧版回答的检索过程未区分模型参数与实际条件。请重新提问以核对当前巡逻记录。','sheet');
  } else {
    const steps = make(util,'details','','sheet');
    make(steps,'summary','检索过程 · '+r.actions.length+' 步');
    for (const s of r.actions) {
      const step = make(steps,'div','','step');
      make(step,'strong',s.tool);
      const count = Number.isFinite(s.count) ? '  ·  '+s.count+' 条' : '';
      make(step,'div',s.detail+count);
    }
    steps.ontoggle=()=>{
      if (!steps.open) return;
      const scroll=$('scroll');
      const box=steps.getBoundingClientRect(), view=scroll.getBoundingClientRect();
      if (box.bottom>view.bottom) scroll.scrollTop+=Math.min(box.top-view.top,box.bottom-view.bottom+6);
    };
  }
  controls(r,make(util,'div','','actions'));
  const follow = make(text,'div','','choices');
  for (const q of r.followups) if (q!==r.question) button(follow,q,()=>submit(q,{parent:r.id}));
  recent(r);
  return root;
}

function showTurn(root) {
  const scroll = $('scroll');
  const proof = root.querySelector('.proof');
  const reply = root.querySelector('.response');
  // Keep the conclusion and first row of sources visible together on short screens.
  const start = root.getBoundingClientRect().top;
  const maxTop = reply.getBoundingClientRect().top;
  const desired = proof ? proof.getBoundingClientRect().bottom-scroll.clientHeight+8 : start;
  scroll.scrollTop += clamp(desired,start,maxTop)-scroll.getBoundingClientRect().top;
}
async function submit(question, extra={}) {
  if (pending) return;
  const replay = Boolean(extra.replay);
  if (!question.trim() && !photo && !Object.keys(scope).length) {
    $('status').textContent='请输入问题、选择地图目标或上传图片。';
    return;
  }
  const id = threadNo, image = replay ? '' : photo;
  const payload = replay ? extra : {
    question, ...(newest?{parent:newest.id}:{}), ...scope, ...extra, ...(image?{image}:{})
  };
  const inputs = [...$('ask').querySelectorAll('button,textarea'),$('samples'),$('history'),$('errors')];
  function busy(value) {
    pending=value;
    for (const el of inputs) el.disabled=value;
  }
  busy(true);
  pickMode(false);
  // Expand before the fetch. A manual collapse while it runs must survive
  // the response, including the much slower first image request.
  expandChat(true);
  $('status').textContent = image ? '正在比对本地证据图，首次加载模型需要一些时间…' : '正在查询巡逻记录…';
  try {
    const r = await api('ask',{...payload, snapshot:data.snapshot});
    if (id!==threadNo) return;
    $('status').textContent='';
    $('question').value='';
    $('question').style.height='';
    clearScope();
    clearPhoto();
    const root = addTurn(r,image);
    showTurn(root);
  } catch(e) {
    if (id===threadNo) $('status').textContent=e.message;
  } finally {
    busy(false);
  }
}
function openLibrary(id,title) {
  for (const name of ['examples','recent','queue']) $(name).hidden = name!==id;
  $('lib-title').textContent = title;
  $('library').showModal();
  $('library').scrollTop=0;
}
async function issues(open){
  const {items}=await api('errors');$('badge').textContent=items.length||'';
  if(!open)return;
  const panel=$('queue');panel.replaceChildren();make(panel,'h3','待复查 '+items.length+' 条');
  make(panel,'p','重新检索会沿用原始问题和上下文。核对新答案后再关闭记录，原始标注将保留。','sub');
  for(const x of items){
    const el=make(panel,'article','','issue');make(el,'b',details.categories[x.category]+' · '+new Date(x.saved).toLocaleString('zh-CN'));
    make(el,'h3',x.question);if(x.note)make(el,'p',x.note);if(x.correction)make(el,'p','建议回答　'+x.correction);
    make(el,'p',x.guidance,'sub');
    const row=make(el,'div','','label-row');
    button(row,'查看原回答',safe(()=>load(x.answer_id)));
    button(row,'重新检索并对照',safe(async()=>{await load(x.answer_id);await submit(x.question,{replay:x.answer_id})}),'primary');
    button(row,'标记已解决',safe(async()=>{await api('review',{id:x.answer_id,status:'resolved'});await issues(true)}));
  }
  openLibrary('queue','错答复查');
}
$('rating').onchange=()=>{$('cause').hidden=$('rating').value!=='error'};
$('feedback').onsubmit=async e=>{
  e.preventDefault();
  try{
    const {r,bar}=editing;
    r.review=await api('review',{id:r.id,status:$('rating').value,category:$('rating').value==='error'?$('category').value:'',note:$('note').value,correction:$('correction').value});
    controls(r,bar);$('editor').close();await issues(false);
  }catch(e){$('review-error').textContent=e.message}
};
document.querySelectorAll('.close').forEach(b=>b.onclick=()=>b.closest('dialog').close());
$('samples').onclick = ()=>openLibrary('examples','示例问题');
$('history').onclick = ()=>{recent();openLibrary('recent','最近提问');};
$('errors').onclick = safe(()=>issues(true));
$('new').onclick = reset;
$('scope').onclick = clearScope;
$('photo').onclick = clearPhoto;
$('image').onclick = ()=>$('upload').click();
$('upload').onchange = safe(async()=>{
  const file = $('upload').files[0];
  if (!file) return;
  clearPhoto();
  const version = photoNo;
  if (!['image/jpeg','image/png','image/webp'].includes(file.type)) throw Error('请上传 JPEG、PNG 或 WebP 图片。');
  if (file.size>3*1024*1024) throw Error('图片不能超过 3 MiB，请压缩后上传。');
  const encoded = await new Promise((resolve,reject)=>{
    const reader = new FileReader();
    reader.onerror = ()=>reject(Error('图片读取失败，请重新选择。'));
    reader.onload = ()=>resolve(reader.result);
    reader.readAsDataURL(file);
  });
  const preview = new Image();
  preview.src = encoded;
  await preview.decode();
  if (version!==photoNo) return;
  if (preview.naturalWidth*preview.naturalHeight>12000000) throw Error('请使用 1200 万像素以内的图片。');
  photo = encoded;
  $('photo').querySelector('img').src=photo;
  $('photo').querySelector('span').textContent=file.name;
  $('status').textContent='';
  updateInput();
  $('question').focus({preventScroll:true});
});
$('ask').onsubmit = e=>{e.preventDefault();submit($('question').value);};
$('question').onkeydown = e=>{
  if (e.key==='Enter' && !e.shiftKey && !e.isComposing) {
    e.preventDefault();
    $('ask').requestSubmit();
  }
};
$('question').oninput = e=>{
  e.target.style.height='auto';
  e.target.style.height=e.target.scrollHeight+'px';
  if (!pending) $('status').textContent='';
};

function prompts() {
  if (!details || newest) return;
  const matches = ['玻璃门入口','大巴车在园区内的出现有什么时间规律','交通锥'];
  const fallback = details.examples.slice(0,3).map(item=>item.question);
  const qs = photo ? ['图中有哪些相关的巡逻记录？','园区有多少个这样的物体？'] :
    scope.entity_id ? ['它在哪里？','这个物体关联哪些事件？','它附近 5 米内有哪些物体？'] :
    scope.place_id ? ['这里发生过什么事件？','这里有哪些物体？','这里有什么时间规律？'] :
    matches.map((m,i)=>details.examples.find(item=>item.question.includes(m))?.question || fallback[i]);
  $('prompts').replaceChildren();
  qs.forEach((q,i)=>{
    if (q) icon(button($('prompts'),q,()=>submit(q)),['pin','history','layers'][i]);
  });
}
function examples() {
  const tools = ['读取记录','字段筛选','半径搜索','区域几何','视角定位','时间范围','文本检索','图文语义','物体以图搜图','场景以图搜图','关系查询'];
  tools.forEach((name,i)=>{
    const el=make($('tools'),'span','');
    make(el,'b','P'+String(i+1).padStart(2,'0'));
    make(el,'span',name);
    if ([3,4,7,8,9].includes(i)) make(el,'small','接口');
  });
  make($('tools'),'small','标有“接口”的工具可从 Python 调用。上传图片使用本地相似度检索。实际调用见每次回答的检索过程。');
  for (const [k,v] of Object.entries(details.categories)) $('category').add(new Option(v,k));
  const groups = new Map();
  const sample = q=>{
    $('library').close();
    clearScope();
    clearPhoto();
    submit(q);
  };
  for (const {category,question} of details.examples) {
    if (!groups.has(category)) {
      const section = make($('groups'),'section','','group');
      make(section,'h3',category);
      groups.set(category,section);
    }
    button(groups.get(category),question,()=>sample(question));
  }
  prompts();
}

async function init() {
  [data,details] = await Promise.all([api('map'),api('catalog')]);
  if (data.snapshot!==details.snapshot) throw Error('记忆库已更新，请刷新页面。');
  for (const row of [...data.places,...data.observations,...data.events]) byId.set(row.id,row);
  for (const row of data.observations) entities.set(row.entity_id,row);
  for (const session of data.sessions) sessions.set(session.session_id, session);
  for (const s of [...data.sessions].reverse()) {
    $('event-session').add(new Option('第 '+s.seq_no+' 期 · '+s.date.slice(5)+' '+s.time.slice(0,5),s.session_id));
  }
  for (const row of data.current_objects || []) entities.set(row.entity_id,row);
  const count = data.current_objects?.length ?? [...entities.values()].filter(o=>o.entity_kind!=='group').length;
  $('data-status').textContent = '结构化记忆';
  const extensions = new Set(data.events.filter(isExploration).map(e=>e.area_id)).size;
  const places = extensions ? data.places.length+' 个底图区 + '+extensions+' 个新区域' : data.places.length+' 个区域';
  const parking = data.current_parking?.length ? ' / '+data.current_parking.length+' 处两轮车停车区' : '';
  $('counts').textContent = sessions.size+' 次巡逻　·　'+places+'　·　'+count+(data.current_objects ? ' 个当前物体' : ' 个物体')+parking+'　·　'+data.events.length+' 条事件';
  const days = [...new Set(data.sessions.map(s=>s.date))];
  $('dates').textContent = days.length>1 ? days[0]+' — '+days.at(-1) : (days[0]||'');
  map = new PatrolMap(data,choose);
  const params = new URLSearchParams(location.search);
  const session = sessions.get(params.get('session_id'));
  const row = params.has('entity_id') ? data.observations.findLast(o=>o.entity_id===params.get('entity_id')
    && (!session || o.session_id===session.session_id)) : data.places.find(p=>p.id===params.get('place_id'));
  if (session) showEventSession(session.session_id);
  const first = row || (session ? park : null) || data.places[0] || data.observations[0] || data.events[0];
  if (first) selectTarget(first,{day:session && isObject(first) ? session.date : ''});
  if ((params.has('place_id') || params.has('entity_id')) && !row || params.has('session_id') && !session) {
    $('status').textContent='链接中的目标或日期不在当前索引中，请从地图重新选取。';
  } else if (row || session) attachTarget(row,session);
  examples();
  await issues(false);
}
init().catch(e=>{
  $('data-status').textContent='加载异常';
  $('status').textContent=e.message;
});
