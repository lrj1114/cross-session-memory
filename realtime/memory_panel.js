(() => {
  const data = window.__PLACE_HISTORY__;
  const places = data.map(d => d.place);
  const list = document.createElement('section'), answer = document.createElement('section');
  list.id = 'memory-list';
  answer.id = 'memory-answer';
  answer.setAttribute('aria-live', 'polite');
  document.querySelector('.layout aside').prepend(list);
  document.querySelector('.layout .detail').prepend(answer);
  const legend = document.createElement('div');
  legend.id = 'memory-legend';
  legend.textContent = '点选地图编号或左侧地点查看两期记录。绿色为当前区域，橙点为物体观测，玫红点为事件。边界由首期轨迹和可通行区域估计。';
  document.querySelector('.layout main').append(legend);
  const period = $('memory-period'), query = $('memory-query');
  period.add(new Option('所有录制','all'));
  for(const row of data[0].history) period.add(new Option(periodViews[row.session_id]?.label || row.session_id, row.session_id));
  period.value = activePeriod;
  let current = Math.max(0, places.findIndex(p => p.place_id === params.get('place_id')));
  let visible = [], matches = [];
  const pad = n => String(n+1).padStart(2,'0');
  const date = sid => sid.slice(4,6)+'-'+sid.slice(6,8);
  const create = (parent,tag,value,cls='') => {
    const el=document.createElement(tag);
    el.className=cls;
    el.textContent=value;
    parent.append(el);
    return el;
  };
  const describe = {pending:'待核记录',legacy_import:'历史导入',evidence_rechecked:'证据复核',prior_human_correction:'人工修订'};
  const count = rows => rows.reduce((n,r)=>n+r.objects.length+r.episodes.length,0);
  function choose(i){
    current=i;
    render();
    const url=new URL(location.href);
    url.searchParams.set('place_id',places[i].place_id);
    url.hash='memory';
    history.replaceState(null,'',url);
  }
  function search(){
    const q=query.value.trim().toLowerCase().replace(/[?？。，、\s·]/g,'');
    const onlyHere=/这里|此处|本区/.test(q);
    const changeType=/换车|更换/.test(q)?'replaced':/新增/.test(q)?'appeared':/消失/.test(q)?'departed':null;
    const wantChanges=!!changeType||q.includes('变化');
    const wantObjects=/物体|东西|设施/.test(q);
    const wantEvents=/事件|发生|活动/.test(q);
    const dateMatch=q.match(/(?:2026年?)?0?8[月\-\/]([0-3]?\d)日?/);
    const when=sid=>(period.value==='all'||period.value===sid)&&(!dateMatch||+sid.slice(6,8)===+dateMatch[1]);
    const needle=(dateMatch?q.replace(dateMatch[0],''):q)
      .replace(/这里|此处|本区|哪里有|哪里|在哪|物体|东西|设施|事件|发生过?|活动|有什么|有哪些|有啥|什么|变化|新增|换车|更换|消失|请问|出现过|有没有|附近|的|以及|和|吗|过|了/g,'')
      .replace(/^有|有$/g,'');
    const labels=p=>[p.name,...p.aliases].map(v=>v.replace(/·/g,''));
    const exact=places.some(p=>labels(p).includes(needle));
    const area=needle&&places.flatMap(labels).filter(v=>v.length>1&&needle.startsWith(v)).sort((a,b)=>b.length-a.length)[0];
    const part=area?needle.slice(area.length).replace(/^有/,''):needle;
    const byName=needle?places.map(p=>labels(p).some(v=>exact?v===needle:area?v===area:v.includes(needle))):[];
    const placeQuery=byName.includes(true);
    const word=placeQuery&&!area?'':part;
    matches=data.map(({history},i)=>{
      if((onlyHere&&i!==current)||(placeQuery&&!byName[i]))return [];
      const match=rec=>!word||(rec.text+' '+rec.class_name).toLowerCase().includes(word);
      return history.filter(r=>when(r.session_id)).map(row=>({
        ...row,
        objects:wantChanges||(wantEvents&&!wantObjects)?[]:row.objects.filter(match),
        episodes:wantObjects&&!wantEvents&&!wantChanges?[]:row.episodes.filter(e=>
          (!wantChanges||e.change_type)&&(!changeType||e.change_type===changeType)&&
          (!q.includes('换车')||e.text.includes('车'))&&match(e))
      }));
    });
    visible=places.map((_,i)=>i).filter(i=>matches[i].length&&(count(matches[i])||!q||((placeQuery||onlyHere)&&!word)));
    if(!visible.includes(current)&&visible.length)current=visible[0];
  }
  function record(parent,r){
    const button=create(parent,'button','','memory-record');
    const boundary=r.ambiguous?' · 边界附近':'';
    if(r.kind==='Episode'){
      create(button,'b',(r.change_type?'跨期变化 · ':'')+(describe[r.status]||r.status)+boundary,r.status==='pending'?'pending':r.change_type?'change':'');
      create(button,'div',r.text);
      create(button,'span','查看事件原图和前后证据 ↗');
      button.onclick=()=>openEventZoom(eventsById.get(r.id));
    }else{
      create(button,'b',r.name+(r.status==='pending'?' · 身份待核':'')+boundary,r.status==='pending'?'pending':'');
      if(r.text!==r.name)create(button,'div',r.text.slice(r.name.length).trim());
      create(button,'span','原帧 '+r.frame+' · '+r.entity_id.slice(-10)+' ↗');
      button.onclick=()=>openObjectZoom({index:r.entity_id.slice(-10),class_name:r.name,frame:r.frame,
        frame_url:r.url,box:r.box,crop:r.url});
    }
    button.onmouseenter=()=>{window.placeHover=r.position_m;scheduleFlat()};
    button.onmouseleave=()=>{window.placeHover=null;scheduleFlat()};
  }
  function render(){
    search();
    list.replaceChildren();
    answer.replaceChildren();
    answer.parentElement.scrollTop=0;
    window.placeHover=null;
    create(list,'h2','地点索引');
    create(list,'small',visible.length+' / '+places.length+' 个地点 · 数字为分期条数');
    for (const i of visible){
      const b=create(list,'button','',current===i?'active':'');
      create(b,'b',pad(i));
      create(b,'span',places[i].name);
      create(b,'small',count(matches[i]));
      b.onclick=()=>choose(i);
    }
    if(!visible.length){
      create(answer,'h2','没有匹配的记录');
      create(answer,'p','可换一个地点或关键词，或清空检索。未检索到记录不能证明现场没有该物体或事件。');
      scheduleFlat();
      return;
    }
    if(!query.value&&list.querySelector('.active')){
      const target=list.querySelector('.active'),pane=list.parentElement;
      if(target.offsetTop+target.offsetHeight>pane.scrollTop+pane.clientHeight)pane.scrollTop=target.offsetTop-pane.clientHeight/2;
    }
    const rows=matches[current];
    create(answer,'h2',pad(current)+'  '+places[current].name);
    const obj=rows.flatMap(r=>r.objects),ev=rows.flatMap(r=>r.episodes);
    const names=[...new Set(obj.map(o=>o.name))];
    const unique=kind=>new Set(obj.filter(o=>o.entity_kind===kind).map(o=>o.entity_id)).size;
    const n=unique('object'), groups=unique('group');
    create(answer,'p','匹配 '+n+' 个单体、'+groups+' 个组、'+ev.length+' 条事件。'+(names.length?'见到过'+names.join('、')+'。':'')+
      (ev.some(e=>e.status==='pending')?'其中有待核事件。':''),'memory-total');
    if(query.value&&visible.length>1)create(answer,'small','共匹配 '+visible.length+' 个地点，以下显示所选地点。');
    for(const row of rows){
      const sid=row.session_id, cov=row.coverage;
      create(answer,'h3',date(sid)+'　'+row.objects.length+' 个物体或组 · '+row.episodes.length+' 条事件','memory-period');
      create(answer,'small',cov?(cov.source==='reference'?cov.frames+' 帧底图关键帧':cov.frames+' 帧定位 · '+cov.anchor_frames+' 帧视觉锚定'):'无定位覆盖记录');
      const objects=create(answer,'details','');
      create(objects,'summary',row.objects.length?'物体原图 · '+row.objects.map(o=>o.name).filter((v,i,a)=>a.indexOf(v)===i).join('、'):'未匹配到物体观测');
      objects.open=!!row.objects.length&&(/物体|东西|设施/.test(query.value)||(!row.episodes.length&&!!query.value));
      row.objects.forEach(r=>record(objects,r));
      [...row.episodes].sort((a,b)=>Number(!!b.change_type)-Number(!!a.change_type)).forEach(r=>record(answer,r));
      if(!row.episodes.length)create(answer,'small','未匹配到事件。');
      if(row.track_ids.length){
        const d=create(answer,'details','');
        create(d,'summary','在线预测 · '+row.track_ids.length+' 条轨迹（独立于上方记录）');
        row.track_ids.forEach(id=>{
          const t=window.__V4_DATA__.tracks.find(t=>t.track_id===id);
          if(!t)return;
          const b=create(d,'button','#'+id+' '+t.class_zh+' · '+(t.quality==='selected'?'优先':'待查'),'memory-jump');
          b.title=t.why;
          b.onclick=()=>openSingleModal('预测 #'+id+' · '+t.class_zh,t.crop);
        });
      }
    }
    create(answer,'p','同一实体在不同录制中按当时的位置归属。未见不等于消失。','muted');
    scheduleFlat();
  }
  const original=window.drawFlat;
  window.drawFlat=function(){
    original();
    if(mode!=='memory'||use3D)return;
    const ctx=canvas.getContext('2d');
    ctx.save();
    ctx.beginPath();
    ctx.rect(viewport.left,viewport.top,viewport.right-viewport.left,viewport.bottom-viewport.top);
    ctx.clip();
    const dot=(pos,r,color)=>{
      const [x,y]=projection2D(pos);
      ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle=color;ctx.fill();
      ctx.strokeStyle='white';ctx.lineWidth=1.5;ctx.stroke();
    };
    for(const i of visible){
      const poly=places[i].polygon_xy;
      ctx.beginPath();
      poly.forEach((pos,j)=>{const xy=projection2D(pos);if(j)ctx.lineTo(...xy);else ctx.moveTo(...xy)});
      ctx.closePath();
      ctx.fillStyle=i===current?'#1aa58940':'#3455670c';ctx.fill();
      ctx.strokeStyle=i===current?'#097456':'#57758282';ctx.lineWidth=i===current?3:1;ctx.stroke();
    }
    if(visible.length)for(const r of matches[current]){
      r.objects.forEach(o=>dot(o.position_m,4,'#d7781c'));
      r.episodes.forEach(e=>dot(e.position_m,5,'#c6305b'));
    }
    for(const i of visible){
      const pos=places[i].position_m;
      dot(pos,i===current?17:14,i===current?'#06735b':'#183943');
      const [x,y]=projection2D(pos);
      ctx.font='bold 13px system-ui';ctx.fillStyle='#fff';ctx.textAlign='center';ctx.fillText(pad(i),x,y+4);
    }
    if(window.placeHover)dot(window.placeHover,8,'#c72a44');
    ctx.restore();
  };
  canvas.addEventListener('click',event=>{
    if(mode!=='memory'||use3D||suppressClick)return;
    const point=canvasPoint(event);
    const p=nearest(places,point,p=>p.position_m,20);
    if(p&&visible.includes(places.indexOf(p)))choose(places.indexOf(p));
  });
  $('memory-search').onsubmit=e=>{e.preventDefault();render()};
  period.onchange=render;
  query.addEventListener('input',()=>{if(!query.value)render()});
  query.onsearch=render;
  document.querySelectorAll('[data-example]').forEach(b=>b.onclick=()=>{
    query.value=b.dataset.example;
    if(!query.value)period.value='all';
    render();
  });
  document.querySelectorAll('[data-tab]').forEach(b=>b.addEventListener('click',()=>{
    const active=mode==='memory';
    document.body.classList.toggle('memory',active);
    if(active){
      show2D();overview();render();
      const url=new URL(location.href);
      url.hash='memory';
      history.replaceState(null,'',url);
    }
    else if(mode==='v4'||location.hash==='#memory'||location.hash==='#v4'){
      const url=new URL(location.href);url.hash=mode==='v4'?'v4':'';url.searchParams.delete('place_id');history.replaceState(null,'',url);
    }
  }));
  if(location.hash==='#memory'||params.has('place_id'))$('memory-tab').click();
  if(location.hash==='#v4')$('v4-tab').click();
})();
