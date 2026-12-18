(() => {
  const data = window.__PLACE_HISTORY__, places = data.map(d=>d.place);
  const toggle=$('layer-districts'), objectsOn=$('layer-objects'), eventsOn=$('layer-events');
  const list=document.createElement('section'),answer=document.createElement('section');
  list.id='memory-list';answer.id='memory-answer';answer.setAttribute('aria-live','polite');
  document.querySelector('.layout .layers').after(list);
  document.querySelector('.layout .detail').prepend(answer);
  const create=(parent,tag,text,cls='')=>{
    const element=document.createElement(tag);element.className=cls;
    element.textContent=text;parent.append(element);return element;
  };
  const legend=create(document.querySelector('.layout main'),'div','点编号或地区查看地点历史，点物体或事件查看详情。绿色描边为选中地点。');
  legend.id='memory-legend';
  const pad=i=>String(i+1).padStart(2,'0');
  const idFromURL=places.findIndex(p=>p.place_id===params.get('place_id'));
  let current=Math.max(0,idFromURL);
  const rows=i=>data[i].history.filter(h=>activePeriod==='all'||h.session_id===activePeriod);
  const describe={pending:'待核记录',legacy_import:'历史导入',evidence_rechecked:'证据复核',prior_human_correction:'人工修订'};
  function open(r){
    if(r.kind==='Episode')return openEventZoom(eventsById.get(r.id));
    if(r.entity_kind==='group'){
      const group=periodViews[r.session_id]?.object_ids.map(id=>objects.get(String(id)))
        .find(o=>o.memory_entity_id===r.entity_id && o.group_members?.length);
      if(group)return openRecordingObject(group,r.session_id);
    }
    openObjectZoom({index:r.entity_id.slice(-10),class_name:r.name,frame:r.frame,frame_url:r.url,box:r.box,crop:r.url});
  }
  function record(parent,r){
    const b=create(parent,'button','','memory-record'),edge=r.ambiguous?' · 边界附近':'';
    if(r.kind==='Episode'){
      create(b,'b',(r.change_type?'跨期变化 · ':'')+(describe[r.status]||r.status)+edge,r.status==='pending'?'pending':r.change_type?'change':'');
      create(b,'div',r.text);create(b,'span','查看事件原图和前后证据 ↗');
    }else{
      create(b,'b',r.name+(r.status==='pending'?' · 身份待核':'')+edge,r.status==='pending'?'pending':'');
      create(b,'div',r.text.startsWith(r.name)?r.text.slice(r.name.length).trim():r.text);
      create(b,'span','原帧 '+r.frame+' · '+r.entity_id.slice(-10)+' ↗');
    }
    b.onclick=()=>open(r);
    b.onmouseenter=()=>{window.placeHover=r.position_m;scheduleFlat()};
    b.onmouseleave=()=>{window.placeHover=null;scheduleFlat()};
  }
  function render(){
    if(!toggle.checked)return;
    list.replaceChildren();answer.replaceChildren();window.placeHover=null;
    create(list,'h3','地点索引');create(list,'small','右侧数字为所选录制的物体或组 / 事件');
    places.forEach((place,i)=>{
      const b=create(list,'button','',current===i?'active':'');
      create(b,'b',pad(i));create(b,'span',place.name);
      const r=rows(i);
      create(b,'small',r.flatMap(h=>h.objects).length+' / '+r.flatMap(h=>h.episodes).length);
      b.onclick=()=>choose(i);
    });
    const p=places[current], history=rows(current), entries=history.flatMap(h=>h.objects);
    create(answer,'h2',pad(current)+'  '+p.name);
    const unique=kind=>new Set(entries.filter(o=>o.entity_kind===kind).map(o=>o.entity_id)).size;
    const events=history.flatMap(h=>h.episodes);
    create(answer,'p',unique('object')+' 个单体 · '+unique('group')+' 个组 · '+events.length+' 条事件。'+[...new Set(entries.map(o=>o.name))].join('、')+(events.some(e=>e.status==='pending')?'。含待核事件。':''),'memory-total');
    const link=create(answer,'a','就此地点提问 ↗');
    link.href='/guide/qa.html?place_id='+encodeURIComponent(p.place_id)+(activePeriod==='all'?'':'&session_id='+activePeriod);
    for(const h of history){
      const sid=h.session_id;
      create(answer,'h3',sid.slice(4,6)+'-'+sid.slice(6,8)+'　'+h.objects.length+' 个物体或组 · '+h.episodes.length+' 条事件','memory-period');
      create(answer,'small',h.coverage?h.coverage.frames+' 帧'+(h.coverage.source==='reference'?'底图关键帧':'定位'):'未提供覆盖记录');
      const objects=create(answer,'details','');
      create(objects,'summary',h.objects.length?'物体原图 · '+[...new Set(h.objects.map(o=>o.name))].join('、'):'未记录物体');
      h.objects.forEach(o=>record(objects,o));
      [...h.episodes].sort((a,b)=>Number(!!b.change_type)-Number(!!a.change_type)).forEach(e=>record(answer,e));
    }
    create(answer,'p','物体按观测当时的位置归属。边界附近需参照原图。','muted');
    answer.parentElement.scrollTop=0;
    scheduleFlat();
  }
  function choose(i){
    current=i;
    document.body.classList.add('place-detail');
    render();
    const u=new URL(location.href);u.searchParams.set('place_id',places[i].place_id);
    u.hash='areas';history.replaceState(null,'',u);
    const b=list.querySelector('.active'),pane=list.parentElement;
    if(b && (b.getBoundingClientRect().bottom>pane.getBoundingClientRect().bottom||b.getBoundingClientRect().top<pane.getBoundingClientRect().top))
      pane.scrollTop+=b.getBoundingClientRect().top-pane.getBoundingClientRect().top-pane.clientHeight/2;
  }
  window.showMapDetail=()=>{
    document.body.classList.remove('place-detail');
    window.placeHover=null;
  };
  function switchLayer(enabled){
    toggle.checked=enabled;document.body.classList.toggle('regional',enabled);
    if(enabled){
      if(use3D)show2D();
      choose(current);
    }else{
      window.showMapDetail();
      const u=new URL(location.href);u.searchParams.delete('place_id');
      u.hash=mode==='v4'?(location.hash==='#regression'?'regression':'v4'):'';history.replaceState(null,'',u);
    }
    scheduleFlat();
  }
  toggle.onchange=()=>switchLayer(toggle.checked);
  $('period-select').addEventListener('change',render);
  window.drawDistricts=function(ctx){
    if(!toggle.checked)return;
    ctx.save();
    const dot=(pos,r,color)=>{
      const [x,y]=projection2D(pos);ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);
      ctx.fillStyle=color;ctx.fill();ctx.strokeStyle='white';ctx.lineWidth=1.3;ctx.stroke();
    };
    places.forEach((p,i)=>{
      ctx.beginPath();
      p.polygon_xy.forEach((pos,j)=>{const xy=projection2D(pos);if(j)ctx.lineTo(...xy);else ctx.moveTo(...xy)});
      ctx.closePath();ctx.fillStyle=i===current?'#1aa58940':'#3455670c';ctx.fill();
      ctx.strokeStyle=i===current?'#097456':'#57758295';ctx.lineWidth=i===current?3:1;ctx.stroke();
    });
    places.forEach((p,i)=>{
      dot(p.position_m,i===current?16:13,i===current?'#06735b':'#183943');
      const [x,y]=projection2D(p.position_m);ctx.font='bold 13px system-ui';ctx.fillStyle='#fff';ctx.textAlign='center';ctx.fillText(pad(i),x,y+4);
    });
    if(window.placeHover)dot(window.placeHover,8,'#c72a44');
    ctx.restore();
  };
  window.hitDistrictLabel=point=>toggle.checked && !use3D && nearest(places,point,p=>p.position_m,11);
  window.selectDistrictAt=point=>{
    if(!toggle.checked||use3D)return;
    const label=window.hitDistrictLabel(point);
    if(label)return choose(places.indexOf(label));
    const i=places.findIndex(p=>{
      const poly=p.polygon_xy.map(q=>projection2D(q));let inside=false;
      for(let j=0,k=poly.length-1;j<poly.length;k=j++){
        const [x,y]=poly[j],[a,b]=poly[k];
        if((y>point[1])!==(b>point[1])&&point[0]<(a-x)*(point[1]-y)/(b-y)+x)inside=!inside;
      }
      return inside;
    });
    if(i>=0)choose(i);
  };
  if(location.hash==='#qa')location.replace('/guide/qa.html'+location.search);
  else if(location.hash==='#regression' && $('regression')){
    window.setMapSources?.({p1:false,p2:false,v4:true},false);
    $('regression').open=true;
    $('reg-query').value=params.get('old')||'';
    $('reg-query').dispatchEvent(new Event('input'));
    requestAnimationFrame(()=>$('regression').scrollIntoView({block:'start'}));
  }else if(location.hash==='#v4')window.setMapSources?.({p1:false,p2:false,v4:true},false);
  else if(['#areas','#memory'].includes(location.hash)||idFromURL>=0){
    objectsOn.checked=eventsOn.checked=true;
    refreshHistoryPanels();layers();
    switchLayer(true);
  }
})();
