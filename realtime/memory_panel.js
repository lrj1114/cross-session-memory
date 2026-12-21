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
  const placeTitle=p=>p.road_role && !p.name.includes(p.road_role) ? p.name+'（'+p.road_role+'）' : p.name;
  const idFromURL=places.findIndex(p=>p.place_id===params.get('place_id'));
  let current=Math.max(0,idFromURL);
  // Observation intervals can include parked vehicles. Only motion evidence
  // contributes to the moving interval. Locations along the path are the camera's.
  const panel=document.createElement('details');
  panel.id='inc-vehicles';
  eventsOn.closest('label').after(panel);
  function renderVehicles(){
    const selected=selectedIncrementals();
    const vehicles=selected.flatMap(i=>i.events).filter(e=>e.vehicle_type).sort((a,b)=>a.first-b.first);
    panel.replaceChildren();
    panel.hidden=!vehicles.length;
    if(!vehicles.length)return;
    const buses=vehicles.filter(e=>e.vehicle_type==='bus');
    const moving=e=>e.event_type==='dynamic_object_motion';
    const state=e=>moving(e)?'移动':'出现 · 移动待核';
    const roadTimes=e=>e.observation_segments.map(s=>s.label+' '+fmtTimeShort(s.first)+'–'+fmtTimeShort(s.last)).join(' → ');
    const scope=selected.length===1?incStamp(viewId(selected[0])):'已选 '+selected.length+' 期增量';
    create(panel,'summary',scope+' · 大巴通行 '+buses.filter(moving).length+' 次 · 大巴观测 '+buses.length+' 条 · 其他车辆 '+(vehicles.length-buses.length)+' 条');
    create(panel,'small','按北京时间排列，点击记录定位。路段为相机观测位置。同一次通行可能包含多段移动证据。');
    function addVehicleRow(target,e) {
      const row=create(target,'button','','memory-record');
      row.type='button';
      row.dataset.vehicle=e.index;
      row.dataset.sessionId=e.session_id;
      create(row,'small',incLabel(viewId(e)));
      create(row,'b','#'+e.index+' '+e.vehicle_name+' · '+state(e)+(e.max_visible>1?' · 同帧最多 '+e.max_visible+' 辆':''));
      create(row,'div','观测 '+e.time_label);
      if(e.motion_label) create(row,'div','移动 '+e.motion_label);
      create(row,'span',e.observation_label+' ↗');
      row.title=roadTimes(e)||e.nearby_summary;
      row.onclick=()=>{
        if(use3D)show2D();
        if(!eventsOn.checked)eventsOn.click();
        selectEvent(e);
      };
    }
    buses.forEach(e=>addVehicleRow(panel,e));
    if(vehicles.length>buses.length){
      const other=create(panel,'details','');
      create(other,'summary','其他车辆记录');
      vehicles.filter(e=>e.vehicle_type!=='bus').forEach(e=>addVehicleRow(other,e));
    }
    const dateTime=t=>t==null?'':new Date(Math.round(t*1000)+8*3600000).toISOString().slice(0,-1)+'+08:00';
    const dataRows=[['事件编号','车型','状态','观测开始','观测结束','首次移动证据','末次移动证据','移动证据区间（北京时间）','同帧最多车辆数',
                     '相机观测路段','相机分段采样时间（北京时间）','地图标记','起始帧','结束帧','代表帧','事件链接','录制编号','建图期次']];
    for(const e of vehicles){
      const url=new URL(location.href);
      url.hash='';url.search='';
      url.searchParams.set('session_id',e.session_id);
      url.searchParams.set('event_id',e.id);
      dataRows.push([e.index,e.vehicle_name,state(e),dateTime(e.first),dateTime(e.last),dateTime(e.motion_start_s),
          dateTime(e.motion_end_s),e.motion_label||'',e.max_visible,e.observation_label,roadTimes(e),e.position_label,e.frame_start,
          e.frame_end,e.frame,url.href,e.session_id,incLabel(viewId(e))]);
    }
    const csv=dataRows.map(row=>row.map(value=>'"'+String(value).replaceAll('"','""')+'"').join(',')).join('\r\n');
    const download=create(panel,'a','下载车辆观测记录 CSV');
    download.id='inc-vehicles-csv';
    download.href='data:text/csv;charset=utf-8,'+encodeURIComponent('\uFEFF'+csv);
    const range=selected.length===1?selected[0].session_id:
      selected[0].session_id+'_'+selected.at(-1).session_id+'_'+selected.length+'-sessions';
    download.download=range+'-vehicles.csv';
  }
  renderVehicles();
  window.addEventListener('map-sources-changed',renderVehicles);
  // Discoveries can lie outside every historical polygon. Keep an independent
  // way to reach their images, even when the default layers show only the base.
  const areas=incrementalPeriods.flatMap(i=>i.events.filter(e=>e.area_status));
  if(areas.length){
    const routes=create(document.querySelector('.layout .layers'),'details','');
    routes.id='inc-areas';
    panel.before(routes);
    const ids=new Set(areas.map(e=>e.area_id));
    const revisits=areas.filter(e=>e.area_status==='revisit').length;
    create(routes,'summary','全部期次 · 扩图 '+ids.size+' 区 · 复访 '+revisits+' 次');
    const areaLabels=new Map([...ids].map((id,n)=>[id,'扩图区 '+pad(n)]));
    for(const e of areas){
      const row=create(routes,'button','','memory-record');
      row.type='button';
      row.dataset.areaEvent=e.id;
      create(row,'b',areaLabels.get(e.area_id)+' · '+e.label+incPhaseSuffix(viewId(e)));
      create(row,'div',incStamp(viewId(e)).slice(0,5)+' '+e.time_label);
      create(row,'span','切换到本期并查看现场 ↗');
      row.onclick=()=>{
        window.setMapSources({[incKeys.get(viewId(e))]:true});
        if(use3D)show2D();
        if(!eventsOn.checked)eventsOn.click();
        selectEvent(e);
      };
    }
  }
  // Resolve incremental IDs once, using the same records as the markers.
  for (const d of data) for(const h of d.history) {
    if(!incKeys.has(viewId(h)))continue;
    h.objects=h.objects.map(ref=>{
      const o=objects.get(ref.incremental_id);
      return {...ref,entity_kind:o.entity_kind,entity_id:o.memory_entity_id||o.id,
              name:o.safety.name_zh,frame:o.frame,text:o.safety.description_zh,position_m:o.position};
    });
    h.episodes=h.episodes.map(ref=>{
      const e=eventsById.get(ref.incremental_id);
      const status=e.area_status?'area_'+e.area_status:
        e.is_model_change?'pending':e.is_zone_event?'zone':e.vehicle_type?e.event_type:'activity';
      return {...ref,kind:'Episode',id:e.id,status,time:e.time_label,
              change_type:e.change_type,text:e.summary_zh,position_m:e.position};
    });
  }
  function currentRows(i){
    const place = places[i].place_id;
    const objects = latestRecords.filter(o=>o.place_id===place).map(o=>({
      incremental_id:o.id, entity_kind:o.entity_kind, entity_id:o.memory_entity_id, name:o.class_zh,
      frame:o.frame, text:o.safety.description_zh, position_m:o.position, current:true, adjacent:o.adjacent
    }));
    const episodes = eventsOn.checked ? periodEvents().filter(e=>e.place_id===place).map(e=>({
      kind:'Episode', id:e.id, status:e.status, label:e.index+' · '+e.label+' · '+e.record_status,
      time:e.time_label, change_type:e.change_type, text:e.summary_zh, position_m:e.position
    })) : [];
    return [{...eventPatrol,objects,episodes}];
  }
  const rows=i=>currentMode ? currentRows(i) : data[i].history.filter(h=>{
    const src=window.__MAP_SOURCES__;
    if(incKeys.has(viewId(h)))return src[incKeys.get(viewId(h))];
    if(h.session_id==='20260813_152548')return src.p1;
    return h.session_id==='20260827_151638' && (src.p2 || src.v4);
  });
  const describe={pending:'待核记录',legacy_import:'历史导入',evidence_rechecked:'证据复核',prior_human_correction:'人工修订',
    zone:'施工区',activity:'人物活动 · 待核',vehicle_sighting:'车辆出现 · 移动待核',dynamic_object_motion:'车辆移动',
    area_confirmed:'首次扩图',area_revisit:'扩图区域复访'};
  function open(r){
    if(r.kind==='Episode')return openEventZoom(eventsById.get(r.id));
    if(r.current){
      if(!objectsOn.checked)objectsOn.click();
      return selectObject(r.incremental_id,false);
    }
    if(r.incremental_id){
      const object=objects.get(r.incremental_id);
      return isParking(object) ? openRecordingObject(object) : openObjectZoom(object);
    }
    if(r.entity_kind==='group'){
      const group=periodViews[r.session_id]?.object_ids.map(id=>objects.get(String(id)))
        .find(o=>o.memory_entity_id===r.entity_id && o.group_members?.length);
      if(group)return openRecordingObject(group,r.session_id);
    }
    openObjectZoom({index:r.entity_id.slice(-10),class_name:r.name,frame:r.frame,frame_url:r.url,box:r.box,crop:r.url});
  }
  function record(parent,r){
    const b=create(parent,'button','','memory-record'),edge=r.adjacent?' · 分区旁':r.ambiguous?' · 边界附近':'';
    if(r.kind==='Episode'){
      create(b,'b',r.label || (r.change_type?'跨期变化 · ':'')+(describe[r.status]||r.status)+edge,r.status==='pending'?'pending':r.change_type?'change':'');
      if(r.time)create(b,'span',r.time+'（北京时间）');
      create(b,'div',r.text);create(b,'span',r.change_type?'查看事件原图和前后证据 ↗':'查看事件证据 ↗');
    }else{
      create(b,'b',r.name+(r.status==='pending'?' · 身份待核':'')+edge,r.status==='pending'?'pending':'');
      create(b,'div',r.text.startsWith(r.name)?r.text.slice(r.name.length).trim():r.text);
      const label=r.incremental_id?'#'+objects.get(r.incremental_id).index:r.entity_id.slice(-10);
      create(b,'span','原帧 '+r.frame+' · '+label+' ↗');
    }
    b.onclick=()=>open(r);
    b.onmouseenter=()=>{window.placeHover=r.position_m;scheduleFlat()};
    b.onmouseleave=()=>{window.placeHover=null;scheduleFlat()};
  }
  function render(){
    if(!toggle.checked)return;
    list.replaceChildren();answer.replaceChildren();window.placeHover=null;
    create(list,'h3','地点索引');
    create(list,'small',currentMode ? (eventsOn.checked ? '当前物体 / 第 '+eventPatrol.seq_no+' 期事件' : '当前物体数') : '右侧数字为所选录制的物体或组 / 事件');
    places.forEach((place,i)=>{
      const b=create(list,'button','',current===i?'active':'');
      create(b,'b',pad(i));create(b,'span',placeTitle(place));
      const r=rows(i);
      const entries=r.flatMap(h=>h.objects);
      const groups=currentMode ? entries.filter(o=>o.entity_kind==='group').length : 0;
      create(b,'small',(entries.length-groups)+(groups?' + '+groups+'组':'')+
        (currentMode && !eventsOn.checked?'':' / '+r.flatMap(h=>h.episodes).length));
      b.onclick=()=>choose(i);
    });
    const p=places[current], history=rows(current), entries=history.flatMap(h=>h.objects);
    create(answer,'h2',pad(current)+'  '+placeTitle(p));
    if(window.__MAP_SOURCES__?.v4) {
      create(answer,'p','地点历史按录制日期统计。实时模型的变化告警单独列在地图下方。','muted');
    }
    const unique=kind=>new Set(entries.filter(o=>o.entity_kind===kind).map(o=>o.incremental_id||o.entity_id)).size;
    const events=history.flatMap(h=>h.episodes);
    const adjacent=entries.filter(o=>o.adjacent).length;
    const currentCount=unique('object')+' 个当前物体'+(adjacent?'（含分区旁 '+adjacent+' 个）':'')
        +(unique('group')?' · 两轮车停车区 '+unique('group')+' 组':'');
    const total=currentMode
      ? currentCount+(eventsOn.checked?' · 第 '+eventPatrol.seq_no+' 期 '+events.length+' 条事件':'')
      : unique('object')+' 个单体 · '+unique('group')+' 个组 · '+events.length+' 条事件';
    create(answer,'p',total+'。'+[...new Set(entries.map(o=>o.name))].join('、')+(events.some(e=>e.status==='pending')?'。含待核事件。':''),'memory-total');
    const qaSessions=[...new Set(history.map(h=>h.session_id))];
    if(qaSessions.length){
      const link=create(answer,'a','就此地点提问 ↗');
      link.href='/guide/qa.html?place_id='+encodeURIComponent(p.place_id)+(!currentMode && qaSessions.length===1?'&session_id='+qaSessions[0]:'');
    }
    const selected=selectedIncrementals();
    for(const inc of selected){
      const outside=inc.outside_places;
      if(outside && (outside.objects || outside.events)){
        create(list,'small',`${incStamp(viewId(inc))} 另有 ${outside.objects} 个轨迹或组、${outside.events} 条事件未落入地区范围，可在地图和列表查看。`);
      }
    }
    for(const h of history){
      if(currentMode){
        const currentObjects=create(answer,'details','');
        create(currentObjects,'summary',currentCount);
        currentObjects.open=!eventsOn.checked;
        h.objects.forEach(o=>record(currentObjects,o));
        if(eventsOn.checked){
          create(answer,'h3','第 '+eventPatrol.seq_no+' 期 · '+eventPatrol.stamp+' · '+h.episodes.length+' 条事件','memory-period');
          h.episodes.forEach(e=>record(answer,e));
        }
        continue;
      }
      const sid=h.session_id;
      const title=incStamp(viewId(h))+incPhaseSuffix(viewId(h))||sid.slice(4,6)+'-'+sid.slice(6,8);
      create(answer,'h3',title+'　'+h.objects.length+' 个物体或组 · '+h.episodes.length+' 条事件','memory-period');
      create(answer,'small',h.coverage?h.coverage.frames+' 帧'+(h.coverage.source==='reference'?'底图关键帧':'定位'):'未提供覆盖记录');
      const objects=create(answer,'details','');
      create(objects,'summary',h.objects.length?'物体原图 · '+[...new Set(h.objects.map(o=>o.name))].join('、'):'未记录物体');
      h.objects.forEach(o=>record(objects,o));
      [...h.episodes].sort((a,b)=>Number(!!b.change_type)-Number(!!a.change_type)).forEach(e=>record(answer,e));
    }
    create(answer,'p',currentMode?'物体按当前地图位置归属，可点击查看历次观测。':'物体按观测当时的位置归属。边界附近需参照原图。','muted');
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
    // Include roadside margins at overview scale without losing a user's pan or zoom.
    const atOverview=flatView.x===fullView.x && flatView.y===fullView.y && flatView.scale===fullView.scale;
    fullView=fitRotatedView();
    if(atOverview)flatView={...fullView};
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
  window.addEventListener('map-sources-changed',render);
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
  }else if(location.hash==='#v4' && !window.__MAP_SOURCES__?.v4)window.setMapSources?.({p1:false,p2:false,v4:true},false);
  else if(['#areas','#memory'].includes(location.hash)||idFromURL>=0){
    objectsOn.checked=eventsOn.checked=true;
    refreshHistoryPanels();layers();
    switchLayer(true);
  }
})();
