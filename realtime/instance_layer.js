  // Geometry is always projected from the measured points. An enclosing
  // rectangle has a clickable title but no selectable synthetic center.
  const frameToggle = document.getElementById('layer-group-boxes');
  const groupMenu = document.getElementById('v4-group-menu');
  let groupHits = [];
  const unit = g => g.class_name === 'temporary_sign' && g.subtype !== 'reflective_post' ? '块' : '个';
  const groupMembers = g => g.member_track_ids.map(id => tracksById.get(id)).filter(Boolean);
  const groupCaption = g => g.name+' · '+g.member_track_ids.length+' '+unit(g);
  // A rope can turn onto a post outside the cone group, or stop at a gap
  // within the group. Form pairs before filtering so hidden points never get skipped over.
  const ropePaths = (V4.rope_paths || []).map(path => path.track_ids.map(id => tracksById.get(id)));
  const ropePairs = ropePaths.flatMap(path => path.slice(1).map((t,i) => [path[i],t]));
  let ropeLinks = [];
  function updateRopeLinks() {
    ropeLinks = mapSources.v4 ? ropePairs.filter(([a,b]) =>
      visibleMarkers.includes(a) && visibleMarkers.includes(b)) : [];
    document.getElementById('rope-legend').hidden = !ropeLinks.length;
  }
  function drawRopeLinks(c) {
    if (!ropeLinks.length) return;
    c.save();
    c.beginPath();
    for (const [a,b] of ropeLinks) {
      c.moveTo(...projection2D(a.position_m));
      c.lineTo(...projection2D(b.position_m));
    }
    c.strokeStyle = '#fff';
    c.lineWidth = 3.5;
    c.stroke();
    c.setLineDash([6, 5]);
    c.strokeStyle = '#dc2646';
    c.lineWidth = 2.5;
    c.stroke();
    c.restore();
  }
  const focusMarker = t => {
    const members = t.group ? groupMembers(t.group) : [t];
    // Fit the rope ends too, without adding the posts to the cone group.
    const points = new Set(members.length ? members : [t]);
    for (const path of ropePaths) {
      if (path.some(p => members.includes(p)) && path.every(p => visibleMarkers.includes(p))) {
        path.forEach(p => points.add(p));
      }
    }
    const pts = Array.from(points, p => rotateWorld(p.position_m));
    const xs=pts.map(p=>p[0]), ys=pts.map(p=>p[1]);
    const x=(Math.min(...xs)+Math.max(...xs))/2, y=(Math.min(...ys)+Math.max(...ys))/2;
    const span = pts.length > 1 ? Math.max(1.8, 0.72*Math.max(Math.max(...xs)-Math.min(...xs),
      Math.max(...ys)-Math.min(...ys))+0.75) : (t.furniture_auto || t.furniture_reviewed || t.group_entity_id) ? 3 : 8;
    flatView=fitView([x-span,x+span,y-span,y+span]);
    scheduleFlat();
  };
  for (const marker of groupMarkers.values()) {
    if (marker.group.member_track_ids.length < 2) continue;
    const opt = document.createElement('option');
    opt.textContent=groupCaption(marker.group)+' · #'+marker.group.member_track_ids[0];
    opt.value=marker.track_id;
    groupMenu.append(opt);
  }
  frameToggle.onchange=()=>scheduleFlat();
  const incMenu = document.getElementById('inc-group-menu');
  function updateIncMenu(selected) {
    incGroups=currentMode ? (latestMap.groups || []) : selected.flatMap(i=>i.groups);
    incMenu.replaceChildren(new Option(currentMode ? '定位两轮车停车区…' : '定位增量物体组…',''));
    incMenu.hidden=!incGroups.length;
    for (const g of incGroups) {
      const label = (currentMode ? g.period_label : incStamp(viewId(g))) + ' · ' + g.index + ' · ' + g.name;
      incMenu.add(new Option(label+(isParking(g) ? ' · 帧 '+g.frame : ' · '+g.group_members.length+' 个成员'),g.id));
    }
  }
  incMenu.onchange=()=>{
    const group=objects.get(incMenu.value);
    if (!group || !incGroups.includes(group)) return;
    incMenu.selectedIndex=0;
    frameToggle.checked=true;
    $('object-scope').value='all';
    show2D();
    openRecordingObject(group);
  };
  groupMenu.onchange=()=>{
    const marker=groupMarkers.get(groupMenu.value);
    if (!marker) return;
    document.getElementById('v4-search').value='';
    for (const el of document.querySelectorAll('#v4-panel [id^=v4-filter-]')) {
      if (el.tagName==='SELECT') el.selectedIndex=0;
      else if (el.type==='search' || el.type==='text') el.value='';
    }
    frameToggle.checked=true;
    const objToggle=document.getElementById('layer-objects');
    if (objToggle) objToggle.checked=true;
    window.ensureV4SourceOn?.();
    filterV4Tracks(false);
    show2D();
    selectV4Marker(marker);
    focusMarker(marker);
    groupMenu.selectedIndex=0;
  };
  function drawMeasuredBounds(c,pts,focused) {
      const sx=pts.map(p=>p[0]), sy=pts.map(p=>p[1]);
      const x=sx.reduce((a,b)=>a+b)/pts.length, y=sy.reduce((a,b)=>a+b)/pts.length;
      let a=0,b=0;
      for(const [px,py] of pts){a+=(px-x)**2-(py-y)**2; b+=2*(px-x)*(py-y)}
      const theta=Math.atan2(b,a)/2, co=Math.cos(theta), si=Math.sin(theta);
      const u=pts.map(([px,py])=>(px-x)*co+(py-y)*si);
      const v=pts.map(([px,py])=>(py-y)*co-(px-x)*si);
      const left=Math.min(...u)-10, top=Math.min(...v)-10;
      const w=Math.max(...u)-left+10, h=Math.max(...v)-top+10;
      c.save();
      c.translate(x,y);
      c.rotate(theta);
      c.strokeStyle=focused?'#00788c':'#149ca5';
      c.fillStyle=focused?'rgba(4,154,168,.15)':'rgba(20,156,165,.065)';
      c.lineWidth=focused?2.5:1.7;
      c.fillRect(left,top,w,h);
      c.strokeRect(left,top,w,h);
      c.restore();
      return {sx,sy,x,w};
  }
  window.drawHistoryGroupFrames = (c, groups) => {
    if(!frameToggle.checked) return;
    if (incGroups.length && $('layer-objects').checked) {
      const visible = new Set(activePool());
      groups.push(...incGroups.filter(g=>!isParking(g) && historyMembers(g).every(o=>visible.has(o))));
    }
    for(const g of groups) {
      const members=historyMembers(g);
      if (members.length<2) continue;
      const pts=members.map(o=>projection2D(o.position));
      const focused=currentObject===g || members.includes(currentObject);
      const {sy,x,w}=drawMeasuredBounds(c,pts,focused);
      if(w<42 && !focused) continue;
      c.save();
      c.font='bold 12px system-ui,sans-serif';
      c.textAlign='center';
      const text=isParking(g) ? g.name+' · '+g.index+(currentMode?'':incPhaseSuffix(viewId(g)))
          : (g.name||g.safety?.name_zh||'物体组')+' · '+members.length+incPhaseSuffix(viewId(g));
      const y=Math.min(...sy)-38;
      const half=c.measureText(text).width/2+8;
      c.fillStyle='#0e7490';
      c.fillRect(x-half,y,half*2,20);
      c.fillStyle='white';
      c.fillText(text,x,y+14);
      c.restore();
      historyLabels.push({x,y,half,record:g});
    }
  };
  function drawGroupFrames(c, selected, hovered) {
    groupHits=[];
    if (!frameToggle.checked) return;
    const active=new Set(visibleMarkers);
    const positions=visibleMarkers.map(t=>projection2D(t.position_m));
    for (const marker of groupMarkers.values()) {
      const members=groupMembers(marker.group);
      if (members.length<2 || !members.every(t=>active.has(t))) continue;
      const pts=members.map(t=>projection2D(t.position_m));
      const focused=[selected,hovered].some(t=>t===marker || members.includes(t));
      const {sx,sy,x,w}=drawMeasuredBounds(c,pts,focused);
      if(w<42 && !focused) continue;
      const text=groupCaption(marker.group);
      c.font='bold 12px system-ui,sans-serif';
      const tw=c.measureText(text).width+16;
      const mid=Math.max(viewport.left+tw/2+2,Math.min(viewport.right-tw/2-2,x));
      const l=mid-tw/2, r=l+tw;
      if (Math.min(...sx)>viewport.right || Math.max(...sx)<viewport.left) continue;
      const above=Math.min(...sy)-41, below=Math.max(...sy)+18;
      const y0=[above,below,above-24,below+24].find(t=>t>viewport.top && t+21<viewport.bottom
        && !positions.some(([xx,yy])=>xx>=l-12&&xx<=r+12&&yy>=t-12&&yy<=t+33)
        && !groupHits.some(hit=>hit.r>=l&&hit.l<=r&&hit.y+24>=t&&hit.y<=t+24));
      if(y0==null) continue;
      c.save();
      c.fillStyle=focused?'#064452':'#0e7490';
      c.beginPath();
      c.roundRect(l,y0,tw,21,5);
      c.fill();
      c.fillStyle='#fff';
      c.textBaseline='middle';
      c.textAlign='center';
      c.fillText(text,mid,y0+11);
      c.restore();
      groupHits.push({l,r,y:y0,marker});
    }
  }
