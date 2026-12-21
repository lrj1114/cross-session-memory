'use strict';

// The renderer uses one orthographic transform for drawing, hit testing and citations.
// Object geometry is a set of category symbols. Only their XY anchors are measured.
const routeColors = ['#3571ff', '#04a88c', '#bb6aea', '#e48138'];
const compactName = row => row.name.replace(/（区域\d+）$/, '');
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));

class PatrolMap {
  constructor(data, select) {
    this.data = data;
    this.select = select;
    this.canvas = $('scene');
    this.ctx = this.canvas.getContext('2d');
    this.layers = {areas:true, objects:true, routes:true, events:false};
    const layerNames = {areas:'区域边界与名称', objects:data.current_objects ? '当前物体' : '记忆物体', routes:'巡逻轨迹', events:'事件位置与施工范围'};
    if (data.events.some(e => e.class_name === 'new_area')) {
      this.layers.exploration = true;
      layerNames.exploration = '新区域探索与复访';
    }
    this.visibleRoutes = new Set((data.current_objects ? data.sessions.slice(-1) : data.sessions).map(s => s.session_id));
    this.eventSession = '';
    this.objects = data.current_objects ? [...data.current_objects,...(data.current_parking || [])]
      : [...new Map(data.observations.map(o => [o.entity_id, o])).values()];
    this.pointers = new Map();
    this.labels = new Map();
    this.top = false;
    this.zoom = 1;
    this.pan = [0, 0];
    this.bounds = data.places.flatMap(p => p.polygon_xy.length ? p.polygon_xy : [[p.x,p.y]]);
    if (!this.bounds.length) this.bounds = [...data.events, ...this.objects].map(r => [r.x,r.y]);
    for (const s of data.sessions) {
      for (const p of s.route) this.bounds.push(p);
    }
    if (!this.bounds.length) this.bounds.push([0,0]);
    for (const p of data.places) {
      const el = button($('map-labels'), '', () => select(p), 'map-label');
      el.dataset.id = p.id;
      make(el, 'b', p.code.slice(1));
      make(el, 'span', compactName(p));
      el.title = p.name;
      this.labels.set(p.id, el);
    }
    for (const [k, name] of Object.entries(layerNames)) {
      const row = make($('layer-menu'), 'label', '');
      const input = make(row, 'input', '');
      input.type = 'checkbox';
      input.checked = this.layers[k];
      if (k==='events') this.eventsToggle = input;
      if (k==='exploration') this.areaToggle = input;
      input.onchange = () => {
        this.layers[k] = input.checked;
        if (k==='events' && !input.checked && $('event-session').value) {
          $('event-session').value = '';
          $('event-session').onchange();
        }
        $('legend').hidden = !this.layers.routes;
        this.paint();
      };
      make(row, 'span', name);
    }
    const routeButtons = new Map();
    data.sessions.forEach((s, i) => {
      const b = button($('legend'), '', event => {
        if (event.shiftKey) {
          const onlyThis = this.visibleRoutes.size === 1 && this.visibleRoutes.has(s.session_id);
          this.visibleRoutes = new Set(onlyThis ? routeButtons.keys() : [s.session_id]);
        } else if (!this.visibleRoutes.delete(s.session_id)) this.visibleRoutes.add(s.session_id);
        for (const [id, control] of routeButtons) {
          control.setAttribute('aria-pressed', this.visibleRoutes.has(id));
        }
        this.paint();
      });
      routeButtons.set(s.session_id,b);
      b.style.setProperty('--route', routeColors[i % routeColors.length]);
      b.setAttribute('aria-pressed', this.visibleRoutes.has(s.session_id));
      b.title = s.date + ' · ' + s.route.length + ' 个定位点，点击切换轨迹，Shift + 点击单独查看或恢复全部';
      make(b, 'i', '');
      make(b, 'span', '第 ' + s.seq_no + ' 次巡逻');
    });
    if (data.current_objects) $('legend').scrollLeft = $('legend').scrollWidth;
    $('layers').onclick = () => this.menu($('layer-menu').hidden);
    document.addEventListener('pointerdown', e => {
      if (!e.target.closest('#layers,#layer-menu')) this.menu(false);
    });
    $('zoom-in').onclick = () => this.scale(1.35);
    $('zoom-out').onclick = () => this.scale(1/1.35);
    $('reset').onclick = () => this.reset();
    $('flat').onclick = () => this.view(true);
    $('spatial').onclick = () => this.view(false);
    this.gestures();
    this.resize();
    new ResizeObserver(() => this.resize()).observe(this.canvas);
  }

  menu(open) {
    $('layer-menu').hidden = !open;
    $('layers').setAttribute('aria-expanded', open);
  }

  resize() {
    const {clientWidth:w,clientHeight:h} = this.canvas;
    if (!w || !h) return;
    this.w = w;
    this.h = h;
    const ratio = Math.max(devicePixelRatio, 1);
    this.canvas.width = Math.round(w * ratio);
    this.canvas.height = Math.round(h * ratio);
    this.ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    this.fit();
    if (this.focused) this.center(this.focused);
    // Setting canvas dimensions clears the bitmap. Redraw in the same frame.
    cancelAnimationFrame(this.scheduled);
    this.draw();
  }

  fit() {
    const angle = (this.top ? 30 : 14) * Math.PI/180;
    this.c = Math.cos(angle);
    this.s = Math.sin(angle);
    this.tilt = this.top ? 1 : clamp(this.w < 550 ? .76 : 1.52*this.h/this.w, .5, .68);
    const xy = this.bounds.map(([x,y]) => this.rotate(x,y));
    const span = i => {
      let lo = Infinity, hi = -Infinity;
      for (const p of xy) { lo = Math.min(lo, p[i]); hi = Math.max(hi, p[i]); }
      return [lo, hi];
    };
    const [left,right] = span(0), [upper,lower] = span(1);
    this.origin = [(left+right)/2, (upper+lower)/2];
    const available = this.w < 550 ? this.w-48 : this.w-116;
    this.unit = Math.max(.1, Math.min(available/Math.max(1,right-left), (this.h-86)/Math.max(1,lower-upper)));
    this.paint();
  }

  rotate(x,y) { return [x*this.c-y*this.s, -(x*this.s+y*this.c)*this.tilt]; }

  project(x,y) {
    const [u,v] = this.rotate(x,y), a = this.unit*this.zoom;
    return [this.w/2 + (u-this.origin[0])*a + this.pan[0], this.h/2 + (v-this.origin[1])*a + this.pan[1]];
  }

  reset() {
    this.pan = [0,0];
    this.zoom = 1;
    this.paint();
  }

  view(top) {
    if (this.top === top) return;
    this.top = top;
    $('flat').setAttribute('aria-pressed', top);
    $('spatial').setAttribute('aria-pressed', !top);
    this.fit();
    if (this.focused) this.center(this.focused);
    else this.reset();
  }

  center(row) {
    this.zoom = Math.max(1.6, this.zoom);
    const [x,y] = this.project(row.x,row.y);
    this.pan[0] += this.w/2-x;
    this.pan[1] += this.h/2-y;
    this.paint();
  }

  show(target, focused, center) {
    this.target = target;
    this.focused = focused;
    this.activeArea = focused ? focused.place_id : (target.kind ? target.place_id : target.id);
    $('hover').hidden = true;
    if (center) this.center(focused || target);
    else this.paint();
  }

  scale(factor, x=this.w/2, y=this.h/2) {
    const old = this.zoom;
    this.zoom = clamp(old*factor, .65, 10);
    this.pan[0] += (x-this.w/2-this.pan[0])*(1-this.zoom/old);
    this.pan[1] += (y-this.h/2-this.pan[1])*(1-this.zoom/old);
    this.paint();
  }

  gestures() {
    const el = this.canvas, ps = this.pointers;
    const point = e => {
      const r = el.getBoundingClientRect();
      return [e.clientX-r.left, e.clientY-r.top];
    };
    const distance = () => {
      const [a,b] = [...ps.values()];
      return Math.max(1,Math.hypot(a[0]-b[0],a[1]-b[1]));
    };
    el.addEventListener('wheel', e => {
      e.preventDefault();
      $('hover').hidden = true;
      this.scale(Math.exp(-clamp(e.deltaY*(e.deltaMode ? 15 : 1),-160,160)*.0025), ...point(e));
    }, {passive:false});
    el.onkeydown = e => {
      const arrows = {ArrowUp:[0,50], ArrowDown:[0,-50], ArrowLeft:[50,0], ArrowRight:[-50,0]};
      if (e.key in arrows) {
        e.preventDefault();
        this.pan = this.pan.map((v,i) => v+arrows[e.key][i]);
        this.paint();
      } else if (['+','=','-'].includes(e.key)) this.scale(e.key==='-' ? .8 : 1.25);
      else if (e.key === 'Home') this.reset();
    };
    el.onpointerdown = e => {
      if (e.button !== 0) return;
      el.setPointerCapture(e.pointerId);
      ps.set(e.pointerId, point(e));
      this.start = point(e);
      this.drag = ps.size>1;
      $('hover').hidden = true;
    };
    el.onpointermove = e => {
      const [x,y] = point(e), old = ps.get(e.pointerId);
      if (!old) {
        const hit = this.hit(x,y);
        el.style.cursor = hit ? 'pointer' : 'grab';
        const tip = $('hover');
        tip.hidden = !hit;
        if (hit) {
          tip.textContent = hit.code + ' · ' + hit.name;
          tip.style.left = clamp(x+10,6,this.w-tip.offsetWidth-8)+'px';
          tip.style.top = Math.max(4,y-38)+'px';
        }
        return;
      }
      if (ps.size>1) {
        const prev = distance();
        ps.set(e.pointerId, [x,y]);
        const [a,b] = [...ps.values()];
        this.scale(distance()/prev,(a[0]+b[0])/2,(a[1]+b[1])/2);
      } else if (this.drag || Math.hypot(x-this.start[0],y-this.start[1])>4) {
        this.drag = true;
        el.style.cursor = 'grabbing';
        this.pan[0] += x-old[0];
        this.pan[1] += y-old[1];
        ps.set(e.pointerId,[x,y]);
        this.paint();
      }
    };
    el.onpointerleave = () => $('hover').hidden = true;
    el.onlostpointercapture = el.onpointercancel = e => ps.delete(e.pointerId);
    el.onpointerup = e => {
      if (!ps.delete(e.pointerId) || this.drag) return;
      const row = this.hit(...point(e));
      if (row) this.select(row);
    };
  }

  hit(x,y) {
    let min = Infinity;
    const hits = [];
    for (const m of this.markers) {
      const d = Math.hypot(x-m.x,y-m.y);
      if (d >= m.r || d>min) continue;
      if (d<min) hits.length=0;
      min=d;
      hits.unshift(m.row);
    }
    if (hits.length) {
      // A change event and its object may occupy exactly the same pixel.
      const current = hits.indexOf(this.focused || this.target);
      return hits[(current+1)%hits.length];
    }
    const ctx = this.ctx;
    ctx.save();
    ctx.resetTransform();
    const hit = this.areas.find(a => ctx.isPointInPath(a.path,x,y));
    ctx.restore();
    return hit?.row;
  }

  line(points, color, width, dash=[]) {
    if (!points.length) return;
    const ctx = this.ctx;
    ctx.beginPath();
    for (const [x,y] of points) ctx.lineTo(x,y);
    ctx.lineJoin = 'round';
    ctx.lineCap = 'round';
    ctx.setLineDash(dash);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
    ctx.setLineDash([]);
  }

  polygon(points, fill, edge, width=1) {
    const p = new Path2D();
    for (const [x,y] of points) p.lineTo(x,y);
    p.closePath();
    const ctx = this.ctx;
    ctx.fillStyle = fill;
    ctx.fill(p);
    if (edge) {
      ctx.lineWidth = width;
      ctx.strokeStyle = edge;
      ctx.stroke(p);
    }
    return p;
  }

  dot(x,y,r,color,edge=null,weight=1) {
    const ctx = this.ctx;
    ctx.beginPath();
    ctx.arc(x,y,r,0,2*Math.PI);
    ctx.fillStyle = color;
    ctx.fill();
    if (edge) {
      ctx.strokeStyle = edge;
      ctx.lineWidth = weight;
      ctx.stroke();
    }
  }

  grid() {
    const step = this.zoom < 2 ? 10 : this.zoom < 5 ? 5 : 2;
    const [cx,cy] = this.project(0,0);
    const size = this.unit*this.zoom;
    const du = (this.w/2-cx)/size, dv = (this.h/2-cy)/(size*this.tilt);
    const x = Math.round((du*this.c-dv*this.s)/step)*step;
    const y = Math.round((-du*this.s-dv*this.c)/step)*step;
    const dist = Math.hypot(this.w, this.h/this.tilt)/size;
    for (let k=-Math.ceil(dist/step); k<=dist/step; k++) {
      const d = k*step;
      this.line([this.project(x+d,y-dist),this.project(x+d,y+dist)], '#92b2dc35', .9);
      this.line([this.project(x-dist,y+d),this.project(x+dist,y+d)], '#92b2dc35', .9);
    }
  }

  ground() {
    const ctx = this.ctx;
    const cells = this.data.places.map(row => ({
      row, pts:row.polygon_xy.map(xy => this.project(...xy)),
      active:row.id === this.activeArea,
    }));
    const depth = this.top ? 0 : Math.min(16, this.unit*this.zoom*2.5);
    const colors = [
      ['#d7e9ff','#bfd9fb','#87aad6'], ['#cff2e7','#b5e3de','#70b2ad'],
      ['#e3e5ff','#d5d6fa','#a0a4da'], ['#d2eeff','#c0e2f6','#88b9d4'],
      ['#e2edff','#c9ddfa','#91b1d8'], ['#dcf1eb','#bee7de','#76baae'],
    ];
    for (const [i,cell] of cells.entries()) {
      const {pts,active} = cell;
      if (!pts.length) continue;
      const [a,b,edge] = active ? ['#c5e2ff','#92befd','#437bed'] : colors[i%colors.length];
      const ys = pts.map(p => p[1]);
      const g = ctx.createLinearGradient(0,Math.min(...ys),0,Math.max(...ys));
      g.addColorStop(0,a);
      g.addColorStop(1,b);
      cell.fill = g;
      cell.edge = edge;
      if (!depth) continue;
      ctx.save();
      ctx.shadowColor = '#36599042';
      ctx.shadowBlur = 16;
      ctx.shadowOffsetY = 8;
      this.polygon(pts.map(([x,y])=>[x,y+depth]),edge,edge);
      ctx.restore();
      for (let j=0;j<pts.length;j++) {
        const [x,y] = pts[j], [u,v] = pts[(j+1)%pts.length];
        const side = [[x,y],[u,v],[u,v+depth],[x,y+depth]];
        this.polygon(side,edge,edge);
        if (v>y) this.polygon(side,'#ffffff47');
        this.line([[x,y+depth*.65],[u,v+depth*.65]], '#ffffff69',.7);
      }
    }
    for (const {row,pts,fill,edge,active} of cells.sort((a,b) => a.active-b.active)) {
      if (!pts.length) continue;
      const path = this.polygon(pts,fill,'#ffffffee',3);
      ctx.strokeStyle = active ? '#2466fa' : edge;
      ctx.lineWidth = active ? 2.3 : .9;
      ctx.stroke(path);
      this.areas.unshift({row,path});
    }
  }

  routes() {
    const paths = this.data.sessions.flatMap((s,i) => {
      if (!this.visibleRoutes.has(s.session_id)) return [];
      const cuts = [0, ...(s.route_breaks || []), s.route.length];
      return cuts.slice(1).map((end,j) => ({
        i, pts:s.route.slice(cuts[j],end).map(p => this.project(...p))
      }));
    });
    const width = clamp(this.unit*this.zoom*.56,2,5);
    const focus = this.focused?.class_name === 'new_area'
      ? this.data.sessions.findIndex(s => s.session_id === this.focused.session_id) : -1;
    if (focus >= 0) paths.sort((a,b) => (a.i===focus) - (b.i===focus));
    for (const {pts} of paths) this.line(pts,'#ffffffaa',width*3);
    for (const {i,pts} of paths) {
      const color = routeColors[i%routeColors.length];
      if (focus >= 0 && i!==focus) {
        this.line(pts,color+'30',width*.7);
        continue;
      }
      this.line(pts,color,width,i%2 ? [width*2.3,width*2] : []);
      if (i%2) continue;
      let along = 0;
      for (let j=1;j<pts.length;j++) {
        const [x,y] = pts[j], [a,b] = pts[j-1];
        along += Math.hypot(x-a,y-b);
        if (along < 102) continue;
        along = 0;
        const ctx = this.ctx;
        ctx.save();
        ctx.translate(x,y);
        ctx.rotate(Math.atan2(y-b,x-a));
        this.polygon([[-4,-4],[5,0],[-4,4],[-2,0]],color,'#fff',1);
        ctx.restore();
      }
    }
  }

  // Small schematic solids make sparse categories recognizable even when zoomed out.
  model(o,x,y,size) {
    const ctx = this.ctx;
    const flat = this.top;
    ctx.save();
    ctx.translate(x,y);
    ctx.scale(size,size);
    const rect = (a,b,w,h,c) => { ctx.fillStyle=c; ctx.fillRect(a,b,w,h); };
    const box = (w,d,h,top,front,side,level=0) => {
      h = flat ? 0 : h;
      const pts = [[-w-d,d-w*.4],[-w+d,-d-w*.4],[w+d,-d+w*.4],[w-d,d+w*.4]];
      const roof = pts.map(([u,v])=>[u,v-h]);
      ctx.save();
      ctx.translate(0,flat?0:-level);
      if (!flat) {
        this.polygon([pts[0],pts[3],roof[3],roof[0]],front);
        this.polygon([pts[3],pts[2],roof[2],roof[3]],side);
      }
      this.polygon(roof,top,'#ffffffb0',.45);
      ctx.restore();
    };
    ctx.fillStyle = '#28589430';
    ctx.beginPath();
    ctx.ellipse(1,1,5,2.4,0,0,Math.PI*2);
    ctx.fill();
    switch(o.class_name) {
      case 'building':
      case 'door': {
        const w = o.class_name === 'door' ? 4 : 10;
        const h = o.class_name === 'door' ? 9 : 16;
        box(w,w*.48,h,'#fafdff','#80acdb','#4b75ab');
        if (!flat) {
          for(let i=1;i<h;i+=4) this.line([[-w*1.48,w*.08-i],[w*.52,w*.88-i],[w*1.48,-w*.08-i]],'#d9efff',.95);
          for(let j=-w*1.48;j<w*.52;j+=3) this.line([[j,j*.4+w*.67],[j,j*.4+w*.67-h]],'#d9efff',.6);
        }
        box(w*.8,w*.36,.7,'#cedef2','#aec8eb','#87abce',h);
        break;
      }
      case 'tree':
        if(!flat) rect(-1,-9,2,9,'#75655a');
        this.dot(0,flat?0:-10,5,'#148871');
        this.dot(-1,flat?-1:-12,4.5,'#37b38a');
        this.dot(-1.8,flat?-2:-14,3,'#6ad7a3');
        break;
      case 'car':
      case 'bus': {
        const bus = o.class_name === 'bus', w = bus?10:5.6;
        box(w,2.6,3.3,bus?'#308bed':'#ffffff',bus?'#1361c0':'#829ac0','#46648a');
        box(w-1,2.2,bus?5:2.5,'#fbfdff','#486689','#304e75',3.3);
        if (!flat) for (const t of [-.65,.58]) this.dot(w*t-2,w*t*.4+2,1.3,'#29496d');
        break;
      }
      case 'traffic_cone':
        box(2.7,1.9,.7,'#f97429','#c75215','#ea500f');
        if (flat) this.dot(0,0,1.5,'#ff9c38','#fff');
        else {
          this.polygon([[-2,0],[0,-7],[2,0]],'#ff8925');
          rect(-1.25,-3.8,2.5,1.2,'#fff');
        }
        break;
      case 'lamp_post':
      case 'pillar':
        if (flat) this.dot(0,0,2.4,'#6f8db4','#fff');
        else {
          rect(-.85,-11,1.7,11,'#698bb3');
          if (o.class_name === 'lamp_post') box(2.3,1,1.6,'white','#abc4da','#6684aa',11);
        }
        break;
      case 'sign':
      case 'temporary_sign':
        if (!flat) rect(-.65,-6,1.3,6,'#5e7598');
        box(2.6,flat?1.7:.6,3.8,'#fff',o.class_name==='sign'?'#5387d5':'#f6a631','#5472a3',4);
        break;
      case 'drain_grate': box(2.5,1.6,.5,'#92a6bc','#536b8a','#65768a'); break;
      case 'bench': box(4.5,1.6,2.5,'#ffc381','#b97351','#ab6742'); break;
      case 'railing':
      case 'barrier': box(5,.9,3.2,'#fff','#ec9753','#ba7956'); break;
      case 'fire_cabinet': box(2.7,1.8,6,'#ff9a8d','#f65150','#b32e41'); break;
      case 'cart': box(3.6,2.2,4.8,'#74d0ff','#2781ef','#224caa'); break;
      default: box(2.4,1.8,4,'#ffdb78','#f0992f','#c67519');
    }
    ctx.restore();
  }

  positions() {
    const size = clamp(.23*this.unit*Math.sqrt(this.zoom),.78,2.6);
    if (this.layers.objects) {
      const pts = this.objects.map(latest => {
        const row = !this.data.current_objects && this.target?.entity_id===latest.entity_id ? this.target : latest;
        return {row, pos:this.project(row.x,row.y)};
      });
      for (const {row,pos:[x,y]} of pts.sort((a,b)=>a.pos[1]-b.pos[1])) {
        if (x<-40||x>this.w+40||y<-40||y>this.h+60) continue;
        if (row.class_name==='two_wheeler_parking') {
          this.dot(x,y,10,'#006c76','#fff',2);
          this.ctx.save();
          this.ctx.font = 'bold 13px sans-serif';
          this.ctx.textAlign = 'center';
          this.ctx.fillStyle = '#fff';
          this.ctx.textBaseline = 'middle';
          this.ctx.fillText('P',x,y+1);
          this.ctx.restore();
          this.markers.push({row,x,y,r:11});
          continue;
        } else if (row.entity_kind==='group') this.dot(x,y,4,'#ffac34','#fff',1.6);
        else this.model(row,x,y,size);
        const h = this.top ? 0 : ({building:8, tree:10,door:6,sign:6,temporary_sign:6}[row.class_name] || 2);
        this.markers.push({row,x,y:y-h*size,r:Math.max(6,size*(h>=8 ? 9 : 5))});
      }
    }
    for (const row of this.data.events) {
      if (this.eventSession && row.session_id !== this.eventSession) continue;
      const area = row.class_name === 'new_area';
      if (!(area ? this.layers.exploration : this.layers.events) && row.id!==this.focused?.id) continue;
      if (row.footprint_xy.length) this.polygon(row.footprint_xy.map(p=>this.project(...p)), '#ff9b303d','#f68221',1.5);
      const [x,y] = this.project(row.x,row.y);
      this.dot(x,y,area ? 7 : 4.5,area ? '#1452be' : '#f66635','#fff',1.6);
      this.markers.push({row,x,y,r:7});
    }
  }

  captions() {
    const selected = this.focused || (this.target?.kind && this.target);
    const boxes = [];
    if (selected) {
      const [x,y] = this.project(selected.x,selected.y);
      this.dot(x,y,16,'#346dfe33','#316eff',1.5);
      this.dot(x,y,6,'#225bff','white',2);
      const note = $('location-note');
      note.hidden = x<0||y<0||x>this.w||y>this.h;
      note.textContent = selected.code+' · '+selected.name;
      note.style.left = x+'px';
      note.style.top = y+'px';
      boxes.push([x-68,y-55,136,74]);
    } else $('location-note').hidden = true;
    const compact = this.w<550;
    for (const p of this.data.places) {
      const el = this.labels.get(p.id);
      const [x,y] = this.project(p.x,p.y);
      const active = p.id === this.activeArea;
      el.classList.toggle('active',active);
      el.hidden = !this.layers.areas || x<0 || x>this.w || y<0 || y>this.h;
      if (el.hidden) continue;
      const w = el.offsetWidth, h = el.offsetHeight;
      // Try both sides of the point as well as above/below. Penalise
      // occluded objects, crossing leaders and long detours on narrow screens.
      const sign = y<this.h*.46 ? -1 : 1, side = x<this.w/2 ? -1 : 1;
      const offsets = [[0,sign*42],[0,-sign*38],[side*(w/2+20),0],[-side*(w/2+20),0],
        [side*27,sign*32],[-side*27,sign*32],[0,sign*71],[0,-sign*69]];
      let top, left, score = Infinity;
      for (const [dx,dy] of offsets) {
        const l = clamp(x+dx-w/2,6,this.w-w-6);
        const t = y+dy-h/2;
        if (t<5 || t+h>this.h-5 || (t<52 && (l<(compact?50:155) || l+w>this.w-212))
          || (t+h>this.h-48 && l<220) || (l+w>this.w-55 && t+h>this.h-128)) continue;
        if (boxes.some(([a,b,u,v]) => l+w+4>a && l<a+u+4 && t+h+3>b && t<b+v+3)) continue;
        if (!dy && x>l-8 && x<l+w+8) continue;
        let cost = Math.abs(dx)*.35+Math.abs(dy-sign*42)*.2;
        for (const m of this.markers) {
          if (m.x>l-4 && m.x<l+w+4 && m.y>t-4 && m.y<t+h+4) cost+=10;
        }
        if (cost<score) {
          score=cost;
          left=l;
          top=t;
        }
      }
      if (top === undefined) { el.hidden=true; continue; }
      el.style.transform = 'translate('+left+'px,'+top+'px)';
      boxes.push([left,top,w,h]);
      const color = active ? '#215ef3' : '#728bb0';
      this.line([[x,y],[left+w/2,top+h/2]],color,active?2:1.2);
      this.dot(x,y,active?6:compact?3:4,color,'white',1.8);
    }
  }

  paint() {
    if (this.scheduled) return;
    this.scheduled = requestAnimationFrame(() => this.draw());
  }

  draw() {
    this.scheduled = null;
    this.ctx.clearRect(0,0,this.w,this.h);
    this.areas = [];
    this.markers = [];
    this.grid();
    if (this.layers.areas) this.ground();
    if (this.layers.routes) this.routes();
    this.positions();
    this.captions();
  }
}
