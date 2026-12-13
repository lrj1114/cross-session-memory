#!/usr/bin/env python3
"""Build the two-period page using the archived GDINO/SAM2 layout and controls."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from recording_labels import label_recording_markup, label_recordings

HERE = Path(__file__).resolve().parent
BACKUP = HERE.parent / "viewer-backup/web-gdino-sam2/全期地图-20260813_152548-gdino-sam2版.html"
OUTPUT_NAME = "全期地图-20260813-0827-两期版.html"
TITLE = "园区 4D 记忆巡检 · 08-13 / 08-27"


def patch(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise ValueError(f"Unexpected backup template match count for {old[:100]!r}")
    return source.replace(old, new, 1)


def section(source: str, start: str, end: str, new: str) -> str:
    left = source.index(start)
    right = source.index(end, left)
    return source[:left] + new + source[right:]


def json_script(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def validate(data: dict) -> None:
    expected = {"all", "20260813_152548", "20260827_151638"}
    if set(data["session_views"]) != expected:
        raise ValueError("The new viewer expects all, 20260813_152548 and 20260827_151638 slices")
    for snapshot_name, pool_name in (("object_ids", "objects"), ("event_ids", "events")):
        ids = [str(item["id"]) for item in data[pool_name]]
        valid = set(ids)
        if len(ids) != len(valid):
            raise ValueError(f"Duplicate IDs in {pool_name}")
        for name, view in data["session_views"].items():
            current = [str(item) for item in view[snapshot_name]]
            if set(current) - valid or len(set(current)) != len(current):
                raise ValueError(f"Missing or duplicate references in {name}.{snapshot_name}")


def patch_object_hover(app: str) -> str:
    app = patch(app, "const initPool=activePool();", """function objectTitle(object) {
    const chinese = object.safety?.name_zh || object.class_zh;
    const english = object.safety?.name_en || object.class_name;
    const name = Array.from(new Set([chinese, english].filter(Boolean))).join(' / ') || '物体';
    return `${object.index ? `#${object.index} ` : ''}${name}`;
}

const initPool=activePool();""")
    app = patch(app, "text:initPool.map(o=>escape(o.safety?.name_zh||o.description).slice(0,240)),"
                "hovertemplate:'%{text}<extra>候选片段</extra>'",
                "text:initPool.map(o=>escape(objectTitle(o))),hovertemplate:'%{text}<extra></extra>'")
    app = patch(app, "text:[pool.map(o=>escape(o.safety?.name_zh||o.description).slice(0,240))]",
                "text:[pool.map(o=>escape(objectTitle(o)))]")
    app = patch(app, "hovermode:false,scene", "hovermode:'closest',scene")
    app = patch(app, "function drawFlat(){", """function drawMapObjectLabel(context, object) {
    const [x, y] = projection2D(object.position);
    const {left, right, top, bottom} = viewport;
    if (x < left || x > right || y < top || y > bottom) return;
    const label = objectTitle(object);
    const padding = 6;
    const height = 20;
    const gap = 14;
    context.save();
    context.font = 'bold 13px system-ui,sans-serif';
    const width = Math.min(context.measureText(label).width + 2 * padding, right - left);
    const labelX = Math.max(left, Math.min(x - width / 2, right - width));
    const labelY = y - top >= height + gap ? y - height - gap : y + gap;
    context.fillStyle = '#183943';
    context.fillRect(labelX, labelY, width, height);
    context.fillStyle = '#ffe082';
    context.fillText(label, labelX + padding, labelY + 14, width - 2 * padding);
    context.restore();
}

function drawFlat(){""")
    app = patch(app, "    if($('layer-objects').checked){\n        for(const o of activePool()){",
                """    const objectLayerVisible = $('layer-objects').checked;
    const visibleObjects = objectLayerVisible ? activePool() : [];
    const hoveredMarker = !pan && canvas.matches(':hover') && visibleObjects.includes(hoveredObject)
        ? hoveredObject : null;
    if(objectLayerVisible){
        for(const o of visibleObjects){""")
    app = patch(app, "const isHov=(o===hoveredObject);", "const isHov=(o===hoveredMarker);")
    app = section(app, "            const otag='#'+(currentObject.index||'')", "            c.restore();", "")
    app = patch(app, "    c.restore();\n    const scaleLength=", """    if (objectLayerVisible && currentObject?.position) drawMapObjectLabel(c, currentObject);
    if (hoveredMarker && hoveredMarker !== currentObject) drawMapObjectLabel(c, hoveredMarker);
    c.restore();
    const scaleLength=""")
    app = section(app, "let _hoverTimer=0;", "    const rect=canvas.getBoundingClientRect();", """let hoverFrame = 0;
canvas.addEventListener('mouseenter', scheduleFlat);
canvas.addEventListener('mouseleave', () => {
    cancelAnimationFrame(hoverFrame);
    scheduleFlat();
});
canvas.addEventListener('mousemove', event => {
    cancelAnimationFrame(hoverFrame);
    hoverFrame = requestAnimationFrame(() => updateMapHover(event));
});
function updateMapHover(event) {
    if (use3D || pan || !canvas.matches(':hover')) return;
""")
    app = patch(app, "});\nasync function selectEvent(ev){", "}\nasync function selectEvent(ev){")
    return app


def render_html(layout: str, data: dict, app: str) -> str:
    layout = label_recording_markup(layout)
    app = patch_object_hover(label_recording_markup(app))
    return f"{layout}\nconst MAP={json_script(label_recordings(data))};\n{app}"


def build_page(data: dict, output: Path = HERE / OUTPUT_NAME) -> Path:
    validate(data)
    markup = BACKUP.read_text(encoding="utf-8")
    layout, sep, app = markup.partition("\nconst MAP=")
    if not sep:
        raise ValueError("Backed-up page is missing its embedded map data")
    _, end, app = app.partition(";\nconst regionAnchor=")
    if not end:
        raise ValueError("Backed-up page is missing its application script")
    title = re.search(r"<title>[^<]+</title>", layout).group()
    layout = patch(layout, title, f"<title>{TITLE}</title>")
    heading = re.search(r"<h1>[^<]+</h1>", layout).group()
    layout = patch(layout, heading, f"<h1>{TITLE}</h1>")
    layout = patch(layout, "</head>", f"<style>{(HERE / 'period_view.css').read_text()}</style></head>")
    layout = patch(layout, '<button data-tab="objects" class="active">📦 物体记忆巡检（185个）</button>',
                   '<button id="object-tab" data-tab="objects" class="active">📦 物体记忆巡检</button>')
    layout = patch(layout, '<button data-tab="events">📅 事件记忆巡检</button>',
                   '<button id="event-tab" data-tab="events">📅 事件记忆巡检</button>')
    layout = patch(layout, '<div class="layout">', """<div class="period-toolbar">
  <label for="period-select">巡检期次</label>
  <select id="period-select" aria-describedby="period-summary"></select>
  <span id="period-summary" class="muted" aria-live="polite"></span>
  <a class="period-video-link" href="http://localhost:8766/guide/compare-videos.html" target="_blank" rel="noopener">原始视频对比</a>
</div>
<div class="layout">""")
    layout = patch(layout, '物体节点（185个，按类别分色）', '<span id="object-layer-label">物体节点（按类别分色）</span>')
    layout = patch(layout, '☁️ 审核结果直存服务器', '审核标记保存在本浏览器') if layout.count(
        '☁️ 审核结果直存服务器') == 1 else layout.replace('☁️ 审核结果直存服务器', '审核标记保存在本浏览器')
    layout = section(layout, '        <label for="event-source">', '        <input id="event-search"', "")
    layout = patch(layout, '定位精度、真实房间名称、跨日期同一物体和动态变化尚未因此验收。',
                   '用巡检期次切换物体和事件。跨期变化卡片可展开对应两期的原图。')
    layout = patch(layout, '三维模式支持选中物体的原生 2 cm 局部彩色三维网格叠加。',
                   '三维模式可叠加已保存的选中物体局部彩色网格。')
    app = "const regionAnchor=" + app
    app = patch(app, "const objects=new Map(MAP.objects.map(o=>[o.id,o]));", (
        "const objects=new Map(MAP.objects.map(o=>[String(o.id),o]));\n" +
        (HERE / "period_view.js").read_text(encoding="utf-8")
    ))
    app = section(app, "function activePool(){", "function renderMergeHistory", """function activePool(){
    const pool = periodObjects();
    const scope = $('object-scope').value;
    if (scope === 'safety') return pool.filter(o => o.in_safety_curated);
    if (scope === 'immovable' || scope === 'movable') return pool.filter(o => o.mobility === scope);
    return pool;
}
""")
    app = patch(app, "const initPool=activePool();", "const initPool=activePool();\nconst initCamera=activeCamera();")
    app = patch(app, "x:xyz(MAP.camera,0),y:xyz(MAP.camera,1),z:xyz(MAP.camera,2)",
                "x:xyz(initCamera,0),y:xyz(initCamera,1),z:xyz(initCamera,2)")
    app = patch(app, "name:'选中物体3D点云',hoverinfo:'skip'}", """name:'选中物体3D点云',hoverinfo:'skip'},
    {type:'scatter3d',x:[],y:[],z:[],customdata:[],text:[],mode:'markers',marker:{size:5,color:[]},
      hovertemplate:'%{text}<extra></extra>',visible:false,name:'事件记忆点'}""")
    app = patch(app, "['mesh','camera','objects','places','regions'].forEach((k,i)=>P.restyle(plot,{visible:$('layer-'+k).checked},[i]));",
                """['mesh','camera','objects','places','regions'].forEach((k,i)=>P.restyle(plot,{visible:$('layer-'+k).checked},[i]));
    sync3DPeriod();""")
    app = patch(app, "events:['人物事件分流抽样','GroundingDINO+SAM2 在建图上游已将 7,307 帧人物检测直接分流至事件记忆，彻底不写入物体节点。'],",
                "events:['结构化事件记忆','浏览角色活动、人物交互、车辆运动，以及带两期原图的物体变化。'],")
    app = patch(app, "objects:['物体记忆节点（185个）','按类别分色显示全部静态物体节点。",
                "objects:[`物体记忆节点（${periodObjects().length} 个）`,'按类别分色显示所选巡检期次的物体。")
    app = patch(app, "quality:['地图核对','对照深度覆盖、重访结构、对象合并审计与 5 卡显存。']",
                "quality:['第 1 期底图核对','对照基准底图的深度覆盖、重访结构与对象合并审计。']")
    app = patch(app, "if(p.curveNumber===2){selectMode('objects');selectObject(p.customdata)}",
                """if(p.curveNumber===9){selectMode('events');selectEvent(eventsById.get(String(p.customdata)))}
    else if(p.curveNumber===2){selectMode('objects');selectObject(p.customdata)}""")
    app = patch(app, "$('clear').onclick=()=>{currentObject=null;currentRegion='';",
                "$('clear').onclick=()=>{currentObject=null;currentEvent=null;currentRegion='';")
    app = patch(app, "（0.45m体素）。", "（map_v1，显示体素 '+MAP.meta.display_voxel_m+' m）。")
    app = patch(app, "MAP.camera.forEach((p,i)=>i?c.lineTo(...projection2D(p)):c.moveTo(...projection2D(p)));",
                "activeCamera().forEach((p,i,route)=>{if(p)(route[i-1]?c.lineTo(...projection2D(p)):c.moveTo(...projection2D(p)));});")
    app = patch(app, "o.safety?.category_zh,o.safety?.review_note_zh,o.source_kind].join(' ').toLowerCase();",
                "o.safety?.category_zh,o.safety?.review_note_zh,o.source_kind,o.memory_entity_id,objectPeriodLabel(o)].join(' ').toLowerCase();")
    app = patch(app, "function sourceTagLabel(kind){",
                "function sourceTagLabel(kind){\n    if(kind==='rgbd_review')return ['原图与深度复核','badge-fg'];")
    app = patch(app, "        meta.append(badges);", "        addPeriodBadge(o, badges);\n        meta.append(badges);")
    app = patch(app, "    $('entity-history').replaceChildren();\n    $('observation').textContent='保存观测 '",
                "    addPeriodBadge(o, sb);\n    showEntityHistory(o);\n    $('observation').textContent='保存观测 '")
    app = patch(app, "    if($('merge-history-box'))$('merge-history-box').classList.add('hidden');\n    $('description-zh').textContent=o.safety?.description_zh||'';",
                "    if(sb)addPeriodBadge(o, sb);\n    showEntityHistory(o);\n    if($('merge-history-box'))$('merge-history-box').classList.add('hidden');\n    $('description-zh').textContent=o.safety?.description_zh||'';")
    app = patch(app, "const frame=await readDetailJSON(o.frame_url);", "const frame=await readObjectFrame(o);")
    app = patch(app, "$('source-image').removeAttribute('src');",
                "$('source-image').removeAttribute('src');\n"
                "    $('source-image').parentElement.querySelectorAll('.period-evidence-box').forEach(mark=>mark.remove());")
    app = patch(app, "if(box)showPhotoMark(image,box,width,height,o.thumbnail_kind);",
                "if(box && !o.group_member_boxes)showPhotoMark(image,box,width,height,o.thumbnail_kind);\n"
                "        else {\n"
                "            await showSavedThumbnail(o,generation);\n"
                "            if(generation!==photoRevision)return;\n"
                "            if(o.group_member_boxes)appendPhotoBoxes(image.parentElement,o.group_member_boxes,width,height);\n"
                "        }")
    app = patch(app, "const cue=o.thumbnail_kind==='mesh_projection_crop'?",
                "const cue=o.group_member_boxes?'橙框标出这张原图中的组成员。':\n"
                "            o.thumbnail_kind==='mesh_projection_crop'?")
    # Remove the original event modal and adapt the object modal to PNG or JSON evidence.
    start = app.index("function openEventZoom(ev){")
    body = app[start:]
    body = section(body, "function openEventZoom(ev){", "async function previewObjectSidebar", """async function openObjectZoom(o){
    if (!o) return;
    const title = `#${o.index || ''} ${o.safety?.name_zh || o.class_name || '物体'}（第 ${o.frame ?? '—'} 帧）`;
    openSingleModal(title, o.crop || '');
    if (!o.frame_url) return;
    try {
        const frame = await readObjectFrame(o);
        if ($('ev-modal-title').textContent !== title) return;
        const img = new Image();
        img.src = frame.image;
        await img.decode();
        if ($('ev-modal-title').textContent !== title) return;
        const boxes = (o.group_member_boxes || [o.box]).map(
            box => evidenceBox(box, img.naturalWidth, img.naturalHeight)
        ).filter(Boolean);
        if (!boxes.length) {
            $('ev-modal-img').src = frame.image;
            return;
        }
        const canvas = document.createElement('canvas');
        canvas.width = img.naturalWidth;
        canvas.height = img.naturalHeight;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(img, 0, 0);
        ctx.strokeStyle = '#ff5e14';
        ctx.lineWidth = 6;
        for (const [left, top, right, bottom] of boxes) ctx.strokeRect(left, top, right-left, bottom-top);
        $('ev-modal-img').src = canvas.toDataURL('image/jpeg', .92);
    } catch (error) {
        if (!o.crop && $('ev-modal-title').textContent === title) $('ev-modal-title').textContent += ' · 原图读取失败';
    }
}
""")
    app = app[:start] + body
    app = section(app, "async function syncReviewToServer(oid){", "let diagFilter", "")
    app = patch(app, "syncReviewToServer(oid);\n                search(false);", "search(false);")
    app = patch(app, "            syncReviewToServer(oid);", "")
    app = patch(app, "loadReviewFromServer();\nlet currentEvent", "let currentEvent")
    app = patch(app, "const AUDIT_KEY='daaam_audit_gdino_sam2_v2';", "const AUDIT_KEY='park_memory_08_13_08_27_object_reviews';")
    app = patch(app, "const EV_KEY='daaam_event_review_v8';", "const EV_KEY='park_memory_08_13_08_27_event_reviews';")
    app = patch(app, "let eventSource='published';\nlet eventPool=MAP.events||[];", """try{
    const saved=JSON.parse(localStorage.getItem(EV_KEY)||'{}')||{};
    evMarks=saved.marks||{};evNotes=saved.notes||{};
}catch(error){}
let eventPool=periodEvents();""")
    app = section(app, "function setEventSource(source){", "function updateEventFilters", """function setEventSource(){
    eventPool = periodEvents();
    mapEvents = eventPool.filter(ev => !isReviewEvent(ev));
    evFilter = 'all';
    $('event-search').value = '';
    updateEventFilters();
}
""")
    app = patch(app, "p.classList.toggle('hidden',eventSource==='recheck'&&(key==='issue'||(['rejected','dyn'].includes(key)&&!count)));",
                "p.classList.toggle('hidden',(['p2','pending','rejected','xchg'].includes(key) && !count) || (key==='p2' && activePeriod!=='all'));")
    app = patch(app, "p2:['第2期 08-27 人物/交互',ev=>ev.session_tag==='p2'],",
                "p2:['第 2 期单期事件',ev=>ev.session_tag==='p2'&&ev.event_type!=='object_state_change'],")
    app = section(app, "async function syncEventReview(ev){", "function renderEvents(){", "")
    app = patch(app, "    const isRecheck=eventSource==='recheck';", "    const isRecheck=false;")
    app = patch(app, "    const source=eventSource==='recheck'?'重跑结果':'已发布';",
                "    const source=periodViews[activePeriod].label || '主账本';")
    app = patch(app, "syncEventReview(ev);renderEvents();", "renderEvents();")
    app = patch(app, "));syncEventReview(ev);};", "));};")
    app = section(app, "if($('event-source'))$('event-source').onchange", "if($('layer-events'))", "")
    app = patch(app, "else scheduleFlat();};\nif($('layer-objects'))", "else{sync3DPeriod();scheduleFlat();}};\nif($('layer-objects'))")
    app = section(app, "loadEventReviewsFromServer();", "</script></body></html>", """periodSelect.addEventListener('change', () => showPeriod(periodSelect.value));
setEventSource();
const initialEvent = eventsById.get(params.get('event_id'));
const hash = location.hash;
const byDisplayId = id => objects.get(MAP.object_aliases?.[id] || id);
const sourceObject = hash.startsWith('#object=') ? byDisplayId(decodeURIComponent(hash.slice(8))) : null;
const queryObject = byDisplayId(params.get('object_id'));
const initialObject = sourceObject || queryObject || periodObjects().find(o => o.memory_entity_id === params.get('entity_id'));
if (initialEvent && eventPool.includes(initialEvent)) {
    selectMode('events');
    selectEvent(initialEvent);
} else if (hash === '#event-controls' || hash === '#event-recheck') {
    selectMode('events');
} else {
    const requestedTab = hash.slice(1);
    selectMode(['regions', 'quality', 'environment'].includes(requestedTab) ? requestedTab : 'objects');
    if (initialObject && periodObjects().includes(initialObject)) selectObject(initialObject.id);
}
describePeriod();
""")
    app = app.replace('回车直存服务器', '回车保存在本浏览器')
    if "/api/review-261202" in app:
        raise ValueError("The viewer must not use the original review API")

    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(output.suffix + ".tmp")
    tmp.write_text(render_html(layout, data, app), encoding="utf-8")
    tmp.replace(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "map-data.json")
    parser.add_argument("--output", type=Path, default=HERE / OUTPUT_NAME)
    args = parser.parse_args()
    print(build_page(json.loads(args.data.read_text(encoding="utf-8")), args.output))


if __name__ == "__main__":
    main()
