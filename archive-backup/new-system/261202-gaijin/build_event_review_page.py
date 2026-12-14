#!/usr/bin/env python3
"""Build interactive Event Memory inspection & review page from rich-events.json (VLM + 3D object interactions)."""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DATASET_1280 = PROJECT / "new-system/261130/dataset-1280x720"
GUIDE_DIR = PROJECT / "daaam-runtime/multi-session-20261031/technical-guide"
RICH_EVENTS_JSON = HERE / "verification/phase1-gdino-sam2/rich-events.json"
OUT_LOCAL = HERE / "verification/web-gdino-sam2"

SESSION = "20260813_152548"
PAGE_NAME = f"事件记忆巡检-{SESSION}.html"


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(text)
            f.flush()
            tmp.chmod(0o644)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def image_to_data_url(im: Image.Image, maxsize: tuple[int, int] | None = None, quality: int = 80) -> str:
    img = im.convert("RGB")
    if maxsize is not None:
        img = img.copy()
        img.thumbnail(maxsize, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def stamp_banner(im: Image.Image, text: str, font, bg=(14, 116, 144)) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    tb = draw.textbbox((10, 10), text, font=font)
    draw.rectangle([tb[0] - 6, tb[1] - 4, tb[2] + 8, tb[3] + 4], fill=bg)
    draw.text((10, 10), text, fill=(255, 255, 255), font=font)
    return out


def main() -> None:
    t0 = time.monotonic()
    raw = json.loads(RICH_EVENTS_JSON.read_text(encoding="utf-8"))
    raw_events = raw.get("events") or []

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    events = []
    for ev in raw_events:
        ev_type = str(ev.get("event_type") or "human_activity")
        if ev_type == "dynamic_object_motion":
            f_start = int(ev.get("frame_start") or ev.get("frame") or 0)
            f_end = int(ev.get("frame_end") or f_start)
            rgb_s = DATASET_1280 / "rgb" / f"{f_start:06d}.png"
            rgb_e = DATASET_1280 / "rgb" / f"{f_end:06d}.png"
            im_s = Image.open(rgb_s).convert("RGB") if rgb_s.is_file() else Image.new("RGB", (640, 360), (235, 240, 238))
            im_e = Image.open(rgb_e).convert("RGB") if rgb_e.is_file() else im_s
            im_s_b = stamp_banner(im_s, f"START frame {f_start}", font)
            im_e_b = stamp_banner(im_e, f"END frame {f_end} | moved {ev.get('displacement_m', 0)}m", font)
            crop_url = image_to_data_url(im_s_b, maxsize=(640, 360), quality=80)
            full_url = image_to_data_url(im_e_b, maxsize=(640, 360), quality=80)
        else:
            fi = int(ev.get("frame") or 0)
            rgb_p = DATASET_1280 / "rgb" / f"{fi:06d}.png"
            if not rgb_p.is_file():
                continue
            im = Image.open(rgb_p).convert("RGB")
            ann = im.copy()
            draw = ImageDraw.Draw(ann)
            best_box = None
            best_c = -1.0
            for b in ev.get("boxes") or []:
                bx = b.get("bbox_xyxy") or []
                cf = float(b.get("confidence") or 0.0)
                if len(bx) == 4:
                    x0, y0, x1, y1 = [int(round(v)) for v in bx]
                    col = (217, 119, 6) if ev_type == "human_object_interaction" else (147, 51, 234)
                    draw.rectangle([x0, y0, x1, y1], outline=col, width=4)
                    lbl = f"person {cf:.2f}"
                    tb = draw.textbbox((x0, max(0, y0 - 22)), lbl, font=font)
                    draw.rectangle([tb[0] - 3, tb[1] - 2, tb[2] + 3, tb[3] + 2], fill=col)
                    draw.text((x0, max(0, y0 - 22)), lbl, fill=(255, 255, 255), font=font)
                    if cf > best_c:
                        best_c = cf
                        best_box = [x0, y0, x1, y1]
            crop_url = None
            if best_box is not None:
                x0, y0, x1, y1 = best_box
                bw, bh = max(x1 - x0, 1), max(y1 - y0, 1)
                px, py = max(int(bw * 0.6), 60), max(int(bh * 0.5), 50)
                crop_url = image_to_data_url(
                    ann.crop((max(0, x0 - px), max(0, y0 - py), min(im.width, x1 + px), min(im.height, y1 + py))),
                    maxsize=(360, 240),
                    quality=82,
                )
            full_url = image_to_data_url(ann, maxsize=(640, 360), quality=78)
            crop_url = crop_url or full_url

        events.append({
            **ev,
            "crop_url": crop_url,
            "full_url": full_url,
        })

    n_all = len(events)
    n_dyn = sum(1 for e in events if e["event_type"] == "dynamic_object_motion")
    n_hoi = sum(1 for e in events if e["event_type"] == "human_object_interaction")
    n_hum = sum(1 for e in events if e["event_type"] == "human_activity")
    vlm_rej = int((raw.get("counts") or {}).get("vlm_rejected_false_positives", 0))
    data_json = json.dumps(events, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")

    html = f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>事件记忆巡检与错误标注 · {SESSION}</title>
<style>
*{{box-sizing:border-box}}
body{{font:15px/1.6 system-ui,"Microsoft YaHei",sans-serif;margin:0;background:#f3f5f1;color:#1d3540}}
header{{background:#183943;color:#fff;padding:15px 24px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px}}
header h1{{margin:0;font-size:21px}} header small{{color:#c8dedb;display:block;margin-top:4px}}
header a{{color:#ffe082;text-decoration:none;font-weight:600;margin-left:14px}}
main{{max-width:1520px;margin:16px auto;padding:0 16px}}
.bar{{background:#fff;border:1px solid #d5e0db;border-radius:10px;padding:14px 16px;margin-bottom:14px}}
.row{{display:flex;flex-wrap:wrap;gap:8px;align-items:center}}
.pill{{padding:5px 11px;font-size:13px;border-radius:16px;border:1px solid #b9cdcb;background:#f7faf8;color:#204c52;cursor:pointer}}
.pill.active{{background:#207d7e;color:#fff;border-color:#207d7e}}
.badge{{display:inline-block;padding:2px 8px;border-radius:5px;font-size:12px;margin:2px 4px 2px 0;background:#e8f2ed;color:#175a5b}}
.badge-hum{{background:#f3e8ff;color:#6b21a8;border:1px solid #d8b4fe}}
.badge-hoi{{background:#fef3c7;color:#92400e;border:1px solid #fcd34d}}
.badge-dyn{{background:#e0f2fe;color:#075985;border:1px solid #7dd3fc}}
.badge-obj{{background:#eef2ff;color:#3730a3;border:1px solid #c7d2fe}}
.stats{{font-size:13px;background:#edf5f2;padding:5px 10px;border-radius:6px;color:#174c52}}
input[type=search],input[type=text]{{padding:6px 10px;border:1px solid #c2d0ce;border-radius:6px;font:inherit;font-size:13px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(430px,1fr));gap:14px}}
.card{{background:#fff;border:1px solid #d5e0db;border-radius:10px;padding:13px;display:flex;flex-direction:column;gap:8px}}
.card.is-dyn{{border-color:#0284c7;background:#f4fbff}}
.card.is-hoi{{border-color:#d97706;background:#fffdf5}}
.card.mark-ok{{border-color:#2e9e68;background:#f4fbf7}}
.card.mark-no_person{{border-color:#dc2626;background:#fef2f2}}
.card.mark-bad_box{{border-color:#7c3aed;background:#f7f3ff}}
.card.mark-wrong{{border-color:#d97706;background:#fffbeb}}
.imgs{{display:grid;grid-template-columns:1fr 1fr;gap:8px}}
.imgs img{{width:100%;height:160px;object-fit:contain;background:#eef3f0;border-radius:6px;border:1px solid #dde6e2;cursor:zoom-in}}
.title{{font-weight:700;font-size:15px;color:#143844}}
.summary{{font-size:14px;color:#143844;background:#f7faf8;border-left:3px solid #207d7e;padding:7px 10px;border-radius:4px}}
.kv{{display:grid;grid-template-columns:86px 1fr;gap:3px 8px;font-size:12.5px;color:#355661;background:#fafcfb;padding:7px 9px;border-radius:6px;border:1px solid #e6eeea}}
.kv b{{color:#1d444d}}
.actions{{display:flex;flex-wrap:wrap;gap:6px;padding-top:6px;border-top:1px solid #edf2ef}}
.actions button{{padding:4px 9px;font-size:12px;border-radius:6px;border:1px solid #b9cdcb;background:#fff;color:#204c52;cursor:pointer}}
.actions button.active-ok{{background:#2e9e68;color:#fff;border-color:#2e9e68}}
.actions button.active-no_person{{background:#dc2626;color:#fff;border-color:#dc2626}}
.actions button.active-bad_box{{background:#7c3aed;color:#fff;border-color:#7c3aed}}
.actions button.active-wrong{{background:#d97706;color:#fff;border-color:#d97706}}
.modal{{position:fixed;inset:0;background:rgba(12,24,30,.82);display:none;align-items:center;justify-content:center;z-index:999;padding:20px}}
.modal.open{{display:flex}}
.modal-box{{background:#fff;border-radius:10px;max-width:1100px;width:100%;padding:14px}}
.modal-box img{{width:100%;height:auto;border-radius:6px;display:block}}
</style></head><body>
<header>
  <div>
    <h1>📅 事件记忆巡检与错误标注专页（{SESSION} · 语义交互增强版 v3）</h1>
    <small>已将连续帧聚类为独立事件段 + 3D 关联 208 个地图物体（识别人-物交互）+ 本地 Qwen2.5-VL-7B 生成详细行为描述（并自动剔除 {vlm_rej} 条无人误检）。</small>
  </div>
  <div>
    <a href="全期地图-{SESSION}-gdino-sam2版.html">← 返回地图页</a>
    <a href="全期地图-{SESSION}-261202改进版.html">查看旧版 261202 ↗</a>
  </div>
</header>
<main>
  <section class="bar">
    <div class="row" style="margin-bottom:10px;justify-content:space-between">
      <div class="row">
        <input id="q" type="search" placeholder="搜索行为描述、交互物体（如 长椅、汽车、推车、灭火器箱）或帧号…" style="min-width:320px">
        <span id="stats" class="stats">已核对 0 条</span>
        <span id="sync" class="badge">☁️ 审核结果直存服务器</span>
      </div>
      <span id="found" style="font-size:13px;color:#527078"></span>
    </div>
    <div class="row" id="pills">
      <button type="button" class="pill active" data-f="all">全部事件 ({n_all})</button>
      <button type="button" class="pill" data-f="hoi">🤝 人-物交互 ({n_hoi})</button>
      <button type="button" class="pill" data-f="dyn">🛒 动态物体运动 ({n_dyn})</button>
      <button type="button" class="pill" data-f="human">🚶 人物活动 ({n_hum})</button>
      <button type="button" class="pill" data-f="issue">🚩 仅看已标异常</button>
    </div>
  </section>
  <section id="grid" class="grid"></section>
</main>
<div id="modal" class="modal" onclick="this.classList.remove('open')">
  <div class="modal-box" onclick="event.stopPropagation()">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">
      <b id="modal-title"></b>
      <button type="button" onclick="$('modal').classList.remove('open')">关闭</button>
    </div>
    <img id="modal-img" alt="事件原图">
  </div>
</div>
<script>
const EVENTS={data_json};
const $=id=>document.getElementById(id);
const KEY='daaam_event_review_v3';
let marks={{}}, notes={{}}, filter='all';
try{{const s=JSON.parse(localStorage.getItem(KEY)||'{{}}');marks=s.marks||{{}};notes=s.notes||{{}};}}catch(e){{}}

function fmtTime(ts){{if(!ts)return '—';const d=new Date(ts*1000);return d.toLocaleTimeString('zh-CN',{{timeZone:'Asia/Shanghai',hour12:false}});}}
function fmtDateTime(ts){{if(!ts)return '—';const d=new Date(ts*1000);return d.toLocaleString('zh-CN',{{timeZone:'Asia/Shanghai',hour12:false}});}}
function updateStats(){{
    let ok=0,np=0,bb=0,wr=0;
    for(const v of Object.values(marks)){{if(v==='ok')ok++;else if(v==='no_person')np++;else if(v==='bad_box')bb++;else if(v==='wrong')wr++;}}
    $('stats').textContent=`已核对 ${{ok+np+bb+wr}} 条 · ✅ 正确 ${{ok}} · 👻 无人误检 ${{np}} · 📦 框选错误 ${{bb}} · ❌ 描述/事件错 ${{wr}}`;
}}
async function syncItem(ev){{
    const id=ev.id;
    const payload={{id,mark:marks[id]||'',note:notes[id]||'',name_zh:ev.label,class_name:'event_'+ev.event_type,frame:ev.frame,position:ev.position}};
    const pill=$('sync');
    try{{
        pill.textContent='☁️ 同步中…';
        const r=await fetch('/api/review-261202',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(payload)}});
        if(!r.ok)throw Error('HTTP '+r.status);
        const j=await r.json();
        pill.textContent='☁️ 已直存服务器 ('+j.saved_count+'条 · '+(j.updated_at||'').slice(11)+')';
    }}catch(e){{pill.textContent='⚠️ 同步失败：'+e.message;}}
}}
async function loadServer(){{
    try{{
        const r=await fetch('/api/review-261202');
        if(!r.ok)return;
        const j=await r.json();
        const items=j.items||{{}};
        const valid=new Set(EVENTS.map(e=>e.id));
        for(const [k,v] of Object.entries(items)){{
            if(!valid.has(k))continue;
            if(v.mark)marks[k]=v.mark;
            if(v.note)notes[k]=v.note;
        }}
        localStorage.setItem(KEY,JSON.stringify({{marks,notes}}));
        render();
    }}catch(e){{}}
}}
function render(){{
    updateStats();
    const q=($('q').value||'').trim().toLowerCase();
    const list=EVENTS.filter(ev=>{{
        const mk=marks[ev.id]||'';
        if(filter==='dyn'&&ev.event_type!=='dynamic_object_motion')return false;
        if(filter==='hoi'&&ev.event_type!=='human_object_interaction')return false;
        if(filter==='human'&&ev.event_type!=='human_activity')return false;
        if(filter==='issue'&&!['no_person','bad_box','wrong'].includes(mk))return false;
        if(!q)return true;
        const objText=(ev.nearby_objects||[]).map(o=>o.name_zh+' '+o.class_name+' '+o.short_id).join(' ');
        return [ev.frame,ev.frame_start,ev.frame_end,ev.label,ev.summary_zh,ev.activity_tag,objText,notes[ev.id]].filter(Boolean).join(' ').toLowerCase().includes(q);
    }});
    $('found').textContent=`共 ${{EVENTS.length}} 条结构化事件段 · 当前显示 ${{list.length}} 条`;
    const g=$('grid');g.replaceChildren();
    for(const ev of list){{
        const isDyn=ev.event_type==='dynamic_object_motion';
        const isHoi=ev.event_type==='human_object_interaction';
        const mk=marks[ev.id]||'';
        const c=document.createElement('div');
        c.className='card'+(isDyn?' is-dyn':(isHoi?' is-hoi':''))+(mk?' mark-'+mk:'');

        const typeBadge=isDyn?'<span class="badge badge-dyn">🛒 动态物体运动</span>':(isHoi?'<span class="badge badge-hoi">🤝 人-物交互</span>':'<span class="badge badge-hum">🚶 人物活动</span>');
        const head=document.createElement('div');
        head.innerHTML=`<div class="title">#${{ev.index}} ${{ev.label}}</div>
            <div>${{typeBadge}}
            <span class="badge">⏱️ ${{fmtTime(ev.timestamp)}} → ${{fmtTime(ev.timestamp_end)}}（${{ev.duration_s}}s · ${{ev.frame_count}}帧）</span>
            ${{!isDyn?`<span class="badge">置信度 ${{ev.max_conf.toFixed(2)}}</span>`:''}}
            </div>`;
        c.append(head);

        const imgs=document.createElement('div');imgs.className='imgs';
        const i1=document.createElement('img');i1.src=ev.crop_url;i1.title=isDyn?'起点帧（点击放大）':'关键人物放大（点击看大图）';
        const i2=document.createElement('img');i2.src=ev.full_url;i2.title=isDyn?'终点帧（点击放大）':'关键帧 1280×720 原图（点击放大）';
        i1.onclick=()=>{{$('modal-title').textContent=`#${{ev.index}} ${{ev.label}}（${{isDyn?'起点帧 '+ev.frame_start:'关键帧 '+ev.frame}}）`;$('modal-img').src=isDyn?ev.crop_url:ev.full_url;$('modal').classList.add('open');}};
        i2.onclick=()=>{{$('modal-title').textContent=`#${{ev.index}} ${{ev.label}}（${{isDyn?'终点帧 '+ev.frame_end:'关键帧 '+ev.frame}}）`;$('modal-img').src=ev.full_url;$('modal').classList.add('open');}};
        imgs.append(i1,i2);c.append(imgs);

        const sum=document.createElement('div');sum.className='summary';
        sum.textContent='💬 VLM 事件描述：'+(ev.summary_zh||'—');
        c.append(sum);

        const objs=ev.nearby_objects||[];
        const objHtml=objs.length
            ? objs.map(o=>`<span class="badge badge-obj">${{o.name_zh}} (#${{o.short_id}} · ${{o.distance_m}}m)</span>`).join('')
            : '<span style="color:#6d848b">5.5 m 内无已建图固定物体（开阔道路）</span>';
        const kv=document.createElement('div');kv.className='kv';
        kv.innerHTML=`
            <b>关联物体：</b><div>${{objHtml}}</div>
            <b>时间区间：</b><div>${{fmtDateTime(ev.timestamp)}} → ${{fmtTime(ev.timestamp_end)}}（持续 ${{ev.duration_s}} 秒）</div>
            <b>空间位置：</b><div>3D 坐标 [${{ev.position[0]}}, ${{ev.position[1]}}, ${{ev.position[2]}}] m · 段内位移约 ${{ev.displacement_m}} m</div>
            <b>证据链：</b><div>帧段 ${{ev.frame_start}} → ${{ev.frame_end}}（代表帧 #${{ev.frame}} · 状态 ${{ev.status}}）</div>
        `;
        c.append(kv);

        const act=document.createElement('div');act.className='actions';
        const btns=isDyn?[['ok','✅ 正确'],['bad_box','📦 轨迹/框错'],['wrong','❌ 描述/事件错']]:[['ok','✅ 正确'],['no_person','👻 无人误检'],['bad_box','📦 框选错误'],['wrong','❌ 描述/事件错']];
        for(const [val,lbl] of btns){{
            const b=document.createElement('button');b.type='button';b.textContent=lbl;
            if(mk===val)b.className='active-'+val;
            b.onclick=()=>{{
                if(marks[ev.id]===val)delete marks[ev.id]; else marks[ev.id]=val;
                localStorage.setItem(KEY,JSON.stringify({{marks,notes}}));
                syncItem(ev);render();
            }};
            act.append(b);
        }}
        c.append(act);
        const inp=document.createElement('input');inp.type='text';inp.value=notes[ev.id]||'';
        inp.placeholder='填错误原因或实际行为（回车直存服务器）…';
        const saveN=()=>{{const v=inp.value.trim();if(v)notes[ev.id]=v;else delete notes[ev.id];localStorage.setItem(KEY,JSON.stringify({{marks,notes}}));syncItem(ev);}};
        inp.onchange=saveN;inp.onkeydown=e=>{{if(e.key==='Enter'){{e.preventDefault();saveN();inp.blur();}}}};
        c.append(inp);
        g.append(c);
    }}
}}
for(const p of $('pills').querySelectorAll('.pill')){{
    p.onclick=()=>{{
        for(const x of $('pills').querySelectorAll('.pill'))x.classList.remove('active');
        p.classList.add('active');filter=p.dataset.f;render();
    }};
}}
$('q').oninput=render;
render();loadServer();
</script></body></html>"""

    atomic_write_text(OUT_LOCAL / PAGE_NAME, html)
    atomic_write_text(GUIDE_DIR / PAGE_NAME, html)
    print(json.dumps({
        "url": f"http://localhost:8766/guide/{PAGE_NAME}",
        "events_total": n_all,
        "human_object_interaction": n_hoi,
        "dynamic_object_motion": n_dyn,
        "human_activity": n_hum,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
