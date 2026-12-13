"""Build the 261202-gaijin upgraded Phase 1 interactive map viewer (191 cleaned Live entities + 69 Event Memory episodes).

Reuses the frozen 261130 1280x720 mesh, regions, places, and lazy frame/detail assets while replacing
the object catalog with the cleaned `phase1/memory.sqlite3` Live entities (humans & car/cloth fragments
filtered out, duplicate benches merged into 5 immovable benches, every object annotated with `mobility`
and `class_name`) and adding a dedicated Tab ⑤ + full-width gallery for the 69 Event Memory episodes.
"""
from __future__ import annotations

import base64
import io
import json
from pathlib import Path
import re
import sqlite3
from tempfile import NamedTemporaryFile
import time

import numpy as np
from PIL import Image
from plotly.offline import get_plotlyjs

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
WEB_261130 = PROJECT / "new-system/261130/full-9940/web"
DATASET_1280 = PROJECT / "new-system/261130/dataset-1280x720"
TEMPLATE_261130 = PROJECT / "new-system/261130/config/web_template_261130.html"
GUIDE_DIR = PROJECT / "daaam-runtime/multi-session-20261031/technical-guide"
SQLITE_PHASE1 = HERE / "verification/phase1/memory.sqlite3"
OUT_LOCAL = HERE / "verification/web"

SESSION = "20260813_152548"
PAGE_NAME = f"全期地图-{SESSION}-261202改进版.html"
ASSET_PREFIX = f"map261130-{SESSION}-"
EVENT_PREFIX = f"map261202-{SESSION}-"

CLASS_ZH = {
    "bench": "园区长椅",
    "fire_cabinet": "消防柜",
    "fire_hydrant": "消火栓",
    "fire_extinguisher": "灭火器",
    "emergency_sign": "消防/应急标识",
    "electrical_box": "配电/金属柜箱",
    "drain_grate": "井盖/格栅",
    "traffic_cone": "路锥",
    "temporary_sign": "临时标牌",
    "sign": "标牌/警示牌",
    "barrier": "隔离围挡/立柱",
    "railing": "护栏/栏杆",
    "building": "建筑/墙体",
    "pillar": "立柱",
    "door": "门/出入口",
    "lamp_post": "灯杆/路灯",
    "tree": "树木",
    "bicycle": "自行车/电动车",
    "bus": "大巴/公交车",
    "car": "整车",
    "cart": "小推车",
    "suitcase": "行李箱",
    "cabinet": "柜体/设施柜",
    "unclassified": "未分类 (unclassified)",
}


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


def atomic_write_json(path: Path, data: dict) -> None:
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False))


def image_to_data_url(im: Image.Image, maxsize: tuple[int, int] | None = None, quality: int = 82) -> str:
    img = im.convert("RGB")
    if maxsize is not None:
        img = img.copy()
        img.thumbnail(maxsize, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def make_obb_segments(center: list[float], dims: tuple[float, float, float] = (0.55, 0.55, 0.70)) -> list:
    cx, cy, cz = center
    hx, hy, hz = dims[0] / 2.0, dims[1] / 2.0, dims[2] / 2.0
    corners = [
        [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
    ]
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
    segs = []
    for u, v in edges:
        segs.extend([[round(x, 3) for x in corners[u]], [round(x, 3) for x in corners[v]], None])
    return segs


def ensure_frame_json(frame_idx: int, timestamps: list[float], asset_dirs: list[Path]) -> tuple[str | None, str | None]:
    rgb_path = DATASET_1280 / "rgb" / f"{frame_idx:06d}.png"
    if not rgb_path.is_file():
        return None, None
    fname = f"{ASSET_PREFIX}frame-{frame_idx:06d}.json"
    need = [d for d in asset_dirs if not (d / fname).is_file()]
    with Image.open(rgb_path) as raw:
        rgb = raw.convert("RGB")
        thumb_url = image_to_data_url(rgb, maxsize=(180, 120), quality=78)
        if need:
            payload = {
                "session_id": SESSION,
                "frame": frame_idx,
                "timestamp": float(timestamps[frame_idx]) if frame_idx < len(timestamps) else 0.0,
                "image": image_to_data_url(rgb, maxsize=(1280, 720), quality=84),
                "width": rgb.width,
                "height": rgb.height,
                "image_is_unannotated_rgb": True,
            }
            for d in need:
                atomic_write_json(d / fname, payload)
    return fname, thumb_url


def extract_frame_from_sources(source_ids: list[str], sources: dict[str, dict]) -> int | None:
    for sid in source_ids or []:
        src = sources.get(sid) or {}
        if isinstance(src.get("frame_index"), int):
            return int(src["frame_index"])
        m = re.search(r"frame-(\d{6})", sid)
        if m:
            return int(m.group(1))
    return None


def main() -> None:
    t0 = time.monotonic()
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    GUIDE_DIR.mkdir(parents=True, exist_ok=True)
    asset_dirs = [GUIDE_DIR, WEB_261130]

    # 1. Load frozen 261130 map evidence (mesh, camera, regions, places, existing object metadata)
    base = json.loads((WEB_261130 / "map-evidence-261130.json").read_text(encoding="utf-8"))
    old_by_id = {str(o["id"]): o for o in base["objects"]}
    timestamps = json.loads((DATASET_1280 / "timestamps.json").read_text(encoding="utf-8"))

    # 2. Load 261202 phase1 SQLite ledger (191 cleaned Live states + 69 Event Memory episodes)
    conn = sqlite3.connect(SQLITE_PHASE1)
    sources = {r[0]: json.loads(r[1]) for r in conn.execute("SELECT id, payload FROM memory_records WHERE kind='source'").fetchall()}
    states = [json.loads(r[0]) for r in conn.execute("SELECT payload FROM memory_records WHERE kind='state'").fetchall()]
    episodes = [json.loads(r[0]) for r in conn.execute("SELECT payload FROM memory_records WHERE kind='episode'").fetchall()]
    conn.close()

    # 2b. Load optional VLM review log (for verified Chinese names & audit trace)
    vlm_log_path = HERE / "verification/vlm-review-phase1.jsonl"
    vlm_by_desc: dict[str, dict] = {}
    if vlm_log_path.is_file():
        for line in vlm_log_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                key = str(rec.get("old_description") or "").strip()
                if key and isinstance(rec.get("vlm"), dict):
                    vlm_by_desc[key] = rec["vlm"]
            except Exception:
                pass

    # 3. Convert cleaned Live states into viewer objects
    objects_261202 = []
    for st in states:
        subject = str(st["subject"])
        native_objs = st.get("native_objects") or []
        native_ids = [str(x.get("node_id") or x) for x in native_objs if x]
        # Extract primary numeric node id from subject or native_objects
        m_id = re.search(r":dsg:(\d+)$", subject)
        primary_nid = m_id.group(1) if m_id else (native_ids[0] if native_ids else subject)

        # Match existing 261130 object records across ALL merged native IDs:
        # 1) primary metadata from primary_nid (or first available sibling)
        # 2) cover thumbnail / crop / box from the BEST visual sibling (prefer mesh_projection_crop with box!)
        candidate_olds = []
        seen_c = set()
        for nid in [primary_nid, *native_ids]:
            if nid not in seen_c and nid in old_by_id:
                seen_c.add(nid)
                candidate_olds.append(old_by_id[nid])
        matched_old = candidate_olds[0] if candidate_olds else None

        def _visual_rank(item: dict) -> tuple[int, int]:
            kind = item.get("thumbnail_kind") or ""
            has_box = bool(item.get("box")) and len(item.get("box") or []) == 4
            has_crop = bool(item.get("crop"))
            if has_crop and has_box and kind == "mesh_projection_crop":
                return (0, -int(item.get("observations") or 0))
            if has_crop and has_box and kind == "position_projection_crop":
                return (1, -int(item.get("observations") or 0))
            if has_crop and has_box:
                return (2, -int(item.get("observations") or 0))
            if has_crop:
                return (3, -int(item.get("observations") or 0))
            return (4, 0)

        best_vis = min(candidate_olds, key=_visual_rank) if candidate_olds else None

        cls = str(st.get("class_name") or "unclassified")
        cls_zh = CLASS_ZH.get(cls, cls)
        mob = str(st.get("mobility") or "movable")
        mob_init = str(st.get("mobility_initial") or mob)
        mob_method = str(st.get("mobility_method") or "category_fallback")
        mob_reason = str(st.get("mobility_reason") or "")
        pos = [round(float(x), 4) for x in (st.get("position_m") or [0.0, 0.0, 0.0])]
        vi = st.get("valid_interval") or [None, None]
        desc_en = str(st.get("description") or (matched_old["description"] if matched_old else "")).strip()

        old_safety = dict(matched_old.get("safety") or {}) if matched_old else {}
        old_name_zh = old_safety.get("name_zh") or ""
        vlm_rec = vlm_by_desc.get(desc_en) if mob_method == "vlm" else None
        vlm_name_zh = str((vlm_rec or {}).get("name_zh") or "").strip()
        if re.search(r"女人|男人|女子|男子|行人|人员|骑车人|小朋友|老人|人$", vlm_name_zh):
            vlm_name_zh = ""
        if mob_method == "vlm":
            name_zh = vlm_name_zh or cls_zh
            name_en = cls.replace("_", " ").title()
            desc_zh = f"【VLM 视觉复核】{mob_reason}" + (f"（原 DAM 描述：{old_safety.get('description_zh') or desc_en}）" if (old_safety.get("description_zh") or desc_en) else "")
        else:
            name_zh = old_name_zh or cls_zh
            name_en = old_safety.get("name_en") or cls.replace("_", " ").title()
            desc_zh = old_safety.get("description_zh") or desc_en

        # Check frame & thumbnail (preferring best_vis sibling when primary only has frame_context)
        vis_src = best_vis or matched_old
        frame_idx = vis_src.get("frame") if vis_src else None
        frame_url = vis_src.get("frame_url") if vis_src else None
        crop_url = vis_src.get("crop") if vis_src else None
        box = vis_src.get("box") if vis_src else None
        th_kind = vis_src.get("thumbnail_kind", "frame_context") if vis_src else "frame_context"
        visual_source_nid = str(vis_src["id"]) if vis_src else primary_nid

        if not frame_url or not crop_url:
            f_cand = extract_frame_from_sources(st.get("source_ids", []), sources)
            if f_cand is not None:
                furl, turl = ensure_frame_json(f_cand, timestamps, asset_dirs)
                if furl:
                    frame_idx = f_cand
                    frame_url = furl
                    if not crop_url:
                        crop_url = turl
                        th_kind = "frame_context"

        merged_cnt = max(len(native_ids), 1)
        review_parts = [
            f"261202 实体类别：{cls_zh} ({cls}) · 可移动性：{('不可移动 immovable' if mob == 'immovable' else '可移动 movable')}（判定方式：{mob_method}）",
        ]
        if mob_reason:
            review_parts.append(f"判定依据：{mob_reason}")
        if merged_cnt > 1:
            review_parts.append(f"已按同类+空间近邻合并 {merged_cnt} 个原生节点：{', '.join(native_ids[:6])}")
            if visual_source_nid != primary_nid and frame_idx is not None:
                review_parts.append(f"封面高清裁剪图优先取自合并成员 {visual_source_nid[-6:]}（第 {frame_idx} 帧）")

        row = {
            "id": primary_nid,
            "entity_subject": subject,
            "class_name": cls,
            "class_zh": cls_zh,
            "mobility": mob,
            "mobility_initial": mob_init,
            "mobility_changed": bool(st.get("mobility_changed", False)),
            "mobility_method": mob_method,
            "mobility_reason": mob_reason,
            "key_facility": bool(st.get("key_facility", False)),
            "merged_native_count": merged_cnt,
            "merged_native_ids": native_ids,
            "source_kind": "merged_261202" if merged_cnt > 1 else (matched_old.get("source_kind", "fg_merged") if matched_old else "bg_recovered"),
            "in_safety_curated": bool(st.get("key_facility", False)),
            "description": desc_en,
            "position": pos,
            "dimensions": matched_old.get("dimensions", [0.55, 0.55, 0.70]) if matched_old else [0.55, 0.55, 0.70],
            "observations": max(len(st.get("source_ids", [])), matched_old.get("observations", 1) if matched_old else 1),
            "first": vi[0],
            "last": vi[1],
            "region": matched_old.get("region", "") if matched_old else "",
            "safety": {
                "name_zh": name_zh,
                "name_en": name_en,
                "category_zh": cls_zh,
                "description_zh": desc_zh,
                "review_note_zh": "；".join(review_parts),
            },
            "native_node_url": matched_old.get("native_node_url") if matched_old else None,
            "native_details_url": matched_old.get("native_details_url") if matched_old else None,
            "box_segments": matched_old.get("box_segments") if (matched_old and matched_old.get("box_segments")) else make_obb_segments(pos),
            "crop": crop_url,
            "frame": frame_idx,
            "frame_url": frame_url,
            "box": box,
            "thumbnail_kind": th_kind,
        }
        objects_261202.append(row)

    # 4. Convert 69 Event Memory episodes into interactive event items
    events_261202 = []
    for idx_e, ep in enumerate(episodes):
        sp = ep.get("spatial") or {}
        pos = [round(float(x), 4) for x in (sp.get("position_m") or [0.0, 0.0, 0.0])]
        f_cand = extract_frame_from_sources(ep.get("source_ids", []), sources)
        furl = turl = None
        if f_cand is not None:
            furl, turl = ensure_frame_json(f_cand, timestamps, asset_dirs)
        vi = ep.get("valid_interval") or [ep.get("first_observed_at"), ep.get("first_observed_at")]
        actor = ep.get("actor") or {}
        events_261202.append(
            {
                "id": str(ep["id"]),
                "index": idx_e + 1,
                "episode_kind": str(ep.get("episode_kind") or "action"),
                "event_type": str(ep.get("event_type") or "human_activity"),
                "label": str(ep.get("label") or ep.get("action") or "人物活动"),
                "action": str(ep.get("action") or ""),
                "actor_kind": str(actor.get("kind") or "human"),
                "actor_desc": str(actor.get("description") or ""),
                "participants": ep.get("participants") or [],
                "involved_objects": ep.get("involved_objects") or [],
                "native_node_id": str(ep.get("native_node_id") or ""),
                "position": pos,
                "first": vi[0],
                "last": vi[1],
                "frame": f_cand,
                "frame_url": furl,
                "crop": turl,
            }
        )

    # 5. Assemble upgraded payload
    payload = {
        "meta": {
            **base["meta"],
            "session_id": f"{SESSION} (261202 改进版：去人去碎片 + 可移动属性 + 事件记忆)",
            "objects": len(objects_261202),
            "events_count": len(events_261202),
            "immovable_count": sum(1 for o in objects_261202 if o["mobility"] == "immovable"),
            "movable_count": sum(1 for o in objects_261202 if o["mobility"] == "movable"),
            "unclassified_count": sum(1 for o in objects_261202 if o["class_name"] == "unclassified"),
            "benches_count": sum(1 for o in objects_261202 if o["class_name"] == "bench"),
            "filtered_human_fragments": 69,
            "filtered_vehicle_fragments": 341,
            "new_merges_261202": 7,
        },
        "mesh": base["mesh"],
        "camera": base["camera"],
        "regions": base["regions"],
        "places": base["places"],
        "objects": objects_261202,
        "events": events_261202,
    }

    # 5b. Dynamic counts for UI labels
    n_all = len(objects_261202)
    n_ev = len(events_261202)
    n_bench = sum(1 for o in objects_261202 if o["class_name"] == "bench")
    n_fire = sum(1 for o in objects_261202 if o["class_name"] in {"fire_cabinet", "fire_hydrant", "fire_extinguisher", "emergency_sign"})
    n_box = sum(1 for o in objects_261202 if o["class_name"] in {"electrical_box", "cabinet"})
    n_immov = sum(1 for o in objects_261202 if o["mobility"] == "immovable")
    n_mov = sum(1 for o in objects_261202 if o["mobility"] == "movable")
    n_uncls = sum(1 for o in objects_261202 if o["class_name"] == "unclassified")
    n_vlm = sum(1 for o in objects_261202 if o["mobility_method"] == "vlm")

    # 6. Patch web_template_261130.html cleanly to support 261202 mobility badges, filters, and Event Memory tab
    tpl = TEMPLATE_261130.read_text(encoding="utf-8")

    tpl = tpl.replace(
        ".audit-card.mark-wrong{border-color:#dc2626;background:#fef5f5}",
        ".audit-card.mark-wrong{border-color:#dc2626;background:#fef5f5}\n"
        ".audit-card.mark-bad_box{border-color:#7c3aed;background:#f7f3ff}",
    )
    tpl = tpl.replace(
        ".audit-card-actions button.mark-active-wrong{background:#dc2626;color:#fff;border-color:#dc2626}",
        ".audit-card-actions button.mark-active-wrong{background:#dc2626;color:#fff;border-color:#dc2626}\n"
        ".audit-card-actions button.mark-active-bad_box{background:#7c3aed;color:#fff;border-color:#7c3aed}",
    )
    # Make right-hand detail panel independently scrollable so it never creates blank space under the map
    tpl = tpl.replace(
        ".layout{display:grid;grid-template-columns:320px minmax(420px,1fr) 340px;gap:14px;padding:14px}",
        ".layout{display:grid;grid-template-columns:320px minmax(420px,1fr) 360px;gap:14px;padding:14px;align-items:start}\n"
        ".panel.detail{max-height:calc(66vh + 185px);min-height:660px;overflow-y:auto;overscroll-behavior:contain;scrollbar-gutter:stable}\n"
        "@media(max-width:1150px){.panel.detail{max-height:none;min-height:0;overflow-y:visible}}",
    )

    # Header switch link to 261130 before-improvement version
    tpl = tpl.replace(
        '<a href="全期地图-20260813_152548.html" style="margin-right:14px">对比第一期半尺寸版 (640×360) ↗</a>',
        '<a href="全期地图-20260813_152548-261130全尺寸版.html" style="margin-right:14px">对比 261130 改进前版本 ↗</a>'
        '<a href="全期地图-20260813_152548.html" style="margin-right:14px">对比第一期半尺寸版 ↗</a>',
    )

    # Add Tab ⑤ for Event Memory
    tpl = tpl.replace(
        '<button data-tab="quality">④ 判断哪里还不可靠</button>',
        f'<button data-tab="events">⑤ 事件记忆（{n_ev}条去人活动）</button>\n  <button data-tab="quality">④ 判断哪里还不可靠</button>',
    )

    # Add Event layer checkbox
    tpl = tpl.replace(
        '<label><input type="checkbox" id="layer-unmerged"> 合并前未合并物体（1,205个，紫点）</label>',
        f'<label><input type="checkbox" id="layer-events" checked> 事件记忆发生位置（{n_ev}条，紫点）</label>\n      <label class="hidden"><input type="checkbox" id="layer-unmerged"> 未合并</label>',
    )

    # Update scope dropdown & diagnostic pills for 261202 Live entities
    tpl = tpl.replace(
        """      <select id="object-scope" style="min-width:290px">
        <option value="all" selected>📚 全部收录对象（158 前景 + 找回安全器材与长椅）</option>
        <option value="safety">🛡️ 安全与重点设施精选（含消防/长椅/柜箱/路锥）</option>
        <option value="merged">📦 在线合并后前景物体（158个）</option>
        <option value="dynamic">🏃 动态物体（10个，带轨迹点）</option>
        <option value="unmerged">🧩 合并前未合并物体（1,205个）</option>
      </select>""",
        f"""      <select id="object-scope" style="min-width:300px">
        <option value="all" selected>📚 全部清洗后 Live 实体（{n_all}个 · VLM复核 {n_vlm}个）</option>
        <option value="safety">🛡️ 重点设施（消防/长椅/柜箱/路锥/标牌）</option>
        <option value="immovable">🔒 仅不可移动物体（immovable · {n_immov}个）</option>
        <option value="movable">🚚 仅可移动物体（movable · {n_mov}个）</option>
        <option value="merged_new">🔗 261202 新合并实体（含合并后长椅）</option>
      </select>""",
    )

    tpl = tpl.replace(
        """    <div id="diag-pills" class="audit-pills">
      <button type="button" class="audit-pill active" data-diag="all">全部</button>
      <button type="button" class="audit-pill" data-diag="fire">🔥 消防器材/标识</button>
      <button type="button" class="audit-pill" data-diag="bench">🪑 园区长椅</button>
      <button type="button" class="audit-pill" data-diag="box">⚡ 配电/金属柜箱</button>
      <button type="button" class="audit-pill" data-diag="cone">🚧 路锥/围挡</button>
      <button type="button" class="audit-pill" data-diag="sign">🪧 警示/标牌</button>
      <button type="button" class="audit-pill" data-diag="car_part">🚗 疑似车辆零件过分割</button>
      <button type="button" class="audit-pill" data-diag="cloth_part">👕 疑似衣物/人体过分割</button>
      <button type="button" class="audit-pill" data-diag="marked_issue">⚠️ 仅看已标异常</button>
    </div>""",
        f"""    <div id="diag-pills" class="audit-pills">
      <button type="button" class="audit-pill active" data-diag="all">全部 ({n_all})</button>
      <button type="button" class="audit-pill" data-diag="vlm">👁️ VLM 已复核 ({n_vlm})</button>
      <button type="button" class="audit-pill" data-diag="bench">🪑 合并后长椅 ({n_bench})</button>
      <button type="button" class="audit-pill" data-diag="fire">🔥 消防设施 ({n_fire})</button>
      <button type="button" class="audit-pill" data-diag="box">⚡ 配电/柜箱 ({n_box})</button>
      <button type="button" class="audit-pill" data-diag="cone">🚧 路锥/围挡</button>
      <button type="button" class="audit-pill" data-diag="sign">🪧 标牌</button>
      <button type="button" class="audit-pill" data-diag="immovable">🔒 不可移动 ({n_immov})</button>
      <button type="button" class="audit-pill" data-diag="movable">🚚 可移动 ({n_mov})</button>
      <button type="button" class="audit-pill" data-diag="unclassified">❓ 未分类 ({n_uncls})</button>
      <button type="button" class="audit-pill" data-diag="marked_issue">⚠️ 已标异常</button>
    </div>""",
    )

    # Add bottom Event Memory gallery right after #object-controls
    tpl = tpl.replace(
        '    <div id="objects" class="result-list audit-grid"></div>\n  </section>',
        '    <div id="objects" class="result-list audit-grid"></div>\n  </section>\n'
        '  <section id="event-controls" class="panel wide hidden">\n'
        '    <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:10px;margin-bottom:10px">\n'
        '      <h2 style="margin:0">📅 261202 事件记忆总览（共 69 条 · 人物活动已从物体节点剥离）</h2>\n'
        '      <input id="event-search" type="search" placeholder="搜索事件描述、动作、服装或帧号…" style="min-width:260px">\n'
        '    </div>\n'
        '    <p id="event-found" class="muted"></p>\n'
        '    <div id="events-grid" class="audit-grid"></div>\n'
        '  </section>',
    )

    # Inject JS enhancements for 261202 scopes, mobility badges, unclassified filter, and Event Memory tab + map dots
    tpl = tpl.replace(
        """function activePool(){
    const s=$('object-scope')?.value||'safety';
    if(s==='safety')return MAP.objects.filter(o=>o.in_safety_curated);
    if(s==='merged')return MAP.objects.filter(o=>o.source_kind==='fg_merged');
    if(s==='dynamic')return MAP.objects.filter(o=>Boolean(EXTRAS.dynamic_by_id[String(o.id)]));
    if(s==='unmerged')return unmergedPool;
    return MAP.objects;
}""",
        """function activePool(){
    const s=$('object-scope')?.value||'all';
    if(s==='safety')return MAP.objects.filter(o=>o.in_safety_curated);
    if(s==='immovable')return MAP.objects.filter(o=>o.mobility==='immovable');
    if(s==='movable')return MAP.objects.filter(o=>o.mobility==='movable');
    if(s==='merged_new')return MAP.objects.filter(o=>(o.merged_native_count||1)>1);
    return MAP.objects;
}""",
    )

    tpl = tpl.replace(
        "const texts={",
        "const texts={\n        events:['事件记忆（去人剥离 + 动态记录）','261202 改进版已把 69 条人物记录从物体节点剥离进事件记忆（紫色圆点），下方可逐条查看触发原图与时间。'],",
    )
    tpl = tpl.replace(
        "$('object-controls').classList.toggle('hidden',t!=='objects'&&t!=='environment');",
        "$('object-controls').classList.toggle('hidden',t!=='objects'&&t!=='environment');\n    $('event-controls').classList.toggle('hidden',t!=='events');\n    if($('layer-events'))$('layer-events').checked=(t==='events');",
    )
    tpl = tpl.replace(
        "if(t==='objects'||t==='environment')search();",
        "if(t==='objects'||t==='environment')search();\n    if(t==='events')renderEvents();",
    )
    tpl = tpl.replace(
        """        if(diagFilter==='fire'&&cat!=='消防器材与标识')return false;
        if(diagFilter==='bench'&&cat!=='园区长椅'&&!/\\bbench\\b/i.test(o.description||''))return false;
        if(diagFilter==='box'&&cat!=='配电与安全柜箱')return false;
        if(diagFilter==='cone'&&cat!=='路锥与隔离设施')return false;
        if(diagFilter==='sign'&&cat!=='安全与警示标牌')return false;
        if(diagFilter==='car_part'&&dtag!=='car_part')return false;
        if(diagFilter==='cloth_part'&&dtag!=='cloth_part')return false;""",
        """        if(diagFilter==='fire'&&!['fire_cabinet','fire_hydrant','fire_extinguisher','emergency_sign'].includes(o.class_name))return false;
        if(diagFilter==='bench'&&o.class_name!=='bench')return false;
        if(diagFilter==='box'&&!['electrical_box','cabinet'].includes(o.class_name))return false;
        if(diagFilter==='cone'&&!['traffic_cone','barrier'].includes(o.class_name))return false;
        if(diagFilter==='sign'&&!['sign','temporary_sign'].includes(o.class_name))return false;
        if(diagFilter==='vlm'&&o.mobility_method!=='vlm')return false;
        if(diagFilter==='immovable'&&o.mobility!=='immovable')return false;
        if(diagFilter==='movable'&&o.mobility!=='movable')return false;
        if(diagFilter==='unclassified'&&o.class_name!=='unclassified')return false;""",
    )
    tpl = tpl.replace(
        "if(diagFilter==='marked_issue'&&mk!=='split'&&mk!=='wrong')return false;",
        "if(diagFilter==='marked_issue'&&mk!=='split'&&mk!=='wrong'&&mk!=='bad_box')return false;",
    )
    tpl = tpl.replace(
        """    let ok=0,sp=0,wr=0;
    for(const v of Object.values(auditMarks)){if(v==='ok')ok++;else if(v==='split')sp++;else if(v==='wrong')wr++}
    el.textContent=`已核对 ${ok+sp+wr} 个 · ✅ 正确 ${ok} · ✂️ 过分割 ${sp} · ❌ 误识别 ${wr}`;""",
        """    let ok=0,sp=0,wr=0,bb=0;
    for(const v of Object.values(auditMarks)){if(v==='ok')ok++;else if(v==='split')sp++;else if(v==='wrong')wr++;else if(v==='bad_box')bb++}
    el.textContent=`已核对 ${ok+sp+wr+bb} 个 · ✅ 正确 ${ok} · ✂️ 过分割 ${sp} · ❌ 误识别 ${wr} · 📦 框选错误 ${bb}`;""",
    )
    tpl = tpl.replace(
        "const [tagTxt,tagCls]=sourceTagLabel(o.source_kind);\n        const sb=document.createElement('span');sb.className='badge '+tagCls;sb.textContent=tagTxt;badges.append(sb);",
        "const mb=document.createElement('span');mb.className='badge '+(o.mobility==='immovable'?'badge-fg':'badge-warn');mb.textContent=(o.mobility==='immovable'?'🔒 不可移动':'🚚 可移动')+(o.mobility_method==='vlm'?' · VLM':' · 规则兜底');badges.append(mb);\n        if((o.merged_native_count||1)>1){const mg=document.createElement('span');mg.className='badge badge-bg';mg.textContent='🔗 已合并 '+o.merged_native_count+' 个原节点';badges.append(mg);}",
    )

    # Inject live server-backed review API + per-card note input
    tpl = tpl.replace(
        '<span id="audit-stats" class="audit-stats">已核对 0 个</span>',
        '<span id="audit-stats" class="audit-stats">已核对 0 个</span>'
        '<span id="server-sync-status" class="badge badge-fg">☁️ 审核结果直存服务器</span>',
    )
    tpl = tpl.replace(
        "const AUDIT_KEY='daaam_audit_261130_v1';\nlet auditMarks={};\ntry{auditMarks=JSON.parse(localStorage.getItem(AUDIT_KEY)||'{}')||{}}catch(e){auditMarks={}}",
        """const AUDIT_KEY='daaam_audit_261202_v2';
let auditMarks={};
let auditNotes={};
try{
    const saved=JSON.parse(localStorage.getItem(AUDIT_KEY)||'{}')||{};
    auditMarks=saved.marks||{};auditNotes=saved.notes||{};
}catch(e){auditMarks={};auditNotes={}}
async function syncReviewToServer(oid){
    const o=objects.get(String(oid));
    const payload={id:String(oid),mark:auditMarks[String(oid)]||'',note:auditNotes[String(oid)]||'',name_zh:o?.safety?.name_zh||'',class_name:o?.class_name||'',frame:o?.frame??null,position:o?.position||null};
    const pill=$('server-sync-status');
    try{
        if(pill)pill.textContent='☁️ 正在同步服务器…';
        const res=await fetch('/api/review-261202',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
        if(!res.ok)throw Error('HTTP '+res.status);
        const r=await res.json();
        if(pill){pill.className='badge badge-fg';pill.textContent='☁️ 已直存服务器 ('+r.saved_count+'条 · '+(r.updated_at||'').slice(11)+')';}
    }catch(err){
        if(pill){pill.className='badge badge-warn';pill.textContent='⚠️ 仅存浏览器本地（服务未连：'+err.message+'）';}
    }
}
async function loadReviewFromServer(){
    try{
        const res=await fetch('/api/review-261202');
        if(!res.ok)return;
        const data=await res.json();
        const items=data.items||{};
        let loaded=0;
        for(const [k,v] of Object.entries(items)){
            if(v.mark)auditMarks[k]=v.mark;
            if(v.note)auditNotes[k]=v.note;
            loaded++;
        }
        try{localStorage.setItem(AUDIT_KEY,JSON.stringify({marks:auditMarks,notes:auditNotes}))}catch(e){}
        updateAuditStats();
        const pill=$('server-sync-status');
        if(pill&&loaded>0){pill.className='badge badge-fg';pill.textContent='☁️ 已加载服务器审核记录 ('+loaded+'条)';}
        if(mode==='objects'||mode==='environment')search(false);
    }catch(e){}
}""",
    )
    tpl = tpl.replace(
        "try{localStorage.setItem(AUDIT_KEY,JSON.stringify(auditMarks))}catch(e){}",
        "try{localStorage.setItem(AUDIT_KEY,JSON.stringify({marks:auditMarks,notes:auditNotes}))}catch(e){}",
    )
    tpl = tpl.replace(
        """        for(const [val,lbl,cls] of [['ok','✅ 正确','mark-active-ok'],['split','✂️ 过分割','mark-active-split'],['wrong','❌ 误识别','mark-active-wrong']]){
            const mb=document.createElement('button');
            mb.type='button';mb.textContent=lbl;
            if(mk===val)mb.className=cls;
            mb.onclick=()=>{
                if(auditMarks[oid]===val)delete auditMarks[oid];
                else auditMarks[oid]=val;
                saveAuditMarks();
                search(false);
            };
            actions.append(mb);
        }
        card.append(actions);""",
        """        for(const [val,lbl,cls] of [['ok','✅ 正确','mark-active-ok'],['split','✂️ 过分割','mark-active-split'],['wrong','❌ 误识别','mark-active-wrong'],['bad_box','📦 框选错误','mark-active-bad_box']]){
            const mb=document.createElement('button');
            mb.type='button';mb.textContent=lbl;
            if(mk===val)mb.className=cls;
            mb.onclick=()=>{
                if(auditMarks[oid]===val)delete auditMarks[oid];
                else auditMarks[oid]=val;
                saveAuditMarks();
                syncReviewToServer(oid);
                search(false);
            };
            actions.append(mb);
        }
        card.append(actions);
        const noteRow=document.createElement('div');
        noteRow.style.cssText='display:flex;gap:6px;align-items:center;margin-top:4px';
        const noteIn=document.createElement('input');
        noteIn.type='text';
        noteIn.value=auditNotes[oid]||'';
        noteIn.placeholder='填真实类别或备注（如：蓝色A字停车牌+井盖）回车直存服务器…';
        noteIn.style.cssText='flex:1;font-size:12px;padding:4px 8px;border:1px solid #c9d6d2;border-radius:5px';
        const saveNote=()=>{
            const v=noteIn.value.trim();
            if(v)auditNotes[oid]=v; else delete auditNotes[oid];
            saveAuditMarks();
            syncReviewToServer(oid);
        };
        noteIn.onchange=saveNote;
        noteIn.onkeydown=e=>{if(e.key==='Enter'){e.preventDefault();saveNote();noteIn.blur()}};
        noteRow.append(noteIn);
        card.append(noteRow);""",
    )
    tpl = tpl.replace(
        "const items=Object.entries(auditMarks).map(([id,mark])=>{",
        "const allIds=[...new Set([...Object.keys(auditMarks),...Object.keys(auditNotes)])];\n    const items=allIds.map(id=>{const mark=auditMarks[id]||'';const note=auditNotes[id]||'';",
    )
    tpl = tpl.replace(
        "return {id,mark,name_zh:o?.safety?.name_zh||'',category_zh:o?.safety?.category_zh||'',source_kind:o?.source_kind||'',description:o?.description||'',position:o?.position||null,frame:o?.frame??null};",
        "return {id,mark,note,name_zh:o?.safety?.name_zh||'',class_name:o?.class_name||'',category_zh:o?.safety?.category_zh||'',source_kind:o?.source_kind||'',description:o?.description||'',position:o?.position||null,frame:o?.frame??null};",
    )

    # Render purple event dots on 2D canvas + event gallery renderer
    tpl = tpl.replace(
        "if($('layer-objects').checked){",
        "if($('layer-events')?.checked&&MAP.events){\n        for(const ev of MAP.events){\n            dot(projection2D(ev.position),4.4,'#7c3aed',true);\n        }\n    }\n    if($('layer-objects').checked){",
    )
    tpl = tpl.replace(
        "selectMode(location.hash.startsWith('#object=')",
        """function renderEvents(){
    const q=($('event-search')?.value||'').trim().toLowerCase();
    const list=(MAP.events||[]).filter(ev=>{
        if(!q)return true;
        return [ev.id,ev.event_type,ev.label,ev.action,ev.actor_desc,String(ev.frame||'')].join(' ').toLowerCase().includes(q);
    });
    $('event-found').textContent=`共 ${(MAP.events||[]).length} 条事件记忆 · 当前匹配 ${list.length} 条（已全部列出）`;
    const grid=$('events-grid');grid.replaceChildren();
    for(const ev of list){
        const card=document.createElement('div');card.className='audit-card';
        const top=document.createElement('div');top.className='audit-card-top';
        if(ev.crop){const im=document.createElement('img');im.src=ev.crop;im.loading='lazy';im.alt='事件原帧';top.append(im)}
        const meta=document.createElement('div');meta.className='audit-card-meta';
        meta.innerHTML=`<div class="audit-card-title">#${ev.index} ${escape(ev.event_type)} · ${escape(ev.label)}</div>
            <div style="margin-top:4px"><span class="badge badge-warn">👤 ${escape(ev.actor_kind)}</span><span class="badge">第 ${ev.frame??'—'} 帧</span></div>`;
        top.append(meta);card.append(top);
        const desc=document.createElement('div');desc.className='audit-card-desc';
        desc.textContent=ev.actor_desc||ev.label;card.append(desc);
        const info=document.createElement('div');info.className='muted';
        info.textContent=`坐标 [${ev.position[0].toFixed(1)}, ${ev.position[1].toFixed(1)}] m · ${date(ev.first)}`;
        card.append(info);
        const act=document.createElement('div');act.className='audit-card-actions';
        const btn=document.createElement('button');btn.type='button';btn.textContent='📍 地图定位 + 看 1280×720 原图';
        btn.onclick=async()=>{
            const [rx,ry]=rotateWorld(ev.position);
            flatView=fitView([rx-6,rx+6,ry-6,ry+6]);scheduleFlat();
            $('intro').classList.add('hidden');$('selection').classList.remove('hidden');$('region-detail').classList.add('hidden');
            $('detail-title').textContent='📅 事件记忆详情 #'+ev.index;
            $('object-name').textContent=ev.event_type+' · '+ev.label;
            $('object-category').textContent='演员：'+ev.actor_kind+' · 关联物体：'+(ev.participants.length?ev.participants.join(', '):'无');
            $('description-zh').textContent='';$('description').textContent=ev.actor_desc||ev.label;
            $('description-zh-label').classList.add('hidden');$('description-en-label').classList.remove('hidden');
            $('review-note').textContent='原生来源节点 ID：'+ev.native_node_id+'（已从 OBJECTS 剥离至 Delta 事件记忆）';
            $('review-note').classList.remove('hidden');
            $('observation').textContent='时间：'+date(ev.first)+' ～ '+date(ev.last)+'（北京时间）';
            $('native-details').classList.add('hidden');
            const gen=++photoRevision;
            if(ev.frame_url)await loadPhoto({frame_url:ev.frame_url,thumbnail_kind:'frame_context'},gen);
            window.scrollTo({top:0,behavior:'smooth'});
        };
        act.append(btn);card.append(act);grid.append(card);
    }
}
if($('event-search'))$('event-search').oninput=renderEvents;
if($('layer-events'))$('layer-events').onchange=()=>scheduleFlat();
loadReviewFromServer();
selectMode(location.hash.startsWith('#object=')""",
    )

    json_str = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    page = (
        tpl.replace("__PLOTLY__", get_plotlyjs())
        .replace("__DATA__", json_str)
        .replace("__SESSION__", f"{SESSION} · 261202 改进版（{n_all} Live实体 · VLM复核 {n_vlm} · {n_ev} 事件记忆）")
    )

    atomic_write_json(OUT_LOCAL / "map-evidence-261202.json", payload)
    atomic_write_text(OUT_LOCAL / PAGE_NAME, page)
    atomic_write_text(GUIDE_DIR / PAGE_NAME, page)

    # Also add a quick link from 261130 HTML header to 261202 HTML
    html_261130 = GUIDE_DIR / f"全期地图-{SESSION}-261130全尺寸版.html"
    if html_261130.is_file():
        old_txt = html_261130.read_text(encoding="utf-8")
        link_tag = f'<a href="{PAGE_NAME}" style="margin-right:14px;font-weight:700;color:#ffe082">查看 261202 改进版 (191实体+69事件) ↗</a>'
        if PAGE_NAME not in old_txt and '<a href="全期地图-20260813_152548.html"' in old_txt:
            atomic_write_text(html_261130, old_txt.replace('<a href="全期地图-20260813_152548.html"', link_tag + '<a href="全期地图-20260813_152548.html"', 1))

    print(
        json.dumps(
            {
                "url": f"http://localhost:8766/guide/{PAGE_NAME}",
                "guide_html": str(GUIDE_DIR / PAGE_NAME),
                "local_html": str(OUT_LOCAL / PAGE_NAME),
                "live_objects": len(objects_261202),
                "events": len(events_261202),
                "immovable": payload["meta"]["immovable_count"],
                "movable": payload["meta"]["movable_count"],
                "benches": payload["meta"]["benches_count"],
                "unclassified": payload["meta"]["unclassified_count"],
                "elapsed_s": round(time.monotonic() - t0, 2),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
