#!/usr/bin/env python3
"""Publish the latest run, the two-session evidence viewer and the place-history index."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import shutil
import sqlite3
from functools import partial
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from build_memory import run_fingerprint
from evaluate_realtime import load_gt_phase2_objects, match_objects
from history_crops import prepare_history_crops, read_history_map
from retrieval import DEFAULT_DB, Memory
from v4_review_payload import build_review_payload, comparison_file
from workspace_paths import CROSS_SESSION, HERE, PROJECT

CLASS_ZH = {
    "barrier": "围挡/路障",
    "bench": "园区长椅",
    "bicycle": "自行车",
    "motorcycle": "摩托车",
    "fire_hydrant": "消防栓",
    "building": "建筑/墙体",
    "bus": "大巴",
    "car": "汽车",
    "cart": "手推车",
    "drain_grate": "排水格栅/井盖",
    "electrical_box": "配电箱",
    "fire_cabinet": "灭火器箱/消防柜",
    "furniture": "家具",
    "lamp_post": "路灯柱",
    "pillar": "柱子/立柱",
    "potted_plant": "绿植 / 盆栽",
    "railing": "护栏",
    "shelf": "货架",
    "sign": "标牌/指示牌",
    "temporary_sign": "临时警示牌",
    "traffic_cone": "路锥",
    "trash_can": "垃圾桶",
    "tree": "树木",
    "door": "门",
    "charging_station": "充电桩",
}

GUIDE_DIR = PROJECT / "daaam-runtime/multi-session-20261031/technical-guide"
BASE_HTML = CROSS_SESSION / "legacy-layout-viewer/全期地图-20260813-0827-两期版.html"
V4_DIR = HERE / "runs/full-0827-v4-reviewed"
V41_DIR = HERE / "runs/full-0827-v41-reviewed"
GROUPED_DIR = HERE / "runs/full-0827-v41-grouped-reviewed"
INSTANCES_DIR = HERE / "runs/full-0827-v41-instances-reviewed"
ASSETS_DIR = HERE / "runs/full-0827-v41-assets"
VIEWS_DIR = HERE / "runs/full-0827-v41-views"
GROUND_DIR = HERE / "runs/full-0827-v41-ground"
FURNITURE_DIR = HERE / "runs/full-0827-v41-furniture-reviewed"
CURRENT_RUNS = (GROUND_DIR, VIEWS_DIR, ASSETS_DIR, INSTANCES_DIR, FURNITURE_DIR, GROUPED_DIR, V41_DIR)
P2_DATASET = PROJECT / "daaam-runtime/multi-session-20261031/datasets/20260827_151638"
REVIEWED_DB = HERE / "backup/master_memory-reviewed.sqlite3"


def make_crop_jpeg(frame_idx: int, box: list[int], view=None, member_boxes=None, dataset=P2_DATASET) -> bytes:
    img_path = dataset / "rgb" / f"{frame_idx:06d}.png"
    if not img_path.is_file():
        return b""
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        return b""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    color = (0, 211, 255)
    if member_boxes:
        for n, entry in enumerate(member_boxes, 1):
            a,b,c,d = map(int, entry["bbox"])
            cv2.rectangle(img, (a,b), (c,d), color, 2)
            cv2.putText(img, str(entry.get("member_number", n)), (a, max(18,b-4)), cv2.FONT_HERSHEY_SIMPLEX, .56, color, 2)
    elif view and view.get("source") == "railing_sections" and view.get("component_boxes"):
        for a, b, c, d in view["component_boxes"]:
            cv2.rectangle(img, (a, b), (c, d), color, 2)
    elif view and view.get("polygons"):
        mask = np.zeros((h, w), dtype=np.uint8)
        contours = [np.asarray(p, dtype=np.int32) for p in view["polygons"]]
        for contour in contours:
            cv2.fillPoly(mask, [contour], 1)
        for polygon in view.get("exclude_polygons", []):
            cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 0)
        covered = mask != 0
        img[covered] = (img[covered].astype(np.float32) * .70 + np.asarray(color) * .30).astype(np.uint8)
        cv2.polylines(img, contours, True, color, 2)
    else:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
    bw, bh = max(20, x2 - x1), max(20, y2 - y1)
    pad_x, pad_y = int(0.45 * bw) + 24, int(0.45 * bh) + 24
    cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
    cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
    crop = img[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return b""
    ch, cw = crop.shape[:2]
    scale = min(480.0 / max(1, cw), 360.0 / max(1, ch), 1.0)
    if scale < 1.0:
        crop = cv2.resize(
            crop, (max(1, int(cw * scale)), max(1, int(ch * scale))), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    return buf.tobytes() if ok else b""


def build_v4_payload(run: Path, *, inline_crops: bool) -> tuple[dict, dict[str, Path]]:
    eval_data = json.loads((run / "evaluation.json").read_text(encoding="utf-8"))
    tracks = json.loads((run / "tracks.json").read_text(encoding="utf-8"))
    from track_quality import select_run

    selected, deferred = select_run(run)
    quality = {r["track_id"]: r for r in [*selected, *deferred]}
    gt_objs = load_gt_phase2_objects(REVIEWED_DB)
    desc_by_id = {}
    with sqlite3.connect(REVIEWED_DB.as_uri() + "?mode=ro", uri=True) as conn:
        for eid, desc_zh in conn.execute("SELECT entity_id, desc_zh FROM entities WHERE desc_zh IS NOT NULL"):
            desc_by_id[eid] = desc_zh

    def match(subset):
        pairs, _, _ = match_objects(gt_objs, subset, class_aware=True, gate_m=2.8)
        result = {}
        for gi, pj, d_xy in pairs:
            eid = gt_objs[gi]["entity_id"]
            gt_cls = gt_objs[gi]["class_name"]
            result[subset[pj]["track_id"]] = {
                "gt_entity_id": eid,
                "gt_class": gt_cls,
                "gt_class_zh": CLASS_ZH.get(gt_cls, gt_cls),
                "gt_desc_zh": desc_by_id.get(eid, ""),
                "dist_m": round(float(d_xy), 2),
            }
        return result

    matched_by_pred = match(tracks)
    selected_matches = match(selected)
    summary = {
        "selected": len(selected),
        "deferred": len(deferred),
        "matched": len(selected_matches),
        "recall": len(selected_matches) / len(gt_objs),
        "precision": len(selected_matches) / max(1, len(selected)),
    }
    (run / "quality.json").write_text(
        json.dumps(
            {
                **summary,
                "tracks": [
                    {k: r[k] for k in ("track_id", "quality_reason", "quality_status", "quality_score")}
                    for r in quality.values()
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    from concurrent.futures import ThreadPoolExecutor

    def track_crop(t):
        view = next((v for v in t.get("instance_views", []) if v["frame_idx"] == t["best_frame"]), None)
        return make_crop_jpeg(int(t["best_frame"]), t["best_box"], view)

    with ThreadPoolExecutor(max_workers=6) as pool:
        crops = list(pool.map(track_crop, tracks))

    crop_assets = {}
    crop_dir = run / "track-crops"
    if not inline_crops:
        crop_dir.mkdir(exist_ok=True)

    def crop_url(crop, prefix):
        if not crop:
            return ""
        if inline_crops:
            return "data:image/jpeg;base64," + base64.b64encode(crop).decode("ascii")
        digest = hashlib.sha256(crop).hexdigest()[:20]
        name = f"{prefix}-{digest}.jpg"
        asset = crop_dir / name
        if not asset.is_file():
            tmp = crop_dir / (".new-" + uuid4().hex)
            tmp.write_bytes(crop)
            os.replace(tmp, asset)
        crop_assets[name] = asset
        return "/guide/" + name

    v4_tracks = []
    for t, crop in zip(tracks, crops, strict=True):
        m = matched_by_pred.get(t["track_id"])
        rule = quality[t["track_id"]]
        cls_en = t["class_name"]
        sections = next((v["component_boxes"] for v in t.get("instance_views", [])
                         if v["frame_idx"] == t["best_frame"] and v.get("source") == "railing_sections"), [])
        v4_tracks.append(
            {
                "track_id": t["track_id"],
                "parts": t.get("merged_track_ids", [t["track_id"]]),
                "fragment_track_ids": t.get("fragment_track_ids", []),
                "evidence_note": t.get("semantic_review",{}).get("reason",""),
                "part_count": sum(len(o.get("parts", [])) for o in t.get("observations", []))
                + sum(len(part["observations"]) for part in t.get("parts", [])),
                "association": ("仅观测补录" if t.get("association",{}).get("observation_only")
                                else t.get("association", {}).get("action")),
                "autolink": t.get("matched_entity_id"),
                "group_entity_id": t.get("group_entity_id"),
                "is_group_overview": bool(t.get("group_observation")),
                "original_class": t.get("original_class_name"),
                "class_name": cls_en,
                "appearance": t.get("appearance"),
                "asset_evidence": t.get("asset_evidence"),
                "section_boxes": sections,
                "class_zh": (t.get("furniture_auto") or t.get("furniture_review") or {}).get("name")
                or ("圆形井盖" if (t.get("category_review") or {}).get("shape") == "cover" else None)
                or {"striped_cone": "黄黑路锥", "warning_cone": "警示路锥", "parking_a_frame": "A 字停车标牌",
                    "reflective_post": "反光立柱"}.get(t.get("subtype")) or CLASS_ZH.get(cls_en, cls_en),
                "furniture_auto": t.get("furniture_auto"),
                "subtype": t.get("subtype"),
                "part_track_ids": t.get("part_track_ids", []),
                "furniture_reviewed": bool(t.get("furniture_review")),
                "independent_views": len(t.get("instance_views", [])),
                "mobility": t["mobility"],
                "num_obs": t["num_obs"],
                "first_frame": t["first_frame"],
                "last_frame": t["last_frame"],
                "best_frame": t["best_frame"],
                "best_box": t["best_box"],
                "position_m": t["position_m"],
                "dimensions_m": t["dimensions_m"],
                "sources": t["sources"],
                "matched_gt": m is not None,
                "gt_match": m,
                "full_match": m,
                "selected_match": selected_matches.get(t["track_id"]),
                "quality": rule["quality_status"],
                "why": rule["quality_reason"],
                "crop": crop_url(crop, f"track-v4-{t['track_id']}"),
            }
        )
    # Sort matched first, then by num_obs descending
    v4_tracks.sort(key=lambda x: (0 if x["matched_gt"] else 1, -x["num_obs"]))

    groups_path = run / "groups.json"
    groups = json.loads(groups_path.read_text()) if groups_path.is_file() else []
    for group in groups:
        frame, box = group["overview_frame"], group["overview_box"]
        boxes = group.get("member_reference_boxes", []) if group["member_reference_frame"] == frame else []
        for ref in group.get("references", [])[1:]:
            photo = make_crop_jpeg(ref["frame"],ref["bbox"],member_boxes=ref["boxes"])
            ref["crop"] = crop_url(photo, "group-extra")
        boxes.sort(key=lambda b: group["member_entity_ids"].index(b["entity_id"]))
        group["crop"] = crop_url(make_crop_jpeg(frame, box, member_boxes=boxes), "group-v4") if frame is not None and box else ""

    return {
        "quality": summary,
        "reloc": eval_data["relocalization"],
        "runtime": eval_data["runtime"],
        "fps": eval_data["realtime_fps"],
        "obj": {k: v for k, v in eval_data["object_detection"].items() if k != "per_class"},
        "per_class": eval_data["object_detection"]["per_class"],
        "changes": eval_data["change_detection"],
        "tracks": v4_tracks,
        "groups": groups,
    }, crop_assets


V4_CSS = """
<style id="v4-showcase-style">
.v4-banner{margin:10px 16px 0;padding:12px 16px;background:linear-gradient(135deg,#0f3b47,#17596a);color:#fff;border-radius:10px;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;box-shadow:0 4px 14px rgba(15,59,71,.16)}
.v4-group-detail{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin-top:8px}
.v4-kpis{display:flex;flex-wrap:wrap;gap:10px}
.v4-kpi{background:rgba(255,255,255,.12);padding:6px 11px;border-radius:7px;font-size:12px;line-height:1.4}
.v4-kpi b{display:block;font-size:14px;color:#ffe082}
.v4-actions{display:flex;gap:8px;flex-wrap:wrap}
.v4-btn{display:inline-block;padding:7px 13px;border-radius:7px;font-size:13px;font-weight:700;text-decoration:none;background:#ffe082;color:#12333d}
.v4-btn.alt{background:rgba(255,255,255,.18);color:#fff;border:1px solid rgba(255,255,255,.35)}
#v4-panel{margin:14px 16px 28px;padding:16px;background:#fff;border:1px solid #d5e0db;border-radius:10px}
.v4-toolbar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin-bottom:12px}
.v4-toolbar select,.v4-toolbar input{padding:6px 10px;border:1px solid #bfd0c9;border-radius:6px;font-size:13px}
.v4-review-nav{display:flex;flex-wrap:wrap;gap:8px 16px;margin:12px 0;font-size:13px}
.v4-review-nav a{color:#0f5e6e;font-weight:700}
.v4-review-section-title{font-size:15px;color:#123b43;margin:16px 0 8px}
.v4-changes{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:10px;margin-bottom:14px}
.v4-chg{padding:10px 12px;border-radius:8px;border:1px solid #dce6e2;background:#f8fbfa;font-size:12.5px;line-height:1.5}
.v4-track-pagination{display:flex;align-items:center;justify-content:center;gap:10px;margin:10px 0;color:#173e48;font-size:13px}
.v4-track-pagination[hidden]{display:none}
.v4-track-pagination button:disabled{cursor:default}
.v4-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:10px}
.v4-card{display:flex;flex-direction:column;border:1px solid #dce6e2;border-radius:8px;overflow:hidden;background:#fff;cursor:pointer;transition:box-shadow .15s,border-color .15s}
.v4-card:hover,.v4-card.active{border-color:#0f5e6e;box-shadow:0 3px 10px rgba(15,94,110,.15)}
.v4-card img{width:100%;height:132px;flex-shrink:0;object-fit:cover;background:#eef3f1;display:block}
.v4-track-zoom{position:relative;display:block;width:100%;padding:0;border:0;border-radius:0;cursor:zoom-in}
.v4-track-zoom:focus-visible{outline:3px solid #0c6877;outline-offset:-3px}
.v4-track-zoom-label{position:absolute;right:6px;bottom:6px;padding:3px 7px;border-radius:4px;background:#16363cf2;color:#fff;font-size:12px;line-height:1.4}
.v4-track-image-viewer{box-sizing:border-box;width:min(900px,calc(100% - 24px));max-height:calc(100dvh - 24px);padding:14px;border:1px solid #b7d4cd;border-radius:10px;background:#fff;color:#173e48}
.v4-track-image-viewer::backdrop{background:#0c181ed1}
.v4-track-image-heading{display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px}
.v4-track-image-heading strong{margin-right:auto}
.v4-track-image-viewer img{display:block;width:100%;height:min(72dvh,700px);object-fit:contain;border-radius:6px;background:#edf5f3}
.v4-card-body{display:flex;flex-direction:column;flex:1;padding:8px 10px;font-size:12px;line-height:1.5}
.v4-badge{display:inline-block;padding:1px 6px;border-radius:4px;font-size:11px;font-weight:700}
.v4-badge.hit{background:#dcfce7;color:#166534}
.v4-badge.miss{background:#ffedd5;color:#9a3412}
#v4-occlusion, #source-badges .v4-occlusion{background:#fff1da;color:#863610;border:1px solid #e1a357;font-weight:700}
#source-badges .v4-occlusion{margin:4px 0;padding:4px 7px;font-size:13px}
#v4-frame-context{margin:6px 0 0;color:#17434a;font-size:14px}
#v4-frame-context summary{cursor:pointer;font-weight:bold;padding:7px;background:#e5f2ef;border-radius:6px}
#v4-frame-viewer{box-sizing:border-box;max-width:96vw;max-height:96dvh;border:1px solid #b7d4cd;border-radius:10px;padding:10px}
#v4-frame-viewer::backdrop{background:#0c181ed1}
#v4-frame-body [hidden],#v4-frame-body[hidden],#v4-frame-switch[hidden]{display:none}
#v4-frame-switch{margin-top:6px}
.v4-frame-tools{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:6px 0;font-size:13px}
.v4-frame-tools label{margin:0;cursor:pointer}
.v4-frame-tools a{margin-left:auto;color:#075762}
#v4-frame-photo{position:relative;display:block;width:100%;padding:0;border:0;cursor:zoom-in}
#v4-frame-viewer #v4-frame-photo{cursor:zoom-out}
#v4-frame-image{display:block;width:100%;height:auto}
#v4-frame-box,.v4-section-box{position:absolute;box-sizing:border-box;pointer-events:none;border:2px solid #ffda00;box-shadow:0 0 0 1px #261f05,inset 0 0 0 1px #261f05}
.map-source-bar{display:inline-flex;flex-wrap:wrap;align-items:center;gap:6px}
.source-chip{display:inline-flex;align-items:center;gap:5px;padding:5px 10px;border:1px solid #b9cdcb;border-radius:999px;background:#fff;color:#183943;font-size:13px;font-weight:600;cursor:pointer;user-select:none;transition:all .15s}
.source-chip:hover{border-color:#0f5e6e;background:#f2faf8}
.source-chip.active{background:#0f5e6e;border-color:#0f5e6e;color:#fff}
.source-chip.realtime.active{background:#157f5d;border-color:#157f5d;color:#fff}
.source-chip input{margin:0;accent-color:#0f5e6e;cursor:pointer}
.source-presets{display:inline-flex;align-items:center;gap:4px;margin-left:4px;padding-left:8px;border-left:1px solid #d5e2df}
.source-preset{padding:4px 8px;border:1px solid #c5d6d2;border-radius:6px;background:#f7fbfa;color:#234f57;font-size:12px;cursor:pointer}
.source-preset:hover{background:#e7f3f0;border-color:#0f5e6e}
</style>
"""

V4_TRACK_PAGER = """
  <nav class="v4-track-pagination" aria-label="物体轨迹分页" hidden>
    <button type="button" class="v4r-button" data-track-page="prev" aria-controls="v4-grid">上一页</button>
    <span data-track-page-current aria-live="polite"></span>
    <button type="button" class="v4r-button" data-track-page="next" aria-controls="v4-grid">下一页</button>
  </nav>
"""

V4_PANEL_HTML = """
<section id="v4-panel" class="hidden">
  <div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:10px">
    <h2 style="margin:0;font-size:17px;color:#123b47">v4 巡检结果与人工复核（08-27 {scope}）</h2>
    <button id="v4-occlusion" type="button" class="hidden" title="查看前后期和近处前景对比"></button>
  </div>
  <nav class="v4-review-nav" aria-label="v4 复核内容">
    <a href="#v4-track-title">物体轨迹（{total}）</a>
    <a href="#v4-change-references">已审定变化（{reference_count}）</a>
    <a href="#v4-review-list">自动变化、人物活动与动态事件</a>
  </nav>
  <h3 id="v4-change-references" class="v4-review-section-title">已审定变化对照</h3>
  <div id="v4-changes-box" class="v4-changes"></div>
  <section id="v4-review-list" aria-label="变化、人物活动与动态事件复核"></section>
  <h3 id="v4-track-title" class="v4-review-section-title">物体轨迹</h3>
  <div class="v4-toolbar">
    <label>复核范围
      <select id="v4-filter-quality">
        <option value="all">全部合并轨迹</option>
        <option value="selected">优先复核（{selected}）</option>
        <option value="deferred">保留待查（{deferred}）</option>
      </select>
    </label>
    <label>人工标注
      <select id="v4-filter-review">
        <option value="all">全部标注状态</option>
        <option value="unreviewed">未标注</option>
        <option value="error">有误</option>
        <option value="correct">正确</option>
        <option value="uncertain">待核</option>
      </select>
    </label>
    <label>匹配状态
      <select id="v4-filter-match">
        <option value="all">所有匹配状态</option>
        <option value="hit">仅命中 08-27 真值</option>
        <option value="miss">仅未匹配真值</option>
      </select>
    </label>
    <label>合并状态
      <select id="v4-filter-merge">
        <option value="all">所有轨迹</option>
        <option value="multi">仅已合并</option>
        <option value="single">仅未合并</option>
      </select>
    </label>
    <label>属性标签：
      <select id="v4-filter-mobility">
        <option value="all">全部属性</option>
        <option value="immovable">🔒 不可移动</option>
        <option value="movable">🚚 可移动</option>
      </select>
    </label>
    <label>类别：
      <select id="v4-filter-cls"><option value="all">全部类别</option></select>
    </label>
    <label>排序：
      <select id="v4-sort">
        <option value="seq">按轨迹序号升序 (1 → {total})</option>
        <option value="match_obs">命中真值优先 + 观测帧数</option>
        <option value="obs_desc">按观测帧数降序</option>
        <option value="frame_asc">按首帧时间升序</option>
      </select>
    </label>
    <input id="v4-search" type="search" placeholder="搜索类别 / 轨迹ID / GT ID…">
    <span id="v4-count-label" style="font-size:12.5px;color:#0f5e6e;font-weight:700"></span>
  </div>
  {pager}
  <div id="v4-grid" class="v4-grid"></div>
  {pager}
</section>
<dialog id="v4-track-image-viewer" class="v4-track-image-viewer" aria-labelledby="v4-track-image-title">
  <form method="dialog" class="v4-track-image-heading">
    <strong id="v4-track-image-title"></strong>
    <a id="v4-track-image-original" class="v4r-link" target="_blank" rel="noopener">同帧原图</a>
    <button id="v4-track-image-close" class="v4r-button" autofocus>关闭</button>
  </form>
  <img id="v4-track-image-full" alt="">
</dialog>
<dialog id="v4-frame-viewer" aria-labelledby="v4-frame-title"><strong id="v4-frame-title"></strong></dialog>
"""

V4_SCRIPT = r"""
<script id="v4-showcase-script">
(function(){
  const V4 = window.__V4_DATA__;
  if (!V4) return;
  const tracksById = new Map(V4.tracks.map(t => [t.track_id, t]));
  const occlusions = V4.review.changes.filter(row =>
    row.stage === 'replay' && row.change_type === 'occluded' && row.comparison);
  function openOcclusion(row) {
    openSingleModal('左列为历史，中、右为本期。下排绿区为实测近处前景', row.comparison);
  }
  const groupMarkers = new Map((V4.groups || []).map(g => [g.group_entity_id, {
    track_id: g.group_entity_id, position_m: g.position_m, group: g,
  }]));
  const mapMarker = t => t?.is_group_overview ? groupMarkers.get(t.group_entity_id) || t : t;
  /* INSTANCE_LAYER */
  const review = window.V4Review;
  const trackReviewId = t => `${V4.review.track_scope}:${t.track_id}`;
  const trackImageViewer = document.getElementById('v4-track-image-viewer');
  const trackImageTitle = document.getElementById('v4-track-image-title');
  const trackImage = document.getElementById('v4-track-image-full');
  const trackImageOriginal = document.getElementById('v4-track-image-original');
  window.selectedV4Track = null;
  window.hoveredV4Track = null;

  function openTrackImage(track, label, original) {
    trackImageTitle.textContent = label;
    trackImage.alt = label;
    trackImage.src = track.crop;
    trackImageOriginal.href = original.url;
    trackImageViewer.showModal();
  }

  const trackFrameUrl = frame => `/frame?session=${encodeURIComponent(V4.review.track_session)}&index=${frame}`;
  /* FRAME_CONTEXT */

  let cancelV4Evidence;
  function showV4Evidence(crop, original, caption, title, isHover = false) {
    cancelV4Evidence?.();
    const generation = ++photoRevision;
    clearPhoto();
    const previous = $('source-image');
    previous.onclick = null;
    const status = $('source-caption');
    $('source-evidence-fig').classList.toggle('hidden', !original);
    if (!original) return;

    if (!crop) {
      status.textContent = `${caption} · 暂无缩略图`;
      return;
    }
    status.textContent = `${caption} · 图片加载中…`;
    // The context panel owns original-frame traffic. Hover can only request a crop.
    function load() {
      if (generation !== photoRevision) return;
      const image = previous.cloneNode(false);
      image.loading = 'eager';
      image.fetchPriority = 'high';
      image.alt = title;
      cancelV4Evidence = requestV4Image(image, crop, 4000, ok => {
        cancelV4Evidence = null;
        if (generation !== photoRevision) return;
        if (ok) {
          image.onclick = () => openSingleModal(title, crop);
          previous.replaceWith(image);
          status.textContent = caption;
        } else {
          status.textContent = `${caption} · 缩略图读取失败 `;
          status.append(v4DetailButton('重试缩略图', () => {
            status.textContent = `${caption} · 图片加载中…`;
            load();
          }));
        }
      });
    }
    if (isHover) {
      const delay = setTimeout(load, 90);
      cancelV4Evidence = () => clearTimeout(delay);
    } else load();
  }

  function showV4Sidebar(t, isHover) {
    if (!t) return;
    if (!isHover) window.showMapDetail?.();
    if (t.group) return showV4Group(t, isHover);
    showV4TrackDetails(t, isHover);
    const caption = (t.furniture_auto ? '自动前景掩码 · f' : t.furniture_reviewed ? '复核前景掩码 · f' : '最佳观测帧 ') + t.best_frame;
    showV4Evidence(t.crop, trackFrameUrl(t.best_frame), caption, `#${t.track_id} ${t.class_name}（最佳帧 #${t.best_frame}）`, isHover);
    if (!isHover) attachFrame(t);
  }

  function showV4TrackDetails(t, isHover) {
    const g = id => document.getElementById(id);
    if (g('event-compare-photos')) g('event-compare-photos').classList.add('hidden');
    if (g('merge-history-box')) g('merge-history-box').classList.add('hidden');
    if (g('intro')) g('intro').classList.add('hidden');
    if (g('region-detail')) g('region-detail').classList.add('hidden');
    if (g('selection')) g('selection').classList.remove('hidden');
    if (g('detail-title')) {
      g('detail-title').textContent = isHover
        ? `👁️ 悬停预览 · v4 实时识别 #${t.track_id}`
        : `🎯 已选中 · v4 实时识别 #${t.track_id}`;
    }
    if (g('object-name')) g('object-name').textContent = `#${t.track_id} ${t.class_zh || t.class_name} / ${t.class_name}`;
    if (g('object-category')) {
      g('object-category').textContent = t.furniture_auto ? '自动多视角重建 · 前景掩码与深度' : t.furniture_reviewed ? '逐帧实例复核 · 独立前景和深度证据'
        : t.is_group_overview ? '覆盖多块组员的原图证据' : t.matched_gt
        ? `命中 08-27 真值 · ${t.gt_match.gt_class_zh || t.gt_match.gt_class}（距离 ${t.gt_match.dist_m} m）`
        : '未匹配 08-27 人工审定真值';
    }
    const sb = g('source-badges');
    if (sb) {
      sb.replaceChildren();
      const b1 = document.createElement('span');
      b1.className = 'badge ' + (t.furniture_reviewed || t.is_group_overview || t.matched_gt ? 'badge-fg' : 'badge-warn');
      b1.textContent = t.furniture_reviewed ? '已复核实例' : t.is_group_overview ? '组全景证据' : t.matched_gt ? '🟢 命中真值' : '🟠 未匹配真值';
      const b2 = document.createElement('span');
      b2.className = 'badge';
      b2.textContent = t.mobility === 'immovable' ? '🔒 不可移动' : '🚚 可移动';
      sb.append(b1, b2);
      const alert = occlusions.find(row => row.track_id === t.track_id);
      if (alert) {
        const state = {confirmed: '模型确认遮挡', pending: '遮挡待核', unconfirmed: '遮挡未确认'}[alert.machine_status];
        const compare = v4DetailButton(state + ' · 查看对比图', () => openOcclusion(alert));
        compare.className = 'v4-occlusion';
        sb.append(compare);
      }
    }
    if (g('description-zh-label')) {
      g('description-zh-label').classList.remove('hidden');
      g('description-zh-label').textContent = t.appearance?.description ? '本期外观与观测依据' : t.furniture_auto ? '家具与部件归属' : t.furniture_reviewed ? '家具复核与归属' : t.gt_match?.gt_desc_zh ? '关联真值中文描述（审定库）' : 'v4 实时闭环轨迹详情';
    }
    if (g('description-en-label')) g('description-en-label').classList.add('hidden');
    if (g('description-zh')) {
      const pos = t.position_m.map(v => v.toFixed(2)).join(', ');
      const dim = (t.dimensions_m || []).map(v => v.toFixed(2)).join(' × ');
      const size = t.asset_evidence?.projected ? '历史投影估算尺寸' : '尺寸';
      const info = `3D 坐标: (${pos}) m · ${size}: ${dim} m · 来源: ${(t.sources || []).join('+')}`;
      g('description-zh').textContent = t.furniture_reviewed || t.furniture_auto ? `${info}\n${t.independent_views} 帧实例掩码 · ${t.part_count} 条部件证据`
        : t.appearance?.description ? `${t.appearance.description} · ${info}`
        : t.gt_match?.gt_desc_zh ? `${t.gt_match.gt_desc_zh}\n${info}` : `${info}（实时闭集检测仅输出类别与 3D 位置，未跑 DAM 离线描述）`;
    }
    if (g('description-zh') && t.asset_evidence) {
      const a = t.asset_evidence;
      g('description-zh').append(' · ' + a.frames.length + ' 帧门贴与历史箱体投影吻合' +
        (a.projected ? '，黄框为箱体估计范围' : '') +
        (a.occlusion_candidate ? ' · 发现多视角遮挡，请查看变化复核' : ''));
    }
    if (g('description')) g('description').textContent = '';
    if (g('review-note')) {
      if (t.matched_gt) {
        g('review-note').classList.remove('hidden');
        const original = t.gt_match.gt_entity_id;
        const canonical = MAP.entity_aliases?.[original];
        g('review-note').textContent = `原审定编号 ${original}（XY 误差 ${t.gt_match.dist_m} m）` +
          (canonical ? ' · 现归入 ' + canonical : '');
      } else {
        g('review-note').classList.add('hidden');
      }
    }
    if (g('observation')) {
      g('observation').textContent = `观测 ${t.num_obs} 帧 · 帧段 f${t.first_frame} ~ f${t.last_frame}（最佳帧 f${t.best_frame}）`;
    }
    if (g('entity-history')) {
      const history = g('entity-history');
      history.textContent = '来源轨迹 #'+t.parts.join('、#')+' · 自动对账 '+(t.association||'无')+' · 关联 ID '+(t.autolink||'未绑定');
      if (t.part_track_ids.length) history.append(' · 归属部件 #'+t.part_track_ids.join('、#'));
      const marker = groupMarkers.get(t.group_entity_id);
      if (marker) history.append(v4DetailButton('查看组详情', () => selectV4Marker(marker)));
    }
    if (g('native-details')) g('native-details').classList.add('hidden');
  }

  function v4DetailButton(label, action) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.onclick = action;
    return button;
  }

  function showV4Group(marker, isHover) {
    const group = marker.group;
    const representative = [group.overview_track_id, ...group.member_track_ids, ...group.overview_track_ids]
      .map(id => tracksById.get(id)).find(Boolean);
    if (!representative) return;
    showV4TrackDetails(representative, isHover);
    $('detail-title').textContent = isHover ? '悬停预览 · 识别组' : '已选中 · 识别组';
    $('object-name').textContent = group.name;
    $('object-category').textContent = `本期观测 ${group.observed_member_ids.length} ${unit(group)} · 组内 ${group.member_entity_ids.length} ${unit(group)}`;
    $('source-badges').replaceChildren();
    $('review-note').classList.add('hidden');
    $('observation').textContent = '';
    $('description-zh-label').textContent = '组级观测';
    $('description-zh').textContent = `组 ID ${group.group_entity_id}`;
    const members=groupMembers(group);
    const rows=members.map((t,i)=> (i+1)+' · #'+t.track_id+'  ('+t.position_m.slice(0,2).map(v=>v.toFixed(2)).join(', ')+') m · f'+t.best_frame);
    if(group.gaps_m?.length) rows.push('相邻间距 '+group.gaps_m.map(d=>d.toFixed(2)).join(' / ')+' m');
    if(group.measured_line_rms_m!=null) {
      rows.push('实测横向均方根偏差 '+(100*group.measured_line_rms_m).toFixed(1)+' cm');
      rows.push('沿线方向保留实测间距，横向最大校正 '+(100*group.max_adjustment_m).toFixed(1)+' cm');
    }
    $('description-zh').textContent=rows.join('\n');
    const hasOverview = group.overview_frame != null;
    const fullFrame = hasOverview ? trackFrameUrl(group.overview_frame) : '';
    showV4Evidence(group.crop, fullFrame, `组的同框证据 f${group.overview_frame}`, group.name, isHover);
    const details = document.createElement('div');
    details.className = 'v4-group-detail';
    if (hasOverview) {
      const original = document.createElement('a');
      original.href = fullFrame;
      original.target = '_blank';
      original.rel = 'noopener';
      original.textContent = '同框原图 ↗';
      details.append(original);
      for (const ref of (group.references||[]).slice(1)) {
        const button=v4DetailButton('补充同框 f'+ref.frame,()=>openSingleModal(group.name+' · f'+ref.frame,ref.crop));
        const im=document.createElement('img');
        im.src=ref.crop;
        im.alt=group.name+' · '+ref.boxes.length+' 个独立框';
        im.style.cssText='display:block;width:100%;height:auto;margin-top:6px';
        button.style.maxWidth='100%';
        button.append(im);
        details.append(button);
      }
    }
    if (group.member_reference_frame != null && group.member_reference_frame !== group.overview_frame) {
      const independent = document.createElement('a');
      independent.href = `/frame?session=${encodeURIComponent(V4.review.track_session)}&index=${group.member_reference_frame}`;
      independent.target = '_blank';
      independent.rel = 'noopener';
      independent.textContent = '分开可见的组员原图 ↗';
      details.append(independent);
    }
    for (const [caption, ids] of [['成员', group.member_track_ids], ['组框证据', group.overview_track_ids]]) {
      for (const id of ids) {
        const track = tracksById.get(id);
        if (track) details.append(v4DetailButton(`${caption} #${id}`, () => selectV4Marker(track)));
      }
    }
    $('entity-history').replaceChildren(details);
  }

  // Populate class dropdown
  const clsSel = document.getElementById('v4-filter-cls');
  const clsCounts = {};
  const clsZhMap = {};
  for (const t of V4.tracks) {
    clsCounts[t.class_name] = (clsCounts[t.class_name] || 0) + 1;
    clsZhMap[t.class_name] = ({furniture:'家具',traffic_cone:'路锥',temporary_sign:'临时标牌及立柱',drain_grate:'排水格栅/井盖'})[t.class_name] || t.class_zh || t.class_name;
  }
  Object.entries(clsCounts).sort((a,b) => b[1]-a[1]).forEach(([c, n]) => {
    const o = document.createElement('option');
    o.value = c;
    o.textContent = `${clsZhMap[c]} (${c}) (${n})`;
    clsSel.appendChild(o);
  });

  // Render 4 audited changes status
  const chgTypeZh = {appeared: '新增出现', replaced: '位置更换', departed: '移除离开', occluded: '固定设施被遮挡'};
  const chgBox = document.getElementById('v4-changes-box');
  for (const c of (V4.changes.gt_change_details || [])) {
    const el = document.createElement('div');
    el.className = 'v4-chg';
    const hitBadge = c.candidate_detected ? '<span class="v4-badge hit">候选命中</span>' : '<span class="v4-badge miss">候选漏检</span>';
    const vlmBadge = c.vlm_confirmed ? '<span class="v4-badge hit">VLM 确认</span>' : '<span class="v4-badge miss">VLM 未确认</span>';
    const tLbl = chgTypeZh[c.gt_change_type] || c.gt_change_type;
    const metric = c.candidate_detected ? ` · 距离 ${c.candidate_dist_m} m · 估算延迟 ${c.alert_latency_s} s` : ' · 未找到符合条件的重放候选';
    el.innerHTML = `<div style="margin-bottom:4px">${hitBadge} ${vlmBadge} <b>${tLbl}</b>${metric}</div><div style="color:#334e58">${c.gt_summary_zh || ''}</div>`;
    const msg=document.createElement('div');
    msg.className='muted';
    msg.textContent=c.reason||'';
    el.append(msg);
    const stream=document.createElement('div');
    stream.textContent='流式 · '+(c.live.vlm_confirmed?'模型确认':c.live.candidate_detected?'候选命中，模型未确认':'候选漏检');
    el.append(stream);
    if (c.live.comparison) {
      const b=document.createElement('button');
      b.textContent='流式对比图';
      b.onclick=()=>openSingleModal('流式候选 · '+tLbl,c.live.comparison);
      el.append(b);
    }
    if (c.comparison) {
      const preview = document.createElement('button');
      preview.textContent = '重放对比图';
      preview.onclick = () => openSingleModal('自动候选 · ' + tLbl, c.comparison);
      el.append(preview);
    }
    const gt=document.createElement('button');
    gt.textContent='审定证据';
    gt.onclick=()=>openEventZoom(eventsById.get(c.gt_event_id));
    el.append(gt);
    review.attach(el, {
      kind: 'change',
      id: V4.runtime.semantic_gate ? `audit:${V4.review.track_scope}:${c.gt_event_id}` : `audit:${c.gt_event_id}`,
      label: c.gt_summary_zh || tLbl,
      evidence: [
        {url: c.live.comparison, label: '流式对比图'},
        {url: c.comparison, label: '期末重放对比图'},
      ].filter(item => item.url),
    });
    chgBox.appendChild(el);
  }
  review.mount(document.getElementById('v4-review-list'), V4.review);

  const grid = document.getElementById('v4-grid');
  const trackTitle = document.getElementById('v4-track-title');
  const search = document.getElementById('v4-search');
  const pagers = document.querySelectorAll('.v4-track-pagination');
  const tracksPerPage = 48;
  let visibleTracks = V4.tracks;
  let visibleMarkers = visibleTracks.filter(t=>!t.is_group_overview);
  let trackPage = 0;
  let searchTimer;

  function filterV4Tracks(resetPage = true) {
    clearTimeout(searchTimer);
    const scope=document.getElementById('v4-filter-quality').value;
    for(const t of V4.tracks){
      t.gt_match = scope==='selected' ? t.selected_match : t.full_match;
      t.matched_gt=!!t.gt_match;
    }
    const matchF = document.getElementById('v4-filter-match').value;
    const partsF = document.getElementById('v4-filter-merge').value;
    const mobF = document.getElementById('v4-filter-mobility').value;
    const clsF = document.getElementById('v4-filter-cls').value;
    const sortF = document.getElementById('v4-sort').value;
    const reviewF = document.getElementById('v4-filter-review').value;
    const q = search.value.trim().toLowerCase();
    const filtered = V4.tracks.filter(t => {
      if (scope!=='all' && scope!==t.quality) return false;
      if (partsF==='multi' && t.parts.length < 2 || partsF==='single' && t.parts.length > 1) return;
      if (matchF === 'hit' && !t.matched_gt) return false;
      if (matchF === 'miss' && t.matched_gt) return false;
      if (mobF !== 'all' && t.mobility !== mobF) return false;
      if (clsF !== 'all' && t.class_name !== clsF) return false;
      if (reviewF !== 'all' && review.status('track', trackReviewId(t)) !== reviewF) return false;
      if (q) {
        const hay = `${t.parts.join(" ")} ${t.part_track_ids.join(" ")} ${t.appearance?.description||""} ${t.autolink||""} ${t.track_id} ${t.class_name} ${t.class_zh || ''} ${t.gt_match?.gt_entity_id || ''} ${t.gt_match?.gt_desc_zh || ''}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    if (sortF === 'seq') {
      filtered.sort((a, b) => a.track_id - b.track_id);
    } else if (sortF === 'match_obs') {
      filtered.sort((a, b) => (a.matched_gt === b.matched_gt ? b.num_obs - a.num_obs : (a.matched_gt ? -1 : 1)));
    } else if (sortF === 'obs_desc') {
      filtered.sort((a, b) => b.num_obs - a.num_obs || a.track_id - b.track_id);
    } else if (sortF === 'frame_asc') {
      filtered.sort((a, b) => a.first_frame - b.first_frame || a.track_id - b.track_id);
    }
    visibleTracks = filtered;
    visibleMarkers = visibleTracks.filter(t=>!t.is_group_overview);
    window.__V4_VISIBLE_COUNT__ = visibleMarkers.length;
    if (!filtered.includes(window.selectedV4Track) && !visibleMarkers.includes(window.selectedV4Track) && !window.selectedV4Track?.group?.member_track_ids.every(id=>visibleMarkers.includes(tracksById.get(id)))) window.selectedV4Track = null;
    window.hoveredV4Track = null;
    if (!window.selectedV4Track) discardFrame();
    if (resetPage) trackPage = 0;
    if (typeof describePeriod === 'function') describePeriod();
    scheduleFlat();
    document.getElementById('v4-count-label').textContent = `符合筛选 ${filtered.length} / ${V4.tracks.length} 条轨迹`;
    renderV4Page();
  }

  function renderV4Page() {
    const pages = Math.max(1, Math.ceil(visibleTracks.length / tracksPerPage));
    trackPage = Math.min(trackPage, pages - 1);
    for (const pager of pagers) {
      pager.hidden = pages === 1;
      pager.querySelector('[data-track-page=prev]').disabled = trackPage === 0;
      pager.querySelector('[data-track-page=next]').disabled = trackPage === pages - 1;
      const label = `第 ${trackPage + 1} / ${pages} 页`;
      const pageCurrent = pager.querySelector('[data-track-page-current]');
      if (pageCurrent.textContent !== label) pageCurrent.textContent = label;
    }
    if (!visibleTracks.length) {
      const empty = document.createElement('p');
      empty.className = 'muted';
      empty.textContent = '当前筛选下没有轨迹。';
      grid.replaceChildren(empty);
      return;
    }
    const frag = document.createDocumentFragment();
    const start = trackPage * tracksPerPage;
    visibleTracks.slice(start, start + tracksPerPage).forEach((t, idx) => {
      const seqNo = start + idx + 1;
      const card = document.createElement('div');
      card.className = 'v4-card' + (window.selectedV4Track?.track_id === t.track_id ? ' active' : '');
      card.dataset.trackId = t.track_id;
      const badge = t.furniture_reviewed ? '<span class="v4-badge hit">已复核实例</span>'
        : t.is_group_overview ? '<span class="v4-badge hit">组全景证据</span>' : t.matched_gt
        ? `<span class="v4-badge hit">命中真值 (${t.gt_match.dist_m}m)</span>`
        : `<span class="v4-badge miss">未匹配真值</span>`;
      const mobBadge = `<span style="display:inline-block;padding:1px 6px;border-radius:4px;background:${t.mobility === 'immovable' ? '#f1f5f9' : '#fef3c7'};color:${t.mobility === 'immovable' ? '#475569' : '#92400e'};font-size:11px;font-weight:700">${t.mobility === 'immovable' ? '🔒 不可移动' : '🚚 可移动'}</span>`;
      const imgHtml = t.crop ? `<button type="button" class="v4-track-zoom" aria-haspopup="dialog">
        <img src="${t.crop}" loading="lazy" fetchpriority="low" alt="${t.class_zh || t.class_name}">
        <span class="v4-track-zoom-label">放大查看</span>
      </button>` : '';
      card.innerHTML = `${imgHtml}<div class="v4-card-body">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:3px;gap:4px;flex-wrap:wrap">
          <span><span style="display:inline-block;padding:1px 6px;border-radius:4px;background:#e6f0f3;color:#0f3b47;font-weight:700;font-size:11px;margin-right:4px">序号 ${seqNo}/${visibleTracks.length}</span><b>#${t.track_id} ${t.class_zh || t.class_name}</b> <span style="color:#64748b;font-size:11px">(${t.class_name})</span></span>
        </div>
        <div style="display:flex;gap:4px;flex-wrap:wrap;margin-bottom:4px">${badge}${mobBadge}</div>
        <div style="color:#135a58">${t.parts.length>1?'合并自 #'+t.parts.join('、#'):'单条轨迹'}${t.original_class&&t.original_class!==t.class_name?' · 由 '+t.original_class+' 复核改类':''}</div>
        <div style="font-size:12px">${t.quality==='selected'?'优先复核':'保留待查'} · ${t.why}</div>
        <div style="font-size:12px">${t.evidence_note||''}${t.part_count?' · '+t.part_count+' 次部件观测':''}</div>
        <div>观测 ${t.num_obs} 帧 (f${t.first_frame}~f${t.last_frame}) · ${(t.sources||[]).join('+')}</div>
        <div style="color:#5b737d;margin-bottom:8px">坐标: (${t.position_m[0].toFixed(2)}, ${t.position_m[1].toFixed(2)}, ${t.position_m[2].toFixed(2)})</div>
      </div>`;
      const originalFrame = {
        url: trackFrameUrl(t.best_frame),
        label: '同帧原图',
      };
      const trackLabel = `#${t.track_id} ${t.class_zh || t.class_name} · 最佳帧 f${t.best_frame}`;
      const zoom = card.querySelector('.v4-track-zoom');
      if (zoom) {
        zoom.setAttribute('aria-label', '放大查看 ' + trackLabel);
        zoom.onclick = event => {
          event.stopPropagation();
          openTrackImage(t, trackLabel, originalFrame);
        };
      }
      review.attachTrack(card.querySelector('.v4-card-body'), {
        kind: 'track',
        id: trackReviewId(t),
        label: trackLabel,
        original: [originalFrame],
        evidence: t.crop ? [{url: t.crop, label: '带框截图'}, originalFrame] : [originalFrame],
      });
      card.onclick = () => {
        const objToggle = document.getElementById('layer-objects');
        if (objToggle) objToggle.checked = true;
        window.ensureV4SourceOn?.();
        selectV4Marker(t);
        show2D();
        const [x,y]=rotateWorld(mapMarker(t).position_m);
        flatView=fitView([x-18,x+18,y-18,y+18]);
        scheduleFlat();
      };
      frag.appendChild(card);
    });
    grid.replaceChildren(frag);
  }

  for (const pager of pagers) {
    for (const control of pager.querySelectorAll('[data-track-page]')) {
      control.onclick = () => {
        trackPage += control.dataset.trackPage === 'next' ? 1 : -1;
        renderV4Page();
        trackTitle.scrollIntoView({block: 'start'});
      };
    }
  }
  for (const control of document.querySelectorAll('#v4-panel .v4-toolbar select')) {
    control.onchange = () => filterV4Tracks();
  }
  search.oninput = () => {
    clearTimeout(searchTimer);
    searchTimer = setTimeout(filterV4Tracks, 120);
  };
  // Convert v4.1 realtime activity events into map-compatible event records
  const v4MapEvents = (V4.review?.events || [])
    .filter(e => e.source === 'v4' && Array.isArray(e.position_m) && e.position_m.length >= 2)
    .map((e, idx) => {
      const evList = Array.isArray(e.evidence) ? e.evidence : [];
      const overlay = evList.find(x => x.url && String(x.label || '').includes('掩码叠图'))?.url || evList[0]?.url || '';
      const fullImg = evList.find(x => x.url && x.frame)?.url || overlay;
      const fStart = e.frame_start ?? 0;
      const fEnd = e.frame_end ?? fStart;
      const tStart = e.event_time_s || 0;
      const dur = Math.max(0.1, Math.round((fEnd - fStart) * 0.1 * 10) / 10);
      const tEnd = tStart + dur;
      const ev = {
        id: e.id,
        index: `v4-${idx + 1}`,
        event_type: e.event_type || 'human_activity',
        label: `[v4.1 实时] ${e.summary || e.event_type}`,
        description: e.summary || '',
        summary_zh: e.summary || '',
        position: e.position_m.length === 3 ? e.position_m : [e.position_m[0], e.position_m[1], 0],
        session_id: e.session_id || V4.review.track_session,
        frame: fStart,
        frame_start: fStart,
        frame_end: fEnd,
        frame_count: Math.max(1, fEnd - fStart + 1),
        duration_s: dur,
        timestamp: tStart,
        timestamp_end: tEnd,
        timestamp_s: tStart,
        start_s: tStart,
        end_s: tEnd,
        displacement_m: 0,
        crop: overlay,
        full_thumb: fullImg,
        nearby_summary: e.interaction_basis ? `实时提取 (${e.interaction_basis})` : 'v4.1 实时提取',
        status: e.status || 'accepted',
        source: 'v4',
        is_v4_event: true,
      };
      if (typeof eventsById !== 'undefined') eventsById.set(String(ev.id), ev);
      return ev;
    });
  // Register far-field construction zone polygon events (both 08-13 and realtime)
  const zoneEvents = (V4.zone_events || []).map((z, idx) => {
    const isRt = z.source === 'v4_realtime';
    const fStart = z.frame_start ?? z.frame ?? 0;
    const fEnd = z.frame_end ?? fStart;
    const tStart = z.timestamp || 0;
    const tEnd = z.timestamp_end || tStart;
    const ev = {
      id: z.id,
      index: `Z${idx + 1}`,
      event_type: 'construction_zone',
      label: `[${isRt ? '实时施工区' : '08-13 施工区'} · 约${Math.round(z.area_m2 || 0)}m²] ${z.summary_zh || '施工场景'}`,
      description: z.summary_zh || '',
      summary_zh: z.summary_zh || '',
      position: z.position || [0, 0, 0],
      footprint_xy: z.footprint_xy || [],
      area_m2: z.area_m2 || 0,
      session_id: z.session_id || '20260813_152548',
      frame: z.frame ?? fStart,
      frame_start: fStart,
      frame_end: fEnd,
      frame_count: Math.max(1, fEnd - fStart + 1),
      duration_s: Math.max(0.1, Math.round((tEnd - tStart) * 10) / 10),
      timestamp: tStart,
      timestamp_end: tEnd,
      timestamp_s: tStart,
      start_s: tStart,
      end_s: tEnd,
      displacement_m: 0,
      crop: z.evidence_url || '',
      full_thumb: z.evidence_url || '',
      nearby_summary: `大面积施工区（约 ${Math.round(z.area_m2 || 0)} m² · ${z.sightings || 1} 次观测）`,
      status: 'observed',
      source: isRt ? 'v4' : 'history',
      is_v4_event: isRt,
      is_zone_event: true,
    };
    if (typeof eventsById !== 'undefined') eventsById.set(String(ev.id), ev);
    return ev;
  });
  window.__ZONE_EVENTS__ = zoneEvents;
  window.__CART_TRAJECTORIES__ = V4.cart_trajectories || [];
  // Absorb realtime human_activity events that overlap in time & space (<=8m) with a realtime construction_zone
  const rtZones = zoneEvents.filter(z => z.is_v4_event);
  const filteredV4Events = v4MapEvents.filter(ev => {
    if (ev.event_type !== 'human_activity') return true;
    for (const z of rtZones) {
      const dist = Math.hypot((ev.position[0] || 0) - (z.position[0] || 0), (ev.position[1] || 0) - (z.position[1] || 0));
      const frameOverlap = ev.frame_start <= z.frame_end + 50 && z.frame_start <= ev.frame_end + 50;
      if (dist <= 8.0 && frameOverlap) {
        z.frame_start = Math.min(z.frame_start, ev.frame_start);
        z.frame_end = Math.max(z.frame_end, ev.frame_end);
        z.frame_count = Math.max(1, z.frame_end - z.frame_start + 1);
        z.duration_s = Math.max(0.1, Math.round((z.frame_end - z.frame_start) * 0.1 * 10) / 10);
        z.nearby_summary += ' · 含施工人员活动';
        return false;
      }
    }
    return true;
  });
  window.__V4_MAP_EVENTS__ = filteredV4Events.concat(rtZones);
  window.__V4_VISIBLE_COUNT__ = V4.tracks.filter(t => !t.is_group_overview).length;

  const mapSources = window.__MAP_SOURCES__ || (window.__MAP_SOURCES__ = { p1: true, p2: true, v4: false });
  const tracksOnMap = () => Boolean(document.getElementById('layer-objects')?.checked && mapSources.v4);
  const v4Panel = document.getElementById('v4-panel');

  function syncSourceUI() {
    const map = { p1: 'src-p1', p2: 'src-p2', v4: 'src-v4' };
    for (const [k, id] of Object.entries(map)) {
      const cb = document.getElementById(id);
      if (!cb) continue;
      cb.checked = Boolean(mapSources[k]);
      cb.closest('.source-chip')?.classList.toggle('active', Boolean(mapSources[k]));
    }
    const groupWrap = document.getElementById('v4-array-controls');
    if (groupWrap) groupWrap.classList.toggle('hidden', !mapSources.v4 && !mapSources.p1 && !mapSources.p2);
    const groupMenuEl = document.getElementById('v4-group-menu');
    if (groupMenuEl) groupMenuEl.style.display = mapSources.v4 ? '' : 'none';
    if (v4Panel) v4Panel.classList.toggle('hidden', !mapSources.v4);
    const alertBtn = document.getElementById('v4-occlusion');
    if (alertBtn) alertBtn.classList.toggle('hidden', !mapSources.v4 || !confirmed.length);
  }

  function applyMapSources(updateURL = true) {
    syncSourceUI();
    const targetPeriod = (mapSources.p1 && mapSources.p2)
      ? 'all'
      : (mapSources.p1 ? '20260813_152548' : '20260827_151638');
    if (typeof showPeriod === 'function') {
      showPeriod(targetPeriod, updateURL && (mapSources.p1 || mapSources.p2));
    }
    if (!mapSources.v4) {
      window.selectedV4Track = null;
      window.hoveredV4Track = null;
      discardFrame();
    } else {
      filterV4Tracks(false);
    }
    if (typeof setEventSource === 'function') setEventSource();
    if (typeof describePeriod === 'function') describePeriod();
    if (typeof refreshHistoryPanels === 'function') refreshHistoryPanels();
    if (typeof sync3DObjects === 'function') sync3DObjects();
    if (typeof sync3DPeriod === 'function') sync3DPeriod();
    if (typeof layers === 'function') layers();
    if (typeof scheduleFlat === 'function') scheduleFlat();
    if (updateURL) {
      const url = new URL(location.href);
      if (mapSources.v4 && !mapSources.p1 && !mapSources.p2) {
        if (url.hash !== '#regression') url.hash = 'v4';
      } else if (url.hash === '#v4') {
        url.hash = document.getElementById('layer-districts')?.checked ? 'areas' : '';
      }
      history.replaceState(null, '', url);
    }
  }
  window.applyMapSources = applyMapSources;
  window.setMapSources = (next, updateURL = true) => {
    mapSources.p1 = Boolean(next.p1);
    mapSources.p2 = Boolean(next.p2);
    mapSources.v4 = Boolean(next.v4);
    applyMapSources(updateURL);
  };
  window.ensureV4SourceOn = () => {
    if (!mapSources.v4) {
      mapSources.v4 = true;
      applyMapSources(true);
    }
  };

  for (const [k, id] of [['p1', 'src-p1'], ['p2', 'src-p2'], ['v4', 'src-v4']]) {
    const cb = document.getElementById(id);
    if (cb) {
      cb.addEventListener('change', () => {
        mapSources[k] = cb.checked;
        applyMapSources(true);
      });
    }
  }
  document.getElementById('preset-slow')?.addEventListener('click', () => window.setMapSources({ p1: true, p2: true, v4: false }));
  document.getElementById('preset-v4')?.addEventListener('click', () => window.setMapSources({ p1: false, p2: false, v4: true }));
  document.getElementById('preset-all')?.addEventListener('click', () => window.setMapSources({ p1: true, p2: true, v4: true }));

  function refreshTrackFilter() {
    if (v4Panel && !v4Panel.classList.contains('hidden') && document.getElementById('v4-filter-review').value !== 'all') {
      filterV4Tracks(false);
    }
  }
  window.addEventListener('v4-reviews-loaded', refreshTrackFilter);
  window.addEventListener('v4-review-updated', event => {
    if (event.detail?.kind === 'track' && event.detail.statusChanged) refreshTrackFilter();
  });
  v4Panel.querySelectorAll('.v4-review-nav a').forEach(link => {
    link.addEventListener('click', event => {
      event.preventDefault();
      document.querySelector(link.hash)?.scrollIntoView({block: 'start'});
    });
  });
  const confirmed = occlusions.filter(row => row.machine_status === 'confirmed');
  const alertButton = document.getElementById('v4-occlusion');
  if (confirmed.length && alertButton) {
    const day = V4.review.track_session.slice(4,8).replace(/^(..)(..)$/, '$1-$2');
    let cursor = 0;
    const label = () => {
      const index = confirmed.length > 1 ? ' · ' + (cursor + 1) + '/' + confirmed.length : '';
      alertButton.textContent = day + ' 消防柜遮挡 · 模型确认' + index;
    };
    label();
    alertButton.onclick = () => {
      const row = confirmed[cursor];
      const track = tracksById.get(row.track_id);
      if (track && tracksOnMap()) {
        selectV4Marker(track, false);
        focusMarker(track);
      }
      openOcclusion(row);
      cursor = (cursor + 1) % confirmed.length;
      label();
    };
  }
  // Initialize source selection based on URL hash / query
  if (location.hash === '#v4' || location.hash === '#regression') {
    window.setMapSources({ p1: false, p2: false, v4: true }, false);
  } else if (params.get('session_id') === '20260813_152548') {
    window.setMapSources({ p1: true, p2: false, v4: false }, false);
  } else if (params.get('session_id') === '20260827_151638') {
    window.setMapSources({ p1: false, p2: true, v4: false }, false);
  } else {
    window.setMapSources({ p1: true, p2: true, v4: false }, false);
  }

  function selectV4Marker(hit, expandFrame = true) {
    currentObject = currentEvent = hoveredObject = hoveredEvent = null;
    window.selectedV4Track = hit;
    window.hoveredV4Track = null;
    if (hit.group) discardFrame();
    showV4Sidebar(hit, false);
    if (expandFrame && !hit.group) {
      framePanel.open = true;
      const pane = framePanel.closest('.detail');
      if (pane) pane.scrollTop = 0;
    }
    grid.querySelector('.v4-card.active')?.classList.remove('active');
    const index = visibleTracks.indexOf(hit);
    if (index >= 0) {
      const hitPage = Math.floor(index / tracksPerPage);
      if (hitPage === trackPage) grid.querySelector(`[data-track-id="${hit.track_id}"]`)?.classList.add('active');
      else {
        trackPage = hitPage;
        renderV4Page();
      }
    }
    scheduleFlat();
  }

  function visibleTrackAt(point, radius) {
    const track = nearest(visibleMarkers, point, t => t.position_m, radius);
    if (frameToggle.checked) {
      const label=groupHits.find(h=>point[0]>=h.l && point[0]<=h.r && point[1]>=h.y && point[1]<=h.y+21);
      if (label) return label.marker;
    }
    if (!track) return null;
    const [x, y] = projection2D(track.position_m);
    const historyHit = historyMarkerAt(point, radius);
    return historyHit && historyHit.distance <= Math.hypot(x - point[0], y - point[1]) ? null : track;
  }

  // Draw construction zone polygons & v4 detections on 2D map canvas
  if (typeof drawFlat === 'function') {
    const origDrawFlat = drawFlat;
    window.drawFlat = function() {
      origDrawFlat();
      if (use3D) return;
      const c = canvas.getContext('2d');
      // Draw large-area construction zone footprints when event layer is enabled
      if (document.getElementById('layer-events')?.checked && typeof mapEvents !== 'undefined') {
        const zones = mapEvents.filter(e => e.is_zone_event && Array.isArray(e.footprint_xy) && e.footprint_xy.length >= 3);
        if (zones.length) {
          c.save();
          c.beginPath();
          c.rect(viewport.left, viewport.top, viewport.right - viewport.left, viewport.bottom - viewport.top);
          c.clip();
          for (const z of zones) {
            const pts = z.footprint_xy.map(p => projection2D([p[0], p[1], 0]));
            c.beginPath();
            pts.forEach(([px, py], i) => i ? c.lineTo(px, py) : c.moveTo(px, py));
            c.closePath();
            c.fillStyle = z.is_v4_event ? 'rgba(234, 88, 12, 0.24)' : 'rgba(245, 158, 11, 0.22)';
            c.fill();
            c.setLineDash([5, 3]);
            c.lineWidth = currentEvent?.id === z.id ? 3 : 1.8;
            c.strokeStyle = z.is_v4_event ? '#c2410c' : '#d97706';
            c.stroke();
            c.setLineDash([]);
            const [cx, cy] = projection2D(z.position);
            c.font = 'bold 11px system-ui,sans-serif';
            const tag = `施工区 ${Math.round(z.area_m2 || 0)}m²`;
            const tw = c.measureText(tag).width + 8;
            c.fillStyle = 'rgba(154, 52, 18, 0.88)';
            c.fillRect(cx - tw / 2, cy - 10, tw, 18);
            c.fillStyle = '#fff';
            c.fillText(tag, cx - tw / 2 + 4, cy + 3);
          }
          c.restore();
        }
      }
      // Draw tracked moving blue cart trajectories for 08-13 when objects or events layer is active
      if ((document.getElementById('layer-events')?.checked || document.getElementById('layer-objects')?.checked)
          && window.__MAP_SOURCES__?.p1 && Array.isArray(window.__CART_TRAJECTORIES__) && window.__CART_TRAJECTORIES__.length) {
        c.save();
        c.beginPath();
        c.rect(viewport.left, viewport.top, viewport.right - viewport.left, viewport.bottom - viewport.top);
        c.clip();
        const colors = ['#2563eb', '#0891b2', '#4f46e5'];
        const activeCart = window.hoveredCartTrack || window.selectedCartTrack;
        window.__CART_TRAJECTORIES__.forEach((tr, idx) => {
          const traj = tr.trajectory_xy || [];
          if (traj.length < 2) return;
          const pts = traj.map(p => projection2D([p[0], p[1], 0]));
          const col = colors[idx % colors.length];
          const isSel = window.selectedCartTrack === tr;
          const isHov = window.hoveredCartTrack === tr;
          const isFocus = isSel || isHov;
          c.save();
          c.globalAlpha = activeCart ? (isFocus ? 1.0 : 0.28) : 0.82;
          // Soft white halo for readability on textured RGB mesh
          c.beginPath();
          pts.forEach(([px, py], i) => i ? c.lineTo(px, py) : c.moveTo(px, py));
          c.strokeStyle = 'rgba(255,255,255,0.85)';
          c.lineWidth = isFocus ? 6.5 : 4.2;
          c.lineCap = 'round';
          c.lineJoin = 'round';
          c.stroke();
          // Main smooth trajectory stroke
          c.beginPath();
          pts.forEach(([px, py], i) => i ? c.lineTo(px, py) : c.moveTo(px, py));
          c.strokeStyle = isSel ? '#ff2d55' : col;
          c.lineWidth = isFocus ? 3.8 : 2.2;
          c.setLineDash(isFocus ? [] : [7, 4]);
          c.stroke();
          c.setLineDash([]);
          // Directional arrowhead near the end
          const [pPrevX, pPrevY] = pts[pts.length - 2];
          const [ex, ey] = pts[pts.length - 1];
          const ang = Math.atan2(ey - pPrevY, ex - pPrevX);
          const aLen = isFocus ? 10 : 7.5;
          c.beginPath();
          c.moveTo(ex, ey);
          c.lineTo(ex - aLen * Math.cos(ang - 0.45), ey - aLen * Math.sin(ang - 0.45));
          c.lineTo(ex - aLen * Math.cos(ang + 0.45), ey - aLen * Math.sin(ang + 0.45));
          c.closePath();
          c.fillStyle = isSel ? '#ff2d55' : col;
          c.fill();
          // Start circle & end dot
          const [sx, sy] = pts[0];
          c.beginPath(); c.arc(sx, sy, isFocus ? 5.5 : 4, 0, Math.PI * 2); c.fillStyle = '#fff'; c.fill(); c.strokeStyle = isSel ? '#ff2d55' : col; c.lineWidth = 2; c.stroke();
          c.beginPath(); c.arc(ex, ey, isFocus ? 6 : 4.5, 0, Math.PI * 2); c.fillStyle = isSel ? '#ff2d55' : col; c.fill(); c.strokeStyle = '#fff'; c.lineWidth = 1.5; c.stroke();
          // Staggered pill label to prevent overlap; show full label on focus
          const [mx, my] = pts[Math.floor(pts.length * (0.45 + idx * 0.16))];
          const tag = isFocus ? `移动蓝车 #${idx + 1} · ${Math.round(tr.displacement_m || 0)}m（点击看详情）` : `蓝车#${idx + 1} (${Math.round(tr.displacement_m || 0)}m)`;
          c.font = isFocus ? 'bold 12px system-ui,sans-serif' : '600 10.5px system-ui,sans-serif';
          const tw = c.measureText(tag).width + 10;
          const th = isFocus ? 20 : 16;
          const lx = (isFocus ? ex : mx) - tw / 2;
          const ly = (isFocus ? ey - 28 : my - 18 - idx * 17);
          tr._badgeRect = [lx, ly, tw, th];
          c.fillStyle = isSel ? 'rgba(190, 18, 60, 0.94)' : (isHov ? 'rgba(15, 59, 71, 0.94)' : 'rgba(29, 78, 216, 0.84)');
          c.fillRect(lx, ly, tw, th);
          c.fillStyle = '#fff';
          c.fillText(tag, lx + 5, ly + th - 5);
          c.restore();
        });
        c.restore();
      }
      if (!tracksOnMap()) return;
      c.save();
      c.beginPath();
      c.rect(viewport.left, viewport.top, viewport.right - viewport.left, viewport.bottom - viewport.top);
      c.clip();
      const selected = mapMarker(window.selectedV4Track);
      const hovered = mapMarker(window.hoveredV4Track);
      drawGroupFrames(c,selected,hovered);
      for (const t of visibleMarkers) {
        const isSel = selected === t;
        const isHov = !isSel && hovered === t;
        if (isSel || isHov) continue;
        const [x, y] = projection2D(t.position_m);
        if (x < viewport.left || x > viewport.right || y < viewport.top || y > viewport.bottom) continue;
        c.beginPath();
        const r = t.furniture_reviewed || t.matched_gt ? 4.5 : 3.2;
        c.arc(x, y, r, 0, Math.PI * 2);
        c.fillStyle = t.furniture_reviewed || t.matched_gt ? '#16a34a' : '#f97316';
        c.fill();
        if (t.matched_gt) {
          c.lineWidth = 1.0;
          c.strokeStyle = '#0f3b47';
          c.stroke();
        }
      }
      if (hovered && !hovered.group && hovered !== selected) {
        const t = hovered;
        const [x, y] = projection2D(t.position_m);
        c.beginPath();
        c.arc(x, y, 7.0, 0, Math.PI * 2);
        c.fillStyle = t.group ? '#0e7490' : t.furniture_reviewed || t.matched_gt ? '#16a34a' : '#f97316';
        c.fill();
        c.lineWidth = 1.5;
        c.strokeStyle = '#0f3b47';
        c.stroke();
        c.beginPath();
        c.arc(x, y, 11.5, 0, Math.PI * 2);
        c.lineWidth = 2.5;
        c.strokeStyle = '#06b6d4';
        c.stroke();
      }
      if (selected && !selected.group) {
        const t = selected;
        const [x, y] = projection2D(t.position_m);
        c.beginPath();
        c.arc(x, y, 16, 0, Math.PI * 2);
        c.fillStyle = 'rgba(255,45,85,0.22)';
        c.fill();
        c.lineWidth = 3;
        c.strokeStyle = '#ffffff';
        c.stroke();
        c.beginPath();
        c.arc(x, y, 9, 0, Math.PI * 2);
        c.fillStyle = '#ff2d55';
        c.fill();
        c.lineWidth = 2.5;
        c.strokeStyle = '#ffe082';
        c.stroke();
      }
      const drawV4Label = (t, bg) => {
        const [x, y] = projection2D(t.position_m);
        const lbl = t.group ? `${t.group.name} · ${t.group.observed_member_ids.length} 块`
          : `v4 #${t.track_id} ${t.furniture_reviewed || t.furniture_auto || t.subtype ? t.class_zh : t.class_name}${t.matched_gt ? ' ✓' : ''}`;
        c.font = 'bold 13px system-ui,sans-serif';
        const w = c.measureText(lbl).width + 12;
        c.fillStyle = bg;
        c.fillRect(x - w/2, y - 30, w, 20);
        c.fillStyle = '#ffe082';
        c.fillText(lbl, x - w/2 + 6, y - 16);
      };
      if (selected && !selected.group) drawV4Label(selected, '#0f3b47');
      if (hovered && !hovered.group && hovered !== selected) drawV4Label(hovered, '#0e7490');
      c.restore();
    };
  }

  function cartTrajectoriesVisible() {
    return (document.getElementById('layer-events')?.checked || document.getElementById('layer-objects')?.checked)
      && window.__MAP_SOURCES__?.p1
      && Array.isArray(window.__CART_TRAJECTORIES__)
      && window.__CART_TRAJECTORIES__.length > 0;
  }

  function pointToSegDist(px, py, x1, y1, x2, y2) {
    const dx = x2 - x1, dy = y2 - y1;
    const len2 = dx * dx + dy * dy;
    let t = len2 > 1e-6 ? ((px - x1) * dx + (py - y1) * dy) / len2 : 0;
    t = Math.max(0, Math.min(1, t));
    return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
  }

  function cartTrackAt(pt, radius) {
    if (!cartTrajectoriesVisible() || use3D) return null;
    const [px, py] = pt;
    let best = null, bestDist = radius;
    window.__CART_TRAJECTORIES__.forEach((tr, idx) => {
      const r = tr._badgeRect;
      if (r && px >= r[0] && px <= r[0] + r[2] && py >= r[1] && py <= r[1] + r[3]) {
        best = { tr, idx };
        bestDist = 0;
        return;
      }
      const traj = tr.trajectory_xy || [];
      if (traj.length < 2) return;
      const pts = traj.map(p => projection2D([p[0], p[1], 0]));
      for (let i = 1; i < pts.length; i++) {
        const d = pointToSegDist(px, py, pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1]);
        if (d < bestDist) {
          bestDist = d;
          best = { tr, idx };
        }
      }
    });
    return best;
  }

  function showCartTrackSidebar(tr, idx, isHover) {
    if (!tr) return;
    if (!isHover) window.showMapDetail?.();
    const g = id => document.getElementById(id);
    if (g('event-compare-photos')) g('event-compare-photos').classList.add('hidden');
    if (g('merge-history-box')) g('merge-history-box').classList.add('hidden');
    if (g('intro')) g('intro').classList.add('hidden');
    if (g('region-detail')) g('region-detail').classList.add('hidden');
    if (g('selection')) g('selection').classList.remove('hidden');
    if (g('detail-title')) {
      g('detail-title').textContent = isHover
        ? `👁️ 悬停预览 · 移动物体轨迹 #${idx + 1}`
        : `🎯 已选中 · 移动物体轨迹 #${idx + 1}`;
    }
    if (g('object-name')) g('object-name').textContent = `移动蓝色手推车 #${idx + 1} / Moving Blue Cart`;
    if (g('object-category')) g('object-category').textContent = '08-13 首期建图 · L2 可移动物体（含轨迹）';
    const sb = g('source-badges');
    if (sb) {
      sb.replaceChildren();
      const b1 = document.createElement('span');
      b1.className = 'badge badge-fg';
      b1.textContent = '🚚 动态轨迹物体';
      const b2 = document.createElement('span');
      b2.className = 'badge';
      b2.textContent = `净位移 ${Number(tr.displacement_m || 0).toFixed(1)} m`;
      const b3 = document.createElement('span');
      b3.className = 'badge';
      b3.textContent = '08-13 · 基准录制';
      sb.append(b1, b2, b3);
    }
    if (g('description-zh-label')) {
      g('description-zh-label').classList.remove('hidden');
      g('description-zh-label').textContent = '移动轨迹与空间位置';
    }
    if (g('description-en-label')) g('description-en-label').classList.add('hidden');
    const p0 = (tr.position_start || [0, 0, 0]).map(v => Number(v).toFixed(2)).join(', ');
    const p1 = (tr.position_end || [0, 0, 0]).map(v => Number(v).toFixed(2)).join(', ');
    if (g('description-zh')) {
      g('description-zh').textContent =
        `蓝色手推车在工作人员推动下沿园区道路移动：起点 (${p0}) m → 终点 (${p1}) m，` +
        `净位移 ${Number(tr.displacement_m || 0).toFixed(2)} m，有效观测 ${tr.num_obs} 帧。`;
    }
    if (g('description')) g('description').textContent = '';
    if (g('review-note')) g('review-note').classList.add('hidden');
    if (g('observation')) {
      g('observation').textContent = `帧段 f${tr.frame_start} ~ f${tr.frame_end}（最佳观测帧 f${tr.best_frame} · 置信度 ${Number(tr.best_conf || 0).toFixed(2)}）`;
    }
    if (g('entity-history')) {
      g('entity-history').textContent = `Track ID #${tr.track_id} · 类别 cart · 颜色 ${tr.color || 'blue'} · 已平滑简化为 ${(tr.trajectory_xy || []).length} 个关键路点`;
    }
    if (g('native-details')) g('native-details').classList.add('hidden');
    const fullUrl = tr.evidence_url || `/frame?session=20260813_152548&index=${tr.best_frame}`;
    showV4Evidence(tr.crop || fullUrl, fullUrl, `移动蓝车 #${idx + 1} · 最佳帧 f${tr.best_frame}`, `移动蓝色手推车 #${idx + 1}（f${tr.best_frame}）`, isHover);
  }

  // Hover & click interaction on 2D map canvas for v4 nodes & moving cart trajectories
  if (typeof canvas !== 'undefined' && typeof nearest === 'function' && typeof canvasPoint === 'function') {
    let v4HoverRaf = 0;
    canvas.addEventListener('mousemove', event => {
      cancelAnimationFrame(v4HoverRaf);
      v4HoverRaf = requestAnimationFrame(() => {
        if (use3D || pan || !canvas.matches(':hover') || document.body.classList.contains('place-detail')) return;
        const pt = canvasPoint(event);
        if (window.hitDistrictLabel?.(pt)) return;
        const cartHit = cartTrackAt(pt, 9);
        if (cartHit) {
          canvas.style.cursor = 'pointer';
          if (window.hoveredCartTrack !== cartHit.tr) {
            window.hoveredCartTrack = cartHit.tr;
            if (typeof scheduleFlat === 'function') scheduleFlat();
            showCartTrackSidebar(cartHit.tr, cartHit.idx, cartHit.tr !== window.selectedCartTrack);
          }
          return;
        } else if (window.hoveredCartTrack) {
          window.hoveredCartTrack = null;
          if (typeof scheduleFlat === 'function') scheduleFlat();
          if (window.selectedCartTrack && !currentObject && !currentEvent) {
            const sIdx = window.__CART_TRAJECTORIES__.indexOf(window.selectedCartTrack);
            if (sIdx >= 0) showCartTrackSidebar(window.selectedCartTrack, sIdx, false);
          }
        }
        if (!tracksOnMap()) return;
        const hit = visibleTrackAt(pt, 13);
        if (hit) canvas.style.cursor = 'pointer';
        if (hit !== window.hoveredV4Track || (!hit && frameTrack && !framePanel.isConnected && !hoveredObject)) {
          window.hoveredV4Track = hit;
          if (typeof scheduleFlat === 'function') scheduleFlat();
          if (hit) showV4Sidebar(hit, hit !== window.selectedV4Track);
          else if (window.selectedV4Track && !currentObject && !currentEvent && !historyMarkerAt(pt, 13)) showV4Sidebar(window.selectedV4Track, false);
        }
      });
    });
    canvas.addEventListener('mouseleave', () => {
      cancelAnimationFrame(v4HoverRaf);
      if (window.hoveredCartTrack) {
        window.hoveredCartTrack = null;
        if (typeof scheduleFlat === 'function') scheduleFlat();
      }
      if (window.hoveredV4Track || (frameTrack && !framePanel.isConnected)) {
        window.hoveredV4Track = null;
        if (typeof scheduleFlat === 'function') scheduleFlat();
        if (window.selectedV4Track && !currentObject && !currentEvent && !document.body.classList.contains('place-detail')) {
          showV4Sidebar(window.selectedV4Track, false);
        }
      }
    });
    const origCanvasClick = canvas.onclick;
    canvas.onclick = event => {
      if (typeof suppressClick !== 'undefined' && suppressClick) return;
      cancelAnimationFrame(v4HoverRaf);
      cancelAnimationFrame(hoverFrame);
      const pt = canvasPoint(event);
      if (pt[0] >= viewport.left && pt[0] <= viewport.right && pt[1] >= viewport.top && pt[1] <= viewport.bottom) {
        const cartHit = window.hitDistrictLabel?.(pt) ? null : cartTrackAt(pt, 11);
        if (cartHit) {
          window.selectedCartTrack = cartHit.tr;
          window.selectedV4Track = null;
          if (typeof currentObject !== 'undefined') currentObject = null;
          if (typeof currentEvent !== 'undefined') currentEvent = null;
          if (typeof scheduleFlat === 'function') scheduleFlat();
          showCartTrackSidebar(cartHit.tr, cartHit.idx, false);
          return;
        }
        if (tracksOnMap()) {
          const hit = window.hitDistrictLabel?.(pt) ? null : visibleTrackAt(pt, 14);
          if (hit) {
            window.selectedCartTrack = null;
            selectV4Marker(hit);
            return;
          }
        }
      }
      window.selectedCartTrack = null;
      if (typeof origCanvasClick === 'function') origCanvasClick(event);
    };
  }
  function requestedTrack() {
    if (!params.has('track')) return null;
    const id = Number(params.get('track'));
    if (tracksById.has(id)) return tracksById.get(id);
    // Source tracks can split. A link with an ambiguous parent must not guess.
    const parents = V4.tracks.filter(t => t.parts.includes(id) ||
      t.part_track_ids.includes(id) || t.fragment_track_ids.includes(id));
    return parents.length === 1 ? parents[0] : null;
  }
  const requested = location.hash === '#v4' && (groupMarkers.get(params.get('group')) || requestedTrack());
  if (requested) requestAnimationFrame(() => {
    selectV4Marker(requested, false);
    focusMarker(mapMarker(requested));
  });
})();
</script>
"""


def configure_history_map(inject, place_count):
    """Apply independent layer controls to the shared historical map template."""
    inject("const initialObject = sourceObject || queryObject || periodObjects().find(o => o.memory_entity_id === params.get('entity_id'));",
           """const requestedEntity = params.get('entity_id');
const canonicalEntity = MAP.entity_aliases?.[requestedEntity] ||
    byDisplayId('master:' + requestedEntity)?.memory_entity_id || requestedEntity;
const initialObject = sourceObject || queryObject ||
    (canonicalEntity && periodObjects().find(o => o.memory_entity_id === canonicalEntity));""")
    object_button = '<button id="object-tab" data-tab="objects" class="active">📦 物体记忆巡检</button>'
    inject(object_button, '<button id="history-tab" data-tab="objects" type="button" class="active">建图结果</button>')
    inject("function periodObjects() {\n    return periodViews[activePeriod].object_ids.map(id => objects.get(String(id)));\n}",
           """function periodObjects() {
    const src = window.__MAP_SOURCES__;
    if (src && !src.p1 && !src.p2) return [];
    return periodViews[activePeriod].object_ids.map(id => objects.get(String(id))).filter(Boolean);
}""")
    inject("function periodEvents() {\n    return periodViews[activePeriod].event_ids.map(id => eventsById.get(String(id)));\n}",
           """function periodEvents() {
    const src = window.__MAP_SOURCES__;
    const hist = (!src || src.p1 || src.p2)
        ? periodViews[activePeriod].event_ids.map(id => eventsById.get(String(id))).filter(Boolean)
        : [];
    const histZones = ((!src || src.p1) && Array.isArray(window.__ZONE_EVENTS__))
        ? window.__ZONE_EVENTS__.filter(z => !z.is_v4_event)
        : [];
    const rt = (src?.v4 && Array.isArray(window.__V4_MAP_EVENTS__)) ? window.__V4_MAP_EVENTS__ : [];
    return hist.concat(histZones, rt);
}""")
    inject("    $('object-tab').textContent = `📦 物体记忆巡检（${pool.length}）`;\n"
           "    $('event-tab').textContent = `📅 事件记忆巡检（${events.length}）`;\n", "")
    inject("    $('object-layer-label').textContent = `物体节点（${pool.length} 个，按类别分色）`;\n"
           "    if (mode === 'objects') $('mode-title').textContent = `物体记忆节点（${pool.length} 个）`;",
           """    const src = window.__MAP_SOURCES__ || { p1: true, p2: true, v4: false };
    const histObjCount = pool.length;
    const v4ObjCount = src.v4 ? (window.__V4_VISIBLE_COUNT__ ?? 0) : 0;
    const totalObj = histObjCount + v4ObjCount;
    if (histObjCount > 0 && v4ObjCount > 0) {
        $('object-layer-label').textContent = `物体节点（${totalObj} 个：慢建图 ${histObjCount} + 实时 ${v4ObjCount}）`;
    } else if (v4ObjCount > 0) {
        $('object-layer-label').textContent = `物体节点（${v4ObjCount} 个，绿匹配/橙未匹配）`;
    } else if (histObjCount > 0) {
        $('object-layer-label').textContent = `物体节点（${histObjCount} 个，按类别分色）`;
    } else {
        $('object-layer-label').textContent = '物体节点（0 个，请在上方勾选期次）';
    }
    const histEvCount = events.filter(e => !e.is_v4_event).length;
    const v4EvCount = events.filter(e => e.is_v4_event).length;
    if (histEvCount > 0 && v4EvCount > 0) {
        $('event-layer-label').textContent = `结构化事件记忆点（${events.length} 条：慢建图 ${histEvCount} + 实时 ${v4EvCount}）`;
    } else {
        $('event-layer-label').textContent = `结构化事件记忆点（${events.length} 条，按类型分色）`;
    }
    const parts = [];
    if (src.p1) parts.push('08-13慢建图');
    if (src.p2) parts.push('08-27慢建图');
    if (src.v4) parts.push('08-27 v4.1实时');
    $('period-summary').textContent = parts.length
        ? `当前叠加：${parts.join(' + ')} · ${totalObj} 个物体 · ${events.length} 条事件`
        : '未勾选任何建图期次，请在上方勾选';""")

    event_label = '<label><input type="checkbox" id="layer-events"> 结构化事件记忆点（按类型分色）</label>'
    inject(event_label, "")
    object_label = '<label><input type="checkbox" id="layer-objects"> <span id="object-layer-label">物体节点（按类别分色）</span></label>'
    inject(object_label, f"""<label><input type="checkbox" id="layer-objects" checked> <span id="object-layer-label">物体节点（按类别分色）</span></label>
      <label><input type="checkbox" id="layer-events"> <span id="event-layer-label">结构化事件记忆点（按类型分色）</span></label>
      <label><input type="checkbox" id="layer-districts"> 巡检地区划分（{place_count}）</label>""")
    inject('<label><input type="checkbox" id="layer-regions"> 自动区域代表点</label>',
           '<label><input type="checkbox" id="layer-regions"> <span id="legacy-region-label">旧版 Hydra 区域代表点</span></label>')
    inject("$('place-totals').textContent=", """$('legacy-region-label').textContent = `旧版 Hydra 区域代表点（${MAP.regions.length}）`;
$('place-totals').textContent=""")
    inject('<div style="margin:6px 0 6px 18px;', '<div id="object-layer-legend" style="margin:6px 0 6px 18px;')
    inject('<div style="margin:6px 0 4px 18px;', '<div id="event-layer-legend" style="margin:6px 0 4px 18px;')

    # Keep ledger counts and membership intact. Only expand parent records
    # with measured child geometry in the 2D drawing / picking pool.
    inject("function activePool(){", """const historyLabels=[];
function historyMembers(g){
    return (g.group_members||[]).map(id=>objects.get(String(id))).filter(o=>o?.position);
}
function expandedMarkers(pool){
    return [...new Set(pool.flatMap(o=>{
        const members=historyMembers(o);
        return members.length>1 ? members : [o];
    }))];
}
function activePool(){""")
    inject("    const visibleObjects = objectLayerVisible ? activePool() : [];", """
    const historicalObjects = objectLayerVisible ? activePool() : [];
    historyLabels.length=0;
    window.drawHistoryGroupFrames?.(c,historicalObjects.filter(o=>o.group_members?.length));
    const visibleObjects = expandedMarkers(historicalObjects);""")
    inject("        if(currentObject&&currentObject.position){",
           "        if(currentObject&&currentObject.position && historyMembers(currentObject).length<2){")
    inject("function selectMode(t){", """function refreshHistoryPanels(){
    const historical = ['objects','events','environment'].includes(mode);
    const showObjects = historical && $('layer-objects').checked;
    const showEvents = historical && $('layer-events').checked;
    $('object-sidebar-tip').classList.toggle('hidden', !showObjects);
    $('object-controls').classList.toggle('hidden', !showObjects);
    $('event-controls').classList.toggle('hidden', !showEvents);
    if (showObjects) search();
    if (showEvents) renderEvents();
}
function selectMode(t){""")
    inject("b.classList.toggle('active',b.dataset.tab===t)",
           "b.classList.toggle('active',b.dataset.tab===t || (t==='events' && b.id==='history-tab'))")
    inject("events:['结构化事件记忆','浏览角色活动、人物交互、车辆运动，以及带两期原图的物体变化。'],",
           "events:['建图结果图层','勾选上方建图期次（支持多期叠加），在下方选择要显示的图层。'],")
    inject("objects:[`物体记忆节点（${periodObjects().length} 个）`,'按类别分色显示所选巡检录制的物体。鼠标悬停地图上的节点可在右侧即时预览，点击则锁定高亮并定位下方卡片。'],",
           "objects:['建图结果图层','勾选上方建图期次（支持多期叠加），在下方选择要显示的图层。'],")
    inject("""    $('object-sidebar-tip').classList.toggle('hidden',t!=='objects');
    $('object-controls').classList.toggle('hidden',t!=='objects'&&t!=='environment');
    $('event-controls').classList.toggle('hidden',t!=='events');
    if($('layer-objects'))$('layer-objects').checked=(t==='objects'||t==='environment');
    if($('layer-events'))$('layer-events').checked=(t==='events');
""", "")
    inject("    $('layer-objects').checked=t==='objects';\n", "")
    inject("    if(t==='objects'||t==='environment')search();\n    if(t==='events')renderEvents();", "    refreshHistoryPanels();")
    inject("    if (mode === 'events') renderEvents();\n    else search();", "    refreshHistoryPanels();")
    inject("    if(mode==='objects')search(true);", "    if (mode!=='v4' && $('layer-objects').checked) search(true);")
    inject("    if (key && key !== activePeriod) showPeriod(key);\n    selectMode('objects');",
           "    if (key && key !== activePeriod) showPeriod(key);\n    $('layer-objects').checked = true;\n    refreshHistoryPanels();\n    layers();")
    inject("    if(p.curveNumber===9){selectMode('events');selectEvent(eventsById.get(String(p.customdata)))}\n"
           "    else if(p.curveNumber===2){selectMode('objects');selectObject(p.customdata)}",
           "    if(p.curveNumber===9)selectEvent(eventsById.get(String(p.customdata)));\n"
           "    else if(p.curveNumber===2)selectObject(p.customdata);")
    inject("const initialEvent = eventsById.get(params.get('event_id'));\nconst hash = location.hash;",
           """const initialEvent = eventsById.get(params.get('event_id'));
const hash = location.hash;
if (initialEvent || ['#events','#event-controls','#event-recheck'].includes(hash)) {
    $('layer-objects').checked = false;
    $('layer-events').checked = true;
}""")
    inject("} else if (hash === '#event-controls' || hash === '#event-recheck') {",
           "} else if (['#events','#event-controls','#event-recheck'].includes(hash)) {")
    inject("""if($('layer-events'))$('layer-events').onchange=()=>{if($('layer-events').checked&&mode!=='events')selectMode('events');else{sync3DPeriod();scheduleFlat();}};
if($('layer-objects'))$('layer-objects').addEventListener('change',()=>{if($('layer-objects').checked&&mode==='events')selectMode('objects');});""",
           """for (const id of ['layer-objects','layer-events']) {
    $(id).onchange = () => {
        if (id === 'layer-objects' && !$(id).checked) {
            currentObject = hoveredObject = null;
            if (!window.selectedV4Track && !window.hoveredV4Track) photoRevision++;
            P.restyle(plot,{visible:false},[6,7,8]);
        } else if (id === 'layer-events' && !$(id).checked) {
            currentEvent = hoveredEvent = null;
        }
        if (!currentObject && !currentEvent && !window.selectedV4Track) {
            $('selection').classList.add('hidden');
            $('intro').classList.remove('hidden');
            $('detail-title').textContent = '原图证据与对象详情';
        }
        refreshHistoryPanels();
        layers();
    };
}""")
    inject("    if($('layer-places').checked){\n        MAP.places.xyz.forEach", "    window.drawDistricts?.(c);\n    if($('layer-places').checked){\n        MAP.places.xyz.forEach")
    inject("    if(currentEvent&&currentEvent.position&&!isReviewEvent(currentEvent)){", "    if($('layer-events').checked&&currentEvent&&currentEvent.position&&!isReviewEvent(currentEvent)){")
    inject("    if(currentObject?.box_segments){\n        c.strokeStyle", "    if(objectLayerVisible && currentObject?.box_segments){\n        c.strokeStyle")
    inject("async function selectObject(id){", """async function selectObject(id){
    window.discardV4Frame?.();
    window.showMapDetail?.();
    window.selectedV4Track = window.hoveredV4Track = null;
    const source = $('source-image');
    source.onclick = () => openObjectZoom(currentObject || hoveredObject);""")
    inject("async function selectEvent(ev){\n    if(!ev)return;", """async function selectEvent(ev){
    if(!ev)return;
    window.discardV4Frame?.();
    photoRevision++;
    window.showMapDetail?.();
    window.selectedV4Track = window.hoveredV4Track = null;""")
    inject("const typeLbl=ev.event_type==='object_state_change'?'🔄 跨期物体变化 (08-13→08-27)':(ev.event_type==='dynamic_object_motion'?'🚌 动态物体运动':(ev.event_type==='human_object_interaction'?'🤝 人-物交互事件':'🚶 人物活动事件'));",
           "const typeLbl=ev.event_type==='construction_zone'?'🚧 区域施工场景':(ev.event_type==='object_state_change'?'🔄 跨期物体变化 (08-13→08-27)':(ev.event_type==='dynamic_object_motion'?'🚌 动态物体运动':(ev.event_type==='human_object_interaction'?'🤝 人-物交互事件':'🚶 人物活动事件')));")
    inject("""    const clickPool=$('layer-objects').checked?activePool():[];
    const fullClickPool=$('layer-unmerged')?.checked?clickPool.concat(unmergedPool):clickPool;
    const ev=($('layer-events')&&$('layer-events').checked&&mapEvents.length)?nearest(mapEvents,point,e=>e.position,14):null;
    const o=fullClickPool.length?nearest(fullClickPool,point,o=>o.position,14):null;
    if(ev&&(mode==='events'||!o)){selectEvent(ev);return;}
    if(o&&(!r||mode==='objects')){currentEvent=null;if(mode!=='objects')selectMode('objects');selectObject(o.id)}
    else if(r){if(mode!=='regions')selectMode('regions');$('region-select').value=r.id;selectRegion(r.id)}""",
           """    if (window.hitDistrictLabel?.(point)) {
        window.selectDistrictAt(point);
        return;
    }
    const hit = historyMarkerAt(point, 14);
    if (hit?.event) selectEvent(hit.record);
    else if (hit) selectObject(hit.record.id);
    else if (r) {if(mode!=='regions')selectMode('regions');$('region-select').value=r.id;selectRegion(r.id)}
    else window.selectDistrictAt?.(point);""")
    inject("canvas.onclick=event=>{\n    if(suppressClick)return;", """function historyMarkerAt(point, radius){
    const pool = $('layer-objects').checked ? expandedMarkers(activePool()) : [];
    const label=pool.length && $('layer-group-boxes').checked && historyLabels.find(h=>
        Math.abs(point[0]-h.x)<45 && point[1]>=h.y && point[1]<=h.y+20);
    if(label) return {record:label.record, event:false, distance:0};
    const object = nearest($('layer-unmerged').checked ? pool.concat(unmergedPool) : pool, point, o=>o.position, radius);
    const event = $('layer-events').checked ? nearest(mapEvents, point, e=>e.position, radius) : null;
    let best = null;
    for (const [record, isEvent] of [[object,false],[event,true]]) {
        if (!record) continue;
        const [x,y] = projection2D(record.position);
        const distance = Math.hypot(x-point[0], y-point[1]);
        if (!best || distance < best.distance) best = {record, event:isEvent, distance};
    }
    return best;
}
canvas.onclick=event=>{
    if(suppressClick)return;""")
    inject("""    const clickPool=$('layer-objects').checked?activePool():[];
    const o=clickPool.length?nearest(clickPool,point,x=>x.position,13):null;
    const ev=($('layer-events')&&$('layer-events').checked&&mapEvents.length)?nearest(mapEvents,point,e=>e.position,13):null;
    canvas.style.cursor=(o||ev)?'pointer':'grab';
    if(ev&&(mode==='events'||!o)){""", """    const label = window.hitDistrictLabel?.(point);
    const hit = label ? null : historyMarkerAt(point, 13);
    const o = hit && !hit.event ? hit.record : null;
    const ev = hit?.event ? hit.record : null;
    canvas.style.cursor=label||hit?'pointer':'grab';
    if(ev){""")
    inject("        if(o)previewObjectSidebar(o);", """        if (o && !document.body.classList.contains('place-detail')) {
            $('source-image').onclick = () => openObjectZoom(o);
            previewObjectSidebar(o);
        }""")
    inject("im.src=o.crop;im.loading='lazy';", "im.loading='lazy';im.fetchPriority='low';im.src=o.crop;")
    inject("im.alt=o.thumbnail_kind==='frame_context'?'原图整帧参考':'候选位置附近的原图裁剪';",
           "im.alt=(o.safety?.name_zh || o.class_name)+' · 橙框标注 · 第 '+o.frame+' 帧';")
    inject("        if(generation===photoRevision)$('source-caption').textContent='原图读取失败：'+error.message;",
           """        if (generation !== photoRevision) return;
        clearPhoto();
        if (o.crop) $('source-image').src = o.crop;
        $('source-caption').textContent = o.crop ? '原图读取失败，已显示带框缩略图。点击图片重试。' : '原图读取失败。';""")
    # The historical overlay shares this sidebar. Hovering it must not bypass
    # the full-frame opt-in, even with both map layers enabled.
    inject("    const gen=++photoRevision;\n    await loadPhoto(o,gen);", """
    photoRevision++;
    clearPhoto();
    if (o.crop && o.crop !== o.frame_url) $('source-image').src = o.crop;
    $('source-caption').textContent = o.frame_url ? '点击物体查看完整原图' : '暂无原图';""")


def memory_payload(path, run, ledger_hash=None):
    assets = {}
    data = []
    with Memory(path) as mem:
        if (
            (ledger_hash or hashlib.sha256(REVIEWED_DB.read_bytes()).hexdigest())
            != mem.db.execute("SELECT value FROM metadata WHERE key='ledger_sha256'").fetchone()[0]
        ):
            raise ValueError("Index built from a different ledger")
        if mem.db.execute("SELECT count(*) FROM nodes WHERE kind='Track'").fetchone()[0] != len(
            run["tracks"]
        ):
            raise ValueError("Rebuild the graph from the run being published")
        for (pid,) in mem.db.execute("SELECT id FROM nodes WHERE kind='Place' ORDER BY id"):
            history = mem.place_history(pid, include_online=True)
            for row in history["history"]:
                row["track_ids"] = [r["attributes"]["track_id"] for r in row.pop("tracks", [])]
                row.pop("alerts", None)
                for r in row["objects"] + row["episodes"]:
                    attrs = r.pop("attributes")
                    r["ambiguous"] = attrs["location"]["ambiguous"]
                    evidence = r.pop("evidence_refs")
                    if r["kind"] == "Observation":
                        path = (PROJECT / evidence[0]).resolve(strict=True)
                        if not path.is_relative_to(PROJECT) or path.suffix.lower() not in (
                            ".png",
                            ".jpg",
                            ".jpeg",
                        ):
                            raise ValueError(path)
                        key = "memory-v4-" + hashlib.sha256(str(path).encode()).hexdigest()[:18] + path.suffix
                        assets[key] = path
                        r.update(
                            name=attrs["name"],
                            frame=path.stem,
                            url="/guide/" + key,
                            entity_kind=attrs["entity_kind"],
                            box=attrs["bbox_2d"],
                        )
                    else:
                        r["change_type"] = attrs["change_type"]
            data.append(history)
    return data, assets


def link(asset, name, guide_dir=GUIDE_DIR):
    dst = guide_dir / name
    if dst.is_symlink() and dst.resolve() == asset.resolve():
        return
    if dst.is_file() and not dst.is_symlink():
        backup = guide_dir / "backup-pre-v4"
        backup.mkdir(exist_ok=True)
        if not (backup / name).exists():
            shutil.copy2(dst, backup / name)
    new = guide_dir / (".new-" + uuid4().hex)
    new.symlink_to(os.path.relpath(asset, guide_dir))
    os.replace(new, dst)


def capacity_summary(db, run):
    """Only show benchmark figures measured with the exact published index."""
    report = run / "benchmark-30.json"
    if not report.is_file():
        report = HERE / "runs/benchmark-30-v41.json" if db.name=="memory-v41.sqlite3" else HERE / "runs/benchmark-30-v4.json"
    if not report.exists():
        return ""
    data = json.loads(report.read_text())
    if not data.get("synthetic") or data["source_sha256"] != hashlib.sha256(db.read_bytes()).hexdigest():
        return ""
    seed = data["seed"]["rows"]
    sim = data["expanded"]
    size = (data["ledger"]["expanded_bytes"] + sim["file_bytes"]) / 2**20
    p95 = data["queries"]["place_history"]["p95_ms"]
    return f"""<details id="memory-storage">
      <summary>记忆图 · {seed["recordings"]} 期实测，{seed["nodes"]:,} 个节点，{seed["edges"]:,} 条边　|　查看 {sim["rows"]["recordings"]} 期容量模拟</summary>
      <p>按两期记录扩展到 {sim["rows"]["recordings"]} 期，模拟库共 {sim["rows"]["nodes"]:,} 个节点、{sim["rows"]["edges"]:,} 条边。
      SQLite 账本与检索库合计 {size:.2f} MiB，含视觉向量，不含原图、深度、视频和地图。
      单个地点查询全部历史的 P95 为 {p95:.2f} 毫秒（本机单客户端，重复 {data["repeats"]} 次）。模拟数据不参与问答。</p>
      </details>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    current_runs = CURRENT_RUNS
    default_run = next((path for path in current_runs if (path / "evaluation.json").is_file()), V4_DIR)
    parser.add_argument("--run-dir", type=Path, default=default_run)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--guide-dir", type=Path, default=GUIDE_DIR)
    parser.add_argument("--preview", action="store_true", help="Build only, leave public URLs unchanged")
    parser.add_argument("--compare-run", type=Path, help="Additional physical replay for the comparison page")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if args.db is None:
        args.db = HERE / "runs/memory-v41.sqlite3" if run in {p.resolve() for p in current_runs} else DEFAULT_DB
    if run == (HERE / "runs/full-0827-v3").resolve():
        raise ValueError("Do not overwrite v3")
    with Memory(args.db) as m:
        row = m.db.execute(
            "SELECT value FROM metadata WHERE key=?", ("run_sha256:" + P2_DATASET.name,)
        ).fetchone()
        if not row or row[0] != run_fingerprint(run):
            raise ValueError("Mismatched run and retrieval snapshot")
        row = m.db.execute("SELECT value FROM metadata WHERE key='history_physical'").fetchone()
        projection = json.loads(row[0]) if row else None
        if projection and projection["source_sha256"] != hashlib.sha256(REVIEWED_DB.read_bytes()).hexdigest():
            raise ValueError("Mismatched historical source")
        if not projection and (run / "history-physical.json").exists():
            raise ValueError("Rebuild the graph from the physical ledger before publishing")
    guide_dir = args.guide_dir.resolve()
    if not args.preview:
        guide_dir.mkdir(parents=True, exist_ok=True)
    publish = partial(link, guide_dir=guide_dir)
    v4, crop_assets = build_v4_payload(run, inline_crops=args.preview)
    if projection:
        aliases = projection["aliases"]
        for track in v4["tracks"]:
            track["autolink"] = aliases.get(track["autolink"], track["autolink"])
    mem, assets = memory_payload(args.db, v4, projection["ledger_sha256"] if projection else None)
    assets.update(crop_assets)
    alerts = json.loads((run / "alerts.json").read_text())
    for change in v4["changes"]["gt_change_details"]:
        for alert in alerts["tier2_confirmed"] + alerts["rejected_or_pending"]:
            if change["candidate_seq"] == alert["seq"] and alert.get("comparison_image"):
                verdict = alert.get("verdict", {})
                tags = {
                    "same_place": "同一地点",
                    "same_slot": "同一车位",
                    "same_object": "同一物体",
                    "box_is_target": "目标类别一致",
                    "history_visible": "历史位置可见",
                    "history_has_target": "历史已有该目标",
                    "position_clear": "位置清楚",
                    "object_gone": "物体离开",
                }
                states = [
                    label + (" ✓" if verdict[k] else " ×")
                    for k, label in tags.items()
                    if type(verdict.get(k)) is bool
                ]
                change["reason"] = "模型判断 · " + "，".join(states) if states else "模型没有可用的判断"
                image = comparison_file(run, alert["comparison_image"]).resolve(strict=True)
                if not image.is_relative_to(run) or image.suffix.lower() != ".jpg":
                    raise ValueError(image)
                change["comparison"] = "data:image/jpeg;base64," + base64.b64encode(
                    image.read_bytes()
                ).decode("ascii")
    obj, rt, chg = v4["obj"], v4["runtime"], v4["changes"]
    total, frames = len(v4["tracks"]), rt["frames"]
    banner = f"""<div class="v4-banner">
  <div class="v4-kpis">
    <div class="v4-kpi">当帧定位 / 含回填<b>{rt["live_localized_frames"] / frames:.1%} / {rt["localized_frames"] / frames:.1%}</b></div>
    <div class="v4-kpi">前端实测 · 含读盘<b>{rt["wall_fps"]} FPS · P95 {rt["wall_ms_p95"]:.0f} ms</b></div>
    <div class="v4-kpi">合并后召回 / 对审定集精确率<b>{obj["recall_overall"]:.1%} / {obj["precision_vs_gt"]:.1%}</b></div>
    <div class="v4-kpi">重放后严格匹配 · 候选 / VLM<b>{chg["candidates_hit"]}/{chg["gt_changes_total"]} · {chg["vlm_confirmed_hit"]}/{chg["gt_changes_total"]}</b></div>
  </div>
  <div class="v4-actions">
    <a class="v4-btn" href="/guide/compare-videos.html" target="_blank" rel="noopener">全期视频对比</a>
    <a class="v4-btn alt" href="/guide/v4-report.md" target="_blank" rel="noopener">v4 验收报告</a>
    <a class="v4-btn alt" href="/guide/v3-showcase.html" target="_blank" rel="noopener">v3 原结果</a>
  </div>
</div>"""
    comparison_page = None
    if args.compare_run:
        from instance_comparison import comparison
        comparison_page = run / "physical-comparison.html"
        page = comparison(run,args.compare_run,make_crop_jpeg)
        temp = comparison_page.with_suffix(".tmp")
        temp.write_text(page,encoding="utf-8")
        os.replace(temp,comparison_page)
        banner = banner.replace('<div class="v4-actions">', '<div class="v4-actions"><a class="v4-btn" href="/guide/physical-comparison.html" target="_blank" rel="noopener">跨期单体对照</a>')
    diagram = PROJECT / "docs/current/v4/v4.1跨期记忆流程图.png"
    if diagram.is_file():
        banner = banner.replace('<div class="v4-actions">', '<div class="v4-actions"><a class="v4-btn alt" href="/guide/v41-flow.png" target="_blank" rel="noopener">方法流程图</a>')
    if rt.get("semantic_gate"):
        banner = banner.replace('href="/guide/v3-showcase.html"', 'href="/guide/v4-showcase.html"').replace('v3 原结果', 'v4 原标注')
        banner = banner.replace('v4 验收报告', 'v4.1 验收报告')
    html = BASE_HTML.read_text(encoding="utf-8").replace("http://localhost:8766/guide/", "/guide/")

    def inject(needle, replacement):
        nonlocal html
        if html.count(needle) != 1:
            raise ValueError(f"Legacy template changed: {needle}")
        html = html.replace(needle, replacement, 1)

    title = "园区 4D 记忆巡检 · 08-13 / 08-27"
    html = html.replace(title, "园区 4D 记忆巡检 · v4 · 08-13 / 08-27")
    if rt.get("semantic_gate"):
        html=html.replace("巡检 · v4 ·", "巡检 · v4.1 ·")
    review_css = (HERE / "v4_review_panel.css").read_text(encoding="utf-8")
    review_js = (HERE / "v4_review_panel.js").read_text(encoding="utf-8")
    inject("</head>", V4_CSS + '<style id="v4-review-style">' + review_css + "</style></head>")
    inject('<div class="tabs">', banner + '<div class="tabs">')
    event = '<button id="event-tab" data-tab="events">📅 事件记忆巡检</button>'
    inject(
        event,
        """
  <a id="qa-tab" class="qa-link" href="/guide/qa.html">记忆问答 ↗</a>""",
    )
    inject(
        '<div class="period-toolbar">',
        (HERE / "memory_panel.html").read_text() + capacity_summary(args.db, run) + '<div class="period-toolbar">',
    )
    inject(
        '<label for="period-select">巡检录制</label>\n  <select id="period-select" aria-describedby="period-summary"></select>',
        """<label>建图期次（可多选叠加）</label>
  <select id="period-select" aria-describedby="period-summary" style="display:none" aria-hidden="true"></select>
  <div class="map-source-bar" role="group" aria-label="选择要在地图上显示的建图结果">
    <label class="source-chip active"><input type="checkbox" id="src-p1" checked> 08-13 首期慢建图</label>
    <label class="source-chip active"><input type="checkbox" id="src-p2" checked> 08-27 二期慢建图</label>
    <label class="source-chip realtime"><input type="checkbox" id="src-v4"> 08-27 v4.1 实时建图</label>
    <span class="source-presets">
      <button type="button" class="source-preset" id="preset-slow">仅前两期慢建图</button>
      <button type="button" class="source-preset" id="preset-v4">仅实时建图</button>
      <button type="button" class="source-preset" id="preset-all">全部叠加</button>
    </span>
  </div>""",
    )
    configure_history_map(inject, len(mem))
    marker = '<label><input type="checkbox" id="layer-objects" checked>'
    inject(
        marker,
        '<div id="v4-array-controls"><label><input id="layer-group-boxes" type="checkbox" checked> 框出物体组 · 各点可单独查看</label>'
        + '<select id="v4-group-menu" style="max-width:100%;margin:0 0 12px;display:none" aria-label="定位物体组"><option value="">定位到物体组…</option></select></div>'
        + marker,
    )
    inject(
        "quality:['基准底图核对'",
        """
        v4:['v4 实时识别巡检','下方查看轨迹及双图证据。前端吞吐含读盘及回填，跨期对账与模型复核在轨迹完成后重放。变化须符合类别、变化类型，换车还须匹配原实体。'],
        quality:['基准底图核对'""",
    )
    # Put streaming and finalized measurements on separate rows.
    replay = json.loads((run / "replay.json").read_text())
    original = Path(replay["source"]).resolve()
    review, review_assets = build_review_payload(run, original, REVIEWED_DB, PROJECT, CLASS_ZH)
    if rt.get("semantic_gate") and review["activity"] is None and original.name == "full-0827-v41":
        from v4_review_payload import activity_events
        history_events, info = activity_events((HERE / "runs/full-0827-v4").resolve(),PROJECT,review_assets)
        if info:
            review["activity"] = dict(info, historical_run="full-0827-v4")
            review["events"] = history_events + review["events"]
    v4["review"] = {
        **review,
        "track_scope": hashlib.sha256((run / "tracks.json").read_bytes()).hexdigest()[:16],
        "track_session": P2_DATASET.name,
    }
    # Attach far-field construction zone events (08-13 + realtime run) for map polygon rendering
    zone_payload = []
    for zpath, zsrc, zds in (
        (HERE / "runs/history-v42/zone_events_0813.json", "history", PROJECT / "archive-backup/new-system/261130/dataset-1280x720"),
        (original / "activity/zone_events.json", "v4_realtime", P2_DATASET),
    ):
        if zpath.is_file():
            for z in json.loads(zpath.read_text(encoding="utf-8")):
                zcopy = dict(z, source=zsrc)
                fnum = z.get("frame")
                if fnum is not None:
                    img_p = zds / "rgb" / f"{int(fnum):06d}.png"
                    if img_p.is_file():
                        zkey = f"zone-{zsrc}-{int(fnum):06d}-{hashlib.sha256(str(img_p).encode()).hexdigest()[:12]}.png"
                        assets[zkey] = img_p
                        zcopy["evidence_url"] = "/guide/" + zkey
                zone_payload.append(zcopy)
    v4["zone_events"] = zone_payload
    # Attach tracked 08-13 moving blue cart trajectories (smoothed, simplified, with evidence crops)
    def _smooth_simplify_xy(pts: list[list[float]], win: int = 5, min_step_m: float = 1.2) -> list[list[float]]:
        if len(pts) <= 2:
            return pts
        half = win // 2
        sm = []
        for i in range(len(pts)):
            lo, hi = max(0, i - half), min(len(pts), i + half + 1)
            sx = sum(p[0] for p in pts[lo:hi]) / (hi - lo)
            sy = sum(p[1] for p in pts[lo:hi]) / (hi - lo)
            sm.append([round(sx, 2), round(sy, 2)])
        out = [sm[0]]
        for p in sm[1:-1]:
            if ((p[0] - out[-1][0]) ** 2 + (p[1] - out[-1][1]) ** 2) ** 0.5 >= min_step_m:
                out.append(p)
        if sm[-1] != out[-1]:
            out.append(sm[-1])
        return out

    cart_path = HERE / "runs/history-v42/cart_tracks_0813.json"
    p1_ds = PROJECT / "archive-backup/new-system/261130/dataset-1280x720"
    cart_trajs = []
    if cart_path.is_file():
        raw_carts = json.loads(cart_path.read_text(encoding="utf-8"))
        blue_moving = [
            t for t in raw_carts
            if t.get("color") == "blue" and t.get("num_obs", 0) >= 25 and t.get("displacement_m", 0) >= 7.0
            and t.get("frame_start", 0) >= 4890
        ]
        blue_moving.sort(key=lambda t: (-t.get("num_obs", 0), -t.get("displacement_m", 0)))
        for t in blue_moving[:3]:
            tc = dict(t)
            tc["trajectory_xy"] = _smooth_simplify_xy(t.get("trajectory_xy") or [], win=7, min_step_m=1.4)
            bf = int(t.get("best_frame") or t.get("frame_start") or 0)
            tc["evidence_url"] = f"/frame?session=20260813_152548&index={bf}"
            bbox = t.get("best_box")
            if bf and bbox and len(bbox) == 4 and (p1_ds / "rgb" / f"{bf:06d}.png").is_file():
                crop_bytes = make_crop_jpeg(bf, [int(round(v)) for v in bbox], dataset=p1_ds)
                if crop_bytes:
                    if args.preview:
                        tc["crop"] = "data:image/jpeg;base64," + base64.b64encode(crop_bytes).decode("ascii")
                    else:
                        digest = hashlib.sha256(crop_bytes).hexdigest()[:20]
                        cname = f"cart-v42-{t['track_id']}-{digest}.jpg"
                        casset = run / "track-crops" / cname
                        casset.parent.mkdir(exist_ok=True)
                        if not casset.is_file():
                            casset.write_bytes(crop_bytes)
                        assets[cname] = casset
                        tc["crop"] = "/guide/" + cname
            cart_trajs.append(tc)
    v4["cart_trajectories"] = cart_trajs
    assets.update(review_assets)
    live = json.loads((original / "evaluation.json").read_text())
    live_obj, live_chg = live["object_detection"], live["change_detection"]
    if live["runtime"] != rt:
        raise ValueError("Mismatched online and replay reports")
    streams = json.loads((original / "alerts.json").read_text())
    for change in chg["gt_change_details"]:
        ls = next(e for e in live_chg["gt_change_details"] if e["gt_event_id"] == change["gt_event_id"])
        change["live"] = ls
        for item in streams["tier2_confirmed"] + streams["rejected_or_pending"]:
            if ls["candidate_seq"] == item["seq"] and item.get("comparison_image"):
                image = comparison_file(original, item["comparison_image"]).resolve(strict=True)
                if not image.is_relative_to(original) or image.suffix.lower() != ".jpg":
                    raise ValueError(image)
                ls["comparison"] = "data:image/jpeg;base64," + base64.b64encode(image.read_bytes()).decode(
                    "ascii"
                )
    priority = v4["quality"]
    scope = f"全期 {frames:,} 帧"
    if rt.get("source_frames", frames) > frames:
        scope = f"处理 {frames:,} / {rt['source_frames']:,} 帧"
    summary = f"""<p class="muted">流式输出 {live_obj["pred_tracks"]} 条，召回 {live_obj["recall_overall"]:.1%}，对审定集精确率 {live_obj["precision_vs_gt"]:.1%}，严格变化候选 {live_chg["candidates_hit"]}/{live_chg["gt_changes_total"]}，模型确认 {live_chg["vlm_confirmed_hit"]}/{live_chg["gt_changes_total"]}。
    下方为轨迹合并和重放后的结果，另用 {replay["preparation_s"] + replay["review_queue_s"]:.1f} 秒。模型共确认 {chg["tier2_confirmed_total"]} 条，其中 {chg["vlm_confirmed_hit"]} 条匹配审定变化。
    <a href="/guide/v4-live.md" target="_blank" rel="noopener">流式验收明细</a></p>
    <p>当前可标注全部 {total} 条轨迹。优先复核子集 {priority["selected"]} 条，按独立匹配命中 {priority["matched"]}/{obj["gt_objects"]}。</p>"""
    if projection:
        summary += (f'<p class="muted">历史地图已按多视角证据归并 {len(projection["aliases"])} 个重复编号。'
                    '命中率沿用原审定集，同一实物的多个旧框可能重复计分。点选轨迹可查看对应关系。</p>')
    panel = V4_PANEL_HTML.format(
        total=total,
        scope=scope,
        reference_count=len(chg["gt_change_details"]),
        selected=priority["selected"],
        deferred=priority["deferred"],
        pager=V4_TRACK_PAGER,
    )
    from regression_panel import panel as regression_panel
    summary += regression_panel(run, V4_DIR, v4, assets)
    panel = panel.replace('<nav class="v4-review-nav"', summary + '<nav class="v4-review-nav"')

    def script_data(data):
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        )

    from history_physical import apply_history_map

    # Render only after consolidation has selected the final observation per period.
    history, start, end = read_history_map(html)
    # Sync 08-13 deduplicated events from history-v42 ledger into MAP.events & periodViews
    v42_ledger = HERE / "runs/history-v42/ledger.sqlite3"
    if v42_ledger.is_file():
        with sqlite3.connect(v42_ledger.as_uri() + "?mode=ro", uri=True) as ldb:
            merged_away = set()
            for eid, det in ldb.execute("SELECT event_id, details_json FROM events WHERE session_id='20260813_152548'"):
                for old_id in json.loads(det or "{}").get("merged_event_ids") or []:
                    if old_id != eid:
                        merged_away.add(str(old_id))
        if merged_away and isinstance(history.get("events"), list):
            history["events"] = [ev for ev in history["events"] if str(ev.get("id")) not in merged_away]
            for view in (history.get("session_views") or {}).values():
                if isinstance(view.get("event_ids"), list):
                    view["event_ids"] = [eid for eid in view["event_ids"] if str(eid) not in merged_away]
    if projection:
        apply_history_map(history, run, report=projection)
    assets.update(prepare_history_crops(history, run, inline_crops=args.preview))
    html = html[:start] + script_data(history) + html[end:]

    inject(
        "</body>",
        panel
        + "<script>window.__V4_DATA__="
        + script_data(v4)
        + ";window.__PLACE_HISTORY__="
        + script_data(mem)
        + ";</script>"
        + '<script id="v4-review-script">'
        + review_js
        + "</script>"
        + V4_SCRIPT.replace("/* INSTANCE_LAYER */", (HERE / "instance_layer.js").read_text())
        .replace("/* FRAME_CONTEXT */", (HERE / "frame_context.js").read_text())
        + "<script>"
        + (HERE / "memory_panel.js").read_text()
        + "</script></body>",
    )
    if rt.get("semantic_gate"):
        for label in ("实时识别", "巡检结果与人工复核", "复核内容", "实时闭环", "识别点", "#"):
            html = html.replace(f"v4 {label}", f"v4.1 {label}")
        html = html.replace('/guide/v4-report.md', '/guide/v41-report.md').replace('/guide/v4-live.md', '/guide/v41-live.md')
    target = run / ("preview_showcase.html" if args.preview else "latest_showcase.html")
    if not args.preview:
        if projection:
            staged = run / "history-physical.tmp"
            staged.write_text(json.dumps(projection, ensure_ascii=False, indent=2))
            staged.replace(run / "history-physical.json")
        for name, asset in assets.items():
            publish(asset, name)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(html, encoding="utf-8")
    os.replace(tmp, target)
    print(f"[publish] {target} · {len(assets)} images")
    if args.preview:
        return
    if comparison_page:
        publish(comparison_page, "physical-comparison.html")
    if diagram.is_file():
        publish(diagram,"v41-flow.png")
    if run != INSTANCES_DIR.resolve() and (INSTANCES_DIR / "latest_showcase.html").exists():
        publish(INSTANCES_DIR / "latest_showcase.html", "v41-instances-showcase.html")
    if run != ASSETS_DIR.resolve() and (ASSETS_DIR / "latest_showcase.html").exists():
        publish(ASSETS_DIR / "latest_showcase.html", "v41-assets-showcase.html")
    if run != VIEWS_DIR.resolve() and (VIEWS_DIR / "latest_showcase.html").exists():
        publish(VIEWS_DIR / "latest_showcase.html", "v41-views-showcase.html")
    if run != FURNITURE_DIR.resolve() and (FURNITURE_DIR / "latest_showcase.html").exists():
        publish(FURNITURE_DIR / "latest_showcase.html", "v41-furniture-showcase.html")
    publish(HERE / "web/qa.html", "qa.html")
    publish(HERE / "runs/full-0827-v3/latest_showcase.html", "v3-showcase.html")
    if run != V4_DIR.resolve():
        publish(V4_DIR / "latest_showcase.html", "v4-showcase.html")
    prefix = "v41" if rt.get("semantic_gate") else "v4"
    publish(run / "验收报告.md", f"{prefix}-report.md")
    publish(original / "验收报告.md", f"{prefix}-live.md")
    for name in (
        "全期地图-20260813_152548-gdino-sam2版.html",
        "全期地图-20260813-0827-两期版.html",
        "latest.html",
    ):
        publish(target, name)
    print("[publish] http://localhost:8766/guide/latest.html#areas")


if __name__ == "__main__":
    main()
