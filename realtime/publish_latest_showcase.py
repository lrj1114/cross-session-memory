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
from pathlib import Path
from uuid import uuid4

import cv2
from evaluate_realtime import load_gt_phase2_objects, match_objects
from retrieval import DEFAULT_DB, Memory
from v4_review_payload import build_review_payload
from workspace_paths import CROSS_SESSION, HERE, PROJECT

CLASS_ZH = {
    "barrier": "围挡/路障",
    "bench": "园区长椅",
    "bicycle": "自行车",
    "building": "建筑/墙体",
    "bus": "大巴",
    "car": "汽车",
    "cart": "手推车",
    "drain_grate": "排水格栅/井盖",
    "electrical_box": "配电箱",
    "fire_cabinet": "消防柜/灭火器",
    "furniture": "家具",
    "lamp_post": "路灯柱",
    "pillar": "柱子/立柱",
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
P2_DATASET = PROJECT / "daaam-runtime/multi-session-20261031/datasets/20260827_151638"
REVIEWED_DB = HERE / "backup/master_memory-reviewed.sqlite3"


def make_crop_jpeg(frame_idx: int, box: list[int]) -> bytes:
    img_path = P2_DATASET / "rgb" / f"{frame_idx:06d}.png"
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

    with ThreadPoolExecutor(max_workers=6) as pool:
        crops = list(pool.map(lambda t: make_crop_jpeg(int(t["best_frame"]), t["best_box"]), tracks))

    crop_assets = {}
    crop_dir = run / "track-crops"
    if not inline_crops:
        crop_dir.mkdir(exist_ok=True)
    v4_tracks = []
    for t, crop in zip(tracks, crops, strict=True):
        m = matched_by_pred.get(t["track_id"])
        crop_url = ""
        if crop and inline_crops:
            crop_url = "data:image/jpeg;base64," + base64.b64encode(crop).decode("ascii")
        elif crop:
            digest = hashlib.sha256(crop).hexdigest()[:20]
            name = f"track-v4-{t['track_id']}-{digest}.jpg"
            asset = crop_dir / name
            if not asset.is_file():
                tmp = crop_dir / (".new-" + uuid4().hex)
                tmp.write_bytes(crop)
                os.replace(tmp, asset)
            crop_assets[name] = asset
            crop_url = "/guide/" + name
        rule = quality[t["track_id"]]
        cls_en = t["class_name"]
        v4_tracks.append(
            {
                "track_id": t["track_id"],
                "parts": t.get("merged_track_ids", [t["track_id"]]),
                "association": t.get("association", {}).get("action"),
                "autolink": t.get("matched_entity_id"),
                "original_class": t.get("original_class_name"),
                "class_name": cls_en,
                "class_zh": CLASS_ZH.get(cls_en, cls_en),
                "mobility": t["mobility"],
                "num_obs": t["num_obs"],
                "first_frame": t["first_frame"],
                "last_frame": t["last_frame"],
                "best_frame": t["best_frame"],
                "position_m": t["position_m"],
                "dimensions_m": t["dimensions_m"],
                "sources": t["sources"],
                "matched_gt": m is not None,
                "gt_match": m,
                "full_match": m,
                "selected_match": selected_matches.get(t["track_id"]),
                "quality": rule["quality_status"],
                "why": rule["quality_reason"],
                "crop": crop_url,
            }
        )
    # Sort matched first, then by num_obs descending
    v4_tracks.sort(key=lambda x: (0 if x["matched_gt"] else 1, -x["num_obs"]))

    return {
        "quality": summary,
        "reloc": eval_data["relocalization"],
        "runtime": eval_data["runtime"],
        "fps": eval_data["realtime_fps"],
        "obj": {k: v for k, v in eval_data["object_detection"].items() if k != "per_class"},
        "per_class": eval_data["object_detection"]["per_class"],
        "changes": eval_data["change_detection"],
        "tracks": v4_tracks,
    }, crop_assets


V4_CSS = """
<style id="v4-showcase-style">
.v4-banner{margin:10px 16px 0;padding:12px 16px;background:linear-gradient(135deg,#0f3b47,#17596a);color:#fff;border-radius:10px;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;box-shadow:0 4px 14px rgba(15,59,71,.16)}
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
"""

V4_SCRIPT = r"""
<script id="v4-showcase-script">
(function(){
  const V4 = window.__V4_DATA__;
  if (!V4) return;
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

  function showV4Sidebar(t, isHover) {
    if (!t) return;
    const g = id => document.getElementById(id);
    if (g('event-compare-photos')) g('event-compare-photos').classList.add('hidden');
    if (g('focus-preview')) g('focus-preview').classList.add('hidden');
    if (g('merge-history-box')) g('merge-history-box').classList.add('hidden');
    if (g('source-evidence-fig')) g('source-evidence-fig').classList.remove('hidden');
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
      g('object-category').textContent = t.matched_gt
        ? `命中 08-27 真值 · ${t.gt_match.gt_class_zh || t.gt_match.gt_class}（距离 ${t.gt_match.dist_m} m）`
        : '未匹配 08-27 人工审定真值';
    }
    const sb = g('source-badges');
    if (sb) {
      sb.replaceChildren();
      const b1 = document.createElement('span');
      b1.className = 'badge ' + (t.matched_gt ? 'badge-fg' : 'badge-warn');
      b1.textContent = t.matched_gt ? '🟢 命中真值' : '🟠 未匹配真值';
      const b2 = document.createElement('span');
      b2.className = 'badge';
      b2.textContent = t.mobility === 'immovable' ? '🔒 不可移动' : '🚚 可移动';
      sb.append(b1, b2);
    }
    for(const id of ['event-compare-photos','focus-preview','merge-history-box','evidence-note']) g(id)?.classList.add('hidden');
    g('source-evidence-fig')?.classList.remove('hidden');
    if (g('source-caption')) g('source-caption').textContent='最佳观测帧 '+t.best_frame;
    if (g('entity-history')) g('entity-history').replaceChildren();
    if (g('source-image')) {
      g('source-image').src = t.crop || '';
      g('source-image').onclick = () => {
        if (typeof openSingleModal === 'function' && t.crop) {
          openSingleModal(`#${t.track_id} ${t.class_name}（最佳帧 #${t.best_frame}）`, t.crop);
        }
      };
    }
    if (g('description-zh-label')) {
      g('description-zh-label').classList.remove('hidden');
      g('description-zh-label').textContent = t.gt_match?.gt_desc_zh ? '关联真值中文描述（审定库）' : 'v4 实时闭环轨迹详情';
    }
    if (g('description-en-label')) g('description-en-label').classList.add('hidden');
    if (g('description-zh')) {
      const pos = t.position_m.map(v => v.toFixed(2)).join(', ');
      const dim = (t.dimensions_m || []).map(v => v.toFixed(2)).join(' × ');
      const info = `3D 坐标: (${pos}) m · 尺寸: ${dim} m · 来源: ${(t.sources || []).join('+')}`;
      g('description-zh').textContent = t.gt_match?.gt_desc_zh ? `${t.gt_match.gt_desc_zh}\n${info}` : `${info}（实时闭集检测仅输出类别与 3D 位置，未跑 DAM 离线描述）`;
    }
    if (g('description')) g('description').textContent = '';
    if (g('review-note')) {
      if (t.matched_gt) {
        g('review-note').classList.remove('hidden');
        g('review-note').textContent = `匹配真值实体: ${t.gt_match.gt_entity_id}（XY 误差 ${t.gt_match.dist_m} m）`;
      } else {
        g('review-note').classList.add('hidden');
      }
    }
    if (g('observation')) {
      g('observation').textContent = `观测 ${t.num_obs} 帧 · 帧段 f${t.first_frame} ~ f${t.last_frame}（最佳帧 f${t.best_frame}）`;
    }
    if (g('entity-history')) g('entity-history').textContent = '来源轨迹 #'+t.parts.join('、#')+' · 自动对账 '+(t.association||'无')+' · 关联 ID '+(t.autolink||'未绑定');
    if (g('native-details')) g('native-details').classList.add('hidden');
  }

  // Populate class dropdown
  const clsSel = document.getElementById('v4-filter-cls');
  const clsCounts = {};
  const clsZhMap = {};
  for (const t of V4.tracks) {
    clsCounts[t.class_name] = (clsCounts[t.class_name] || 0) + 1;
    clsZhMap[t.class_name] = t.class_zh || t.class_name;
  }
  Object.entries(clsCounts).sort((a,b) => b[1]-a[1]).forEach(([c, n]) => {
    const o = document.createElement('option');
    o.value = c;
    o.textContent = `${clsZhMap[c]} (${c}) (${n})`;
    clsSel.appendChild(o);
  });

  // Render 4 audited changes status
  const chgTypeZh = {appeared: '新增出现', replaced: '位置更换', departed: '移除离开'};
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
      id: `audit:${c.gt_event_id}`,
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
        const hay = `${t.parts.join(" ")} ${t.autolink||""} ${t.track_id} ${t.class_name} ${t.class_zh || ''} ${t.gt_match?.gt_entity_id || ''} ${t.gt_match?.gt_desc_zh || ''}`.toLowerCase();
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
    if (!filtered.includes(window.selectedV4Track)) window.selectedV4Track = null;
    window.hoveredV4Track = null;
    if (resetPage) trackPage = 0;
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
      const badge = t.matched_gt
        ? `<span class="v4-badge hit">命中真值 (${t.gt_match.dist_m}m)</span>`
        : `<span class="v4-badge miss">未匹配真值</span>`;
      const mobBadge = `<span style="display:inline-block;padding:1px 6px;border-radius:4px;background:${t.mobility === 'immovable' ? '#f1f5f9' : '#fef3c7'};color:${t.mobility === 'immovable' ? '#475569' : '#92400e'};font-size:11px;font-weight:700">${t.mobility === 'immovable' ? '🔒 不可移动' : '🚚 可移动'}</span>`;
      const imgHtml = t.crop ? `<button type="button" class="v4-track-zoom" aria-haspopup="dialog">
        <img src="${t.crop}" loading="${idx < 12 ? 'eager' : 'lazy'}" alt="${t.class_zh || t.class_name}">
        <span class="v4-track-zoom-label">放大查看</span>
      </button>` : '';
      card.innerHTML = `${imgHtml}<div class="v4-card-body">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:3px;gap:4px;flex-wrap:wrap">
          <span><span style="display:inline-block;padding:1px 6px;border-radius:4px;background:#e6f0f3;color:#0f3b47;font-weight:700;font-size:11px;margin-right:4px">序号 ${seqNo}/${visibleTracks.length}</span><b>#${t.track_id} ${t.class_zh || t.class_name}</b> <span style="color:#64748b;font-size:11px">(${t.class_name})</span></span>
        </div>
        <div style="display:flex;gap:4px;flex-wrap:wrap;margin-bottom:4px">${badge}${mobBadge}</div>
        <div style="color:#135a58">${t.parts.length>1?'合并自 #'+t.parts.join('、#'):'单条轨迹'}${t.original_class&&t.original_class!==t.class_name?' · 由 '+t.original_class+' 复核改类':''}</div>
        <div style="font-size:12px">${t.quality==='selected'?'优先复核':'保留待查'} · ${t.why}</div>
        <div>观测 ${t.num_obs} 帧 (f${t.first_frame}~f${t.last_frame}) · ${(t.sources||[]).join('+')}</div>
        <div style="color:#5b737d;margin-bottom:8px">坐标: (${t.position_m[0].toFixed(2)}, ${t.position_m[1].toFixed(2)}, ${t.position_m[2].toFixed(2)})</div>
      </div>`;
      const originalFrame = {
        url: `/frame?session=${encodeURIComponent(V4.review.track_session)}&index=${t.best_frame}`,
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
        window.selectedV4Track = t;
        grid.querySelector('.v4-card.active')?.classList.remove('active');
        card.classList.add('active');
        document.getElementById('layer-v4').checked = true;
        showV4Sidebar(t, false);
        show2D();
        const [x,y]=rotateWorld(t.position_m);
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
  document.getElementById('layer-v4').onchange = () => { if (typeof scheduleFlat === 'function') scheduleFlat(); };

  // Hook into tab buttons for v4 tab
  const v4Btn = document.getElementById('v4-tab');
  const v4Panel = document.getElementById('v4-panel');
  function refreshTrackFilter() {
    if (!v4Panel.classList.contains('hidden') && document.getElementById('v4-filter-review').value !== 'all') {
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
  const jump = document.getElementById('v4-jump');
  jump.onclick=()=>v4Panel.scrollIntoView({block:'start'});
  const periodBar = document.querySelector('.period-toolbar');
  document.querySelectorAll('[data-tab]').forEach(btn => {
    btn.addEventListener('click', () => {
      const isV4 = btn.dataset.tab === 'v4';
      jump.classList.toggle('hidden', !isV4);
      v4Panel.classList.toggle('hidden', !isV4);
      if (periodBar) periodBar.classList.toggle('hidden', isV4);
      document.getElementById('layer-v4').checked = isV4;
      if (isV4) {
        document.querySelectorAll('[data-tab]').forEach(b => b.classList.toggle('active', b === v4Btn));
        show2D();
        filterV4Tracks(false);
        if (window.selectedV4Track) showV4Sidebar(window.selectedV4Track, false);
        else {
          const intro = document.getElementById('intro');
          const sel = document.getElementById('selection');
          if (intro) intro.classList.remove('hidden');
          if (sel) sel.classList.add('hidden');
        }
      }
      if (typeof scheduleFlat === 'function') scheduleFlat();
    });
  });
  // Ensure initial state matches active tab (objects by default)
  const initIsV4 = v4Btn && v4Btn.classList.contains('active');
  if (periodBar) periodBar.classList.toggle('hidden', initIsV4);
  document.getElementById('layer-v4').checked = !!initIsV4;

  // Draw v4 detections on 2D map canvas
  if (typeof drawFlat === 'function') {
    const origDrawFlat = drawFlat;
    window.drawFlat = function() {
      origDrawFlat();
      const cb = document.getElementById('layer-v4');
      if (!cb || !cb.checked || typeof use3D !== 'undefined' && use3D) return;
      const c = canvas.getContext('2d');
      c.save();
      c.beginPath();
      c.rect(viewport.left, viewport.top, viewport.right - viewport.left, viewport.bottom - viewport.top);
      c.clip();
      for (const t of visibleTracks) {
        const isSel = window.selectedV4Track && window.selectedV4Track.track_id === t.track_id;
        const isHov = !isSel && window.hoveredV4Track && window.hoveredV4Track.track_id === t.track_id;
        if (isSel || isHov) continue;
        const [x, y] = projection2D(t.position_m);
        if (x < viewport.left || x > viewport.right || y < viewport.top || y > viewport.bottom) continue;
        c.beginPath();
        const r = t.matched_gt ? 4.5 : 3.2;
        c.arc(x, y, r, 0, Math.PI * 2);
        c.fillStyle = t.matched_gt ? '#16a34a' : '#f97316';
        c.fill();
        if (t.matched_gt) {
          c.lineWidth = 1.0;
          c.strokeStyle = '#0f3b47';
          c.stroke();
        }
      }
      if (window.hoveredV4Track && (!window.selectedV4Track || window.hoveredV4Track.track_id !== window.selectedV4Track.track_id)) {
        const t = window.hoveredV4Track;
        const [x, y] = projection2D(t.position_m);
        c.beginPath();
        c.arc(x, y, 7.0, 0, Math.PI * 2);
        c.fillStyle = t.matched_gt ? '#16a34a' : '#f97316';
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
      if (window.selectedV4Track) {
        const t = window.selectedV4Track;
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
        const lbl = `v4 #${t.track_id} ${t.class_name}${t.matched_gt ? ' ✓' : ''}`;
        c.font = 'bold 13px system-ui,sans-serif';
        const w = c.measureText(lbl).width + 12;
        c.fillStyle = bg;
        c.fillRect(x - w/2, y - 30, w, 20);
        c.fillStyle = '#ffe082';
        c.fillText(lbl, x - w/2 + 6, y - 16);
      };
      if (window.selectedV4Track) drawV4Label(window.selectedV4Track, '#0f3b47');
      if (window.hoveredV4Track && (!window.selectedV4Track || window.hoveredV4Track.track_id !== window.selectedV4Track.track_id)) {
        drawV4Label(window.hoveredV4Track, '#0e7490');
      }
      c.restore();
    };
  }

  // Hover & click interaction on 2D map canvas for v4 nodes
  if (typeof canvas !== 'undefined' && typeof nearest === 'function' && typeof canvasPoint === 'function') {
    let v4HoverRaf = 0;
    canvas.addEventListener('mousemove', event => {
      cancelAnimationFrame(v4HoverRaf);
      v4HoverRaf = requestAnimationFrame(() => {
        const cb = document.getElementById('layer-v4');
        if (!cb || !cb.checked || (typeof use3D !== 'undefined' && use3D) || (typeof pan !== 'undefined' && pan) || !canvas.matches(':hover')) return;
        if (typeof mode !== 'undefined' && mode !== 'v4') return;
        const pt = canvasPoint(event);
        const hit = nearest(visibleTracks, pt, t => t.position_m, 14);
        canvas.style.cursor = hit ? 'pointer' : 'grab';
        if (hit !== window.hoveredV4Track) {
          window.hoveredV4Track = hit;
          if (typeof scheduleFlat === 'function') scheduleFlat();
          if (hit) showV4Sidebar(hit, true);
          else if (window.selectedV4Track) showV4Sidebar(window.selectedV4Track, false);
        }
      });
    });
    canvas.addEventListener('mouseleave', () => {
      cancelAnimationFrame(v4HoverRaf);
      if (window.hoveredV4Track) {
        window.hoveredV4Track = null;
        if (typeof scheduleFlat === 'function') scheduleFlat();
        if (typeof mode !== 'undefined' && mode === 'v4' && window.selectedV4Track) {
          showV4Sidebar(window.selectedV4Track, false);
        }
      }
    });
    const origCanvasClick = canvas.onclick;
    canvas.onclick = event => {
      if (typeof suppressClick !== 'undefined' && suppressClick) return;
      const cb = document.getElementById('layer-v4');
      if (cb && cb.checked && (typeof mode === 'undefined' || mode === 'v4')) {
        const pt = canvasPoint(event);
        if (pt[0] >= viewport.left && pt[0] <= viewport.right && pt[1] >= viewport.top && pt[1] <= viewport.bottom) {
          const hit = nearest(visibleTracks, pt, t => t.position_m, 14);
          if (hit) {
            window.selectedV4Track = hit;
            showV4Sidebar(hit, false);
            const hitPage = Math.floor(visibleTracks.indexOf(hit) / tracksPerPage);
            if (hitPage === trackPage) {
              grid.querySelector('.v4-card.active')?.classList.remove('active');
              grid.querySelector(`[data-track-id="${hit.track_id}"]`)?.classList.add('active');
            } else {
              trackPage = hitPage;
              renderV4Page();
            }
            if (typeof scheduleFlat === 'function') scheduleFlat();
            return;
          }
        }
      }
      if (typeof origCanvasClick === 'function') origCanvasClick(event);
    };
  }
})();
</script>
"""


def memory_payload(path, run):
    assets = {}
    data = []
    with Memory(path) as mem:
        if (
            hashlib.sha256(REVIEWED_DB.read_bytes()).hexdigest()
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


def link(asset, name):
    dst = GUIDE_DIR / name
    if dst.is_symlink() and dst.resolve() == asset.resolve():
        return
    if dst.is_file() and not dst.is_symlink():
        backup = GUIDE_DIR / "backup-pre-v4"
        backup.mkdir(exist_ok=True)
        if not (backup / name).exists():
            shutil.copy2(dst, backup / name)
    new = GUIDE_DIR / (".new-" + uuid4().hex)
    new.symlink_to(os.path.relpath(asset, GUIDE_DIR))
    os.replace(new, dst)


def capacity_summary(db):
    """Only show benchmark figures measured with the exact published index."""
    report = HERE / "runs/benchmark-30-v4.json"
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
    parser.add_argument("--run-dir", type=Path, default=V4_DIR)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--preview", action="store_true", help="Build only, leave public URLs unchanged")
    args = parser.parse_args()
    run = args.run_dir.resolve()
    if run == (HERE / "runs/full-0827-v3").resolve():
        raise ValueError("Do not overwrite v3")
    fingerprint = hashlib.sha256()
    for file in ("poses.ndjson", "alerts.json", "tracks.json"):
        fingerprint.update((run / file).read_bytes())
    with Memory(args.db) as m:
        row = m.db.execute(
            "SELECT value FROM metadata WHERE key=?", ("run_sha256:" + P2_DATASET.name,)
        ).fetchone()
        if not row or row[0] != fingerprint.hexdigest():
            raise ValueError("Mismatched run and retrieval snapshot")
    v4, crop_assets = build_v4_payload(run, inline_crops=args.preview)
    mem, assets = memory_payload(args.db, v4)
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
                image = (PROJECT / alert["comparison_image"]).resolve(strict=True)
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
    html = BASE_HTML.read_text(encoding="utf-8").replace("http://localhost:8766/guide/", "/guide/")

    def inject(needle, replacement):
        nonlocal html
        if html.count(needle) != 1:
            raise ValueError(f"Legacy template changed: {needle}")
        html = html.replace(needle, replacement, 1)

    title = "园区 4D 记忆巡检 · 08-13 / 08-27"
    html = html.replace(title, "园区 4D 记忆巡检 · v4 · 08-13 / 08-27")
    review_css = (HERE / "v4_review_panel.css").read_text(encoding="utf-8")
    review_js = (HERE / "v4_review_panel.js").read_text(encoding="utf-8")
    inject("</head>", V4_CSS + '<style id="v4-review-style">' + review_css + "</style></head>")
    inject('<div class="tabs">', banner + '<div class="tabs">')
    event = '<button id="event-tab" data-tab="events">📅 事件记忆巡检</button>'
    inject(
        event,
        event
        + f"""
  <button id="memory-tab" data-tab="memory">地点与问答（{len(mem)}）</button>
  <button id="v4-tab" data-tab="v4">v4 实时识别巡检（{total}）</button>
  <button id="v4-jump" type="button" class="hidden">查看物体、变化与事件 ↓</button>""",
    )
    inject(
        '<div class="period-toolbar">',
        (HERE / "memory_panel.html").read_text() + capacity_summary(args.db) + '<div class="period-toolbar">',
    )
    marker = '<label><input type="checkbox" id="layer-objects">'
    inject(
        marker,
        f'<label><input type="checkbox" id="layer-v4"> v4 识别点（{total} · 绿为匹配，橙为未匹配）</label>'
        + marker,
    )
    inject(
        "quality:['基准底图核对'",
        """memory:['地点与问答','按地点回溯两次录制。'],
        v4:['v4 实时识别巡检','下方查看轨迹及双图证据。前端吞吐含读盘及回填，跨期对账与模型复核在轨迹完成后重放。变化须符合类别、变化类型，换车还须匹配原实体。'],
        quality:['基准底图核对'""",
    )
    # Put streaming and finalized measurements on separate rows.
    replay = json.loads((run / "replay.json").read_text())
    original = Path(replay["source"]).resolve()
    review, review_assets = build_review_payload(run, original, REVIEWED_DB, PROJECT, CLASS_ZH)
    v4["review"] = {
        **review,
        "track_scope": hashlib.sha256((run / "tracks.json").read_bytes()).hexdigest()[:16],
        "track_session": P2_DATASET.name,
    }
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
                image = (PROJECT / item["comparison_image"]).resolve(strict=True)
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
    panel = V4_PANEL_HTML.format(
        total=total,
        scope=scope,
        reference_count=len(chg["gt_change_details"]),
        selected=priority["selected"],
        deferred=priority["deferred"],
        pager=V4_TRACK_PAGER,
    )
    panel = panel.replace('<nav class="v4-review-nav"', summary + '<nav class="v4-review-nav"')

    def script_data(data):
        return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
            "<", r"\u003c"
        )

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
        + V4_SCRIPT
        + "<script>"
        + (HERE / "memory_panel.js").read_text()
        + "</script></body>",
    )
    target = run / ("preview_showcase.html" if args.preview else "latest_showcase.html")
    if not args.preview:
        for name, asset in assets.items():
            link(asset, name)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(html, encoding="utf-8")
    os.replace(tmp, target)
    print(f"[publish] {target} · {len(assets)} images")
    if args.preview:
        return
    link(HERE / "runs/full-0827-v3/latest_showcase.html", "v3-showcase.html")
    link(run / "验收报告.md", "v4-report.md")
    link(original / "验收报告.md", "v4-live.md")
    for name in (
        "全期地图-20260813_152548-gdino-sam2版.html",
        "全期地图-20260813-0827-两期版.html",
        "latest.html",
    ):
        link(target, name)
    print("[publish] http://localhost:8766/guide/latest.html#memory")


if __name__ == "__main__":
    main()
