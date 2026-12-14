#!/usr/bin/env python3
"""Render browsable before/after RGB evidence and matching decisions."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
import os

from PIL import Image, ImageDraw

from memory_inputs import HERE, CLASS_ZH, project_path, read_json

LABELS = {
    "appeared": "新增", "replaced": "替换", "departed": "离开原位", "continued": "延续",
    "coverage_completion": "补全／待证新增", "review_appeared": "疑似新增",
    "pending_identity": "身份待核", "retained_unseen": "保持原状态",
    "group_location_continued": "同位置组 · 变化待核", "reactivated": "重新激活", "archived": "软归档",
}
REASONS = {
    "target_box_missing": "未获得可靠目标框",
    "fewer_than_two_clear_views": "未获得两个独立无遮挡视角",
    "occluded_or_invalid_depth": "前景遮挡或尺度深度无效",
    "no_clear_depth_window": "同视角轨迹或有用深度不足",
    "same_class_detected_at_location": "对照期重检到邻近同类物体",
    "one_clear_view": "只有一个清晰历史视角，需审核",
    "vlm_prior_target_without_redetection": "模型认为历史有目标，但同位置 3D 重检未命中",
    "source_images_confirmed": "双方原图复核通过",
    "vlm_could_not_confirm_empty": "视觉模型未能高置信确认空位",
    "fixed_facility_or_incomplete_patrol": "固定设施或本期巡检不完整",
    "compatible_fixed_facility": "允许类别门控内的固定设施延续",
    "fewer_than_two_views_in_one_session": "至少一期的组证据视角不足",
}


def relative_link(path, directory):
    return os.path.relpath(project_path(path), directory)


def image_panel(view, path):
    with Image.open(project_path(view["path"])) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    if view.get("box"):
        draw.rectangle(view["box"], outline="#ff6d22", width=6)
    if view.get("anchor_uv"):
        x, y = view["anchor_uv"]
        draw.line((x - 20, y, x + 20, y), fill="#00e7db", width=6)
        draw.line((x, y - 20, x, y + 20), fill="#00e7db", width=6)
    image.thumbnail((640, 400), Image.Resampling.LANCZOS)
    image.save(path, quality=86)


def panels(row, out, index):
    review = row.get("review", {})
    views = defaultdict(list)
    for view in review.get("views", []):
        if view not in views[view["session_id"]] and project_path(view["path"]).is_file():
            views[view["session_id"]].append(view)
    blocks = []
    for session_id, frames in sorted(views.items()):
        images = []
        for pos, view in enumerate(frames[:4]):
            name = f"rgb/{index:03d}_{session_id}_{pos}.jpg"
            image_panel(view, out / name)
            link = escape(relative_link(view["path"], out), quote=True)
            images.append(f'<figure><a href="{link}"><img loading="lazy" src="{name}" '
                          f'alt="{escape(session_id)} 第 {view["frame"]} 帧"/></a>'
                          f'<figcaption>原图第 {view["frame"]} 帧</figcaption></figure>')
        blocks.append(f"<section><h4>{escape(session_id)}</h4>{''.join(images)}</section>")
    return f"<div class=frame-grid>{''.join(blocks)}</div>" if blocks else ""


def card(row, out, index):
    review = row.get("review", {})
    cls = CLASS_ZH.get(row.get("class_name"), row.get("class_name", ""))
    label = LABELS.get(row["decision"], row["decision"])
    reasons = [review.get("summary_zh") or review.get("vlm", {}).get("summary_zh"), review.get("reason")]
    reasons = [str(REASONS.get(reason, reason)) for reason in reasons if reason]
    p = row.get("position_m")
    coords = f"<p>主坐标 XYZ {' / '.join(f'{v:.2f}' for v in p)} m</p>" if p else ""
    dist = row.get("match", {}).get("xy_m")
    distance = f"<p>匹配 XY 距离 {dist:.2f} m</p>" if dist is not None else ""
    evidence = panels(row, out, index)
    return (
        f'<article data-decision="{escape(row["decision"])}"><h3>{escape(label)} · {escape(cls)}'
        f'{"组" if row.get("group") else ""}</h3>'
        f'<p class="ids">{escape(row.get("old_entity_id") or "—")} → {escape(row.get("entity_id") or "—")}</p>'
        f'{coords}{distance}<p>{escape(" ".join(reasons))}</p>{evidence}</article>'
    )


def render(source, out):
    data = read_json(source)
    rows = data["decisions"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "rgb").mkdir(exist_ok=True)
    changes = [r for r in rows if r.get("event_id")]
    pending = [r for r in rows if not r.get("event_id") and r.get("class_name") in {"bus", "car"}
               and r.get("review", {}).get("views")]
    class_bridges = [r for r in rows if r.get("old_class_name") and r["class_name"] != r["old_class_name"]]
    group_review = [r for r in rows if r.get("group") and not r.get("event_id") and r.get("review", {}).get("views")]
    waiting = [r for r in rows if r.get("decision") == "review_appeared"]
    fillings = [r for r in rows if r.get("decision") == "coverage_completion"]
    sections = [("入库的跨期事件", changes), ("疑似新增 · 待审核", waiting),
                ("覆盖补全及未确认新增", fillings), ("车辆与大巴抽检", pending),
                ("允许的跨类别候选", class_bridges), ("密集组抽检", group_review)]
    idx = 0
    html = []
    for title, cases in sections:
        if not cases:
            continue
        html.append(f"<h2>{title}（{len(cases)}）</h2>")
        for row in cases:
            idx += 1
            html.append(card(row, out, idx))
    counts = Counter(r["decision"] for r in rows)
    summary = " · ".join(f"{LABELS.get(k, k)} {v}" for k, v in sorted(counts.items()))
    link = escape(relative_link(source, out), quote=True)
    (out / "index.html").write_text(f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>园区跨期变化证据审计</title>
<style>
:root {{color-scheme:light; font-family:system-ui,sans-serif; color:#172836; background:#eef3f5}}
body {{margin:0 auto; padding:24px; max-width:1220px}}
a {{color:#00646d}}
article {{background:white; border:1px solid #d3e0e4; border-radius:10px; margin:14px 0; padding:18px}}
h3,p,h4 {{margin:7px 0}}
.ids {{font-family:monospace; overflow-wrap:anywhere; color:#355465}}
.frame-grid {{display:grid; gap:12px; grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr))}}
figure {{margin:8px 0}}
img {{width:100%; height:auto; display:block; background:#edf5f5}}
figcaption {{padding:4px 0; color:#355465}}
</style>
<body>
<h1>园区跨期变化证据审计</h1>
<p>截至 {escape(data["session_id"])} · {escape(summary)}</p>
<p>每个对照期单独列出。橙框是物体证据，青色十字是按配准坐标投影的参考位置。点击缩略图打开原图。</p>
<p><a href="{link}">全部候选、匹配分数、模型回传及证据的 JSON</a></p>
{''.join(html)}
</body></html>
""", encoding="utf-8")
    print(f"{len(changes)} change cards and {idx} total cards at {out / 'index.html'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_json", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "audit" / "gallery")
    args = parser.parse_args()
    render(args.audit_json.resolve(), args.out.resolve())


if __name__ == "__main__":
    main()
