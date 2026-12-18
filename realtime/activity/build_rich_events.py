#!/usr/bin/env python3
"""Cluster human & dynamic-object events into rich structured episodes with 3D object interaction and Qwen2.5-VL-7B descriptions."""
from __future__ import annotations

import base64
import io
import json
import math
import re
import sqlite3
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from workspace_paths import CROSS_SESSION, PROJECT
from .object_quality import filter_human_event_boxes

HERE = CROSS_SESSION.parent
DATASET_1280 = PROJECT / "new-system/261130/dataset-1280x720"
HUMANS_LOG = HERE / "phase1-gdino-sam2-v2-9940/map/humans-detected.jsonl"
EPISODES_NDJSON = HERE / "verification/phase1-gdino-sam2/episodes.ndjson"
MEMORY_DB = HERE / "verification/phase1-gdino-sam2/memory.sqlite3"
OUT_JSON = HERE / "verification/phase1-gdino-sam2/rich-events.json"

VLM_URL = "http://127.0.0.1:8799/v1/chat/completions"

CLASS_ZH = {
    "bench": "园区长椅",
    "fire_cabinet": "银色金属灭火器箱",
    "fire_hydrant": "消火栓",
    "fire_extinguisher": "灭火器",
    "emergency_sign": "消防/应急标识",
    "electrical_box": "配电/金属柜箱",
    "drain_grate": "井盖/格栅",
    "traffic_cone": "路锥",
    "temporary_sign": "临时标牌",
    "sign": "标牌/警示牌",
    "barrier": "隔离围挡/立柱",
    "trash_can": "垃圾桶",
    "car": "汽车",
    "bus": "大巴/客车",
    "cart": "手推车/小车",
    "bicycle": "自行车",
    "motorcycle": "电动车/摩托",
    "chair": "椅子",
    "desk": "办公桌",
    "unclassified": "未分类物体",
}


def img_to_b64(im: Image.Image, maxsize=(768, 432), quality=82) -> str:
    img = im.convert("RGB").copy()
    img.thumbnail(maxsize, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def call_vlm_json(im: Image.Image, prompt: str, timeout: int = 45) -> dict:
    b64 = img_to_b64(im)
    payload = {
        "model": "qwen2.5-vl-7b",
        "temperature": 0.1,
        "max_tokens": 220,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        ],
    }
    req = urllib.request.Request(
        VLM_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"].strip()
    m = re.search(r"\{.*\}", content, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            pass
    return {"raw": content}


def load_live_objects(db_path: Path) -> list[dict]:
    """Load live object entities (position_m + class + native_id) from memory.sqlite3."""
    conn = sqlite3.connect(str(db_path))
    state_rows = conn.execute(
        "SELECT subject, payload FROM memory_records WHERE kind='state' ORDER BY committed ASC, rowid ASC"
    ).fetchall()
    meta_rows = conn.execute("SELECT payload FROM memory_records WHERE kind='meta'").fetchall()
    conn.close()
    metas = {}
    for (p,) in meta_rows:
        d = json.loads(p)
        if d.get("subject"):
            metas[d["subject"]] = d
    latest_states = {}
    for subj, p in state_rows:
        latest_states[subj] = json.loads(p)
    objs = []
    for subj, st in latest_states.items():
        if not subj or st.get("status") == "merged_duplicate":
            continue
        mt = metas.get(subj) or {}
        if mt.get("lifecycle") == "retired":
            continue
        pos = st.get("position_m") or st.get("position")
        if not pos or len(pos) < 2:
            continue
        cls = str(st.get("class_name") or "unclassified")
        m_id = re.search(r":dsg:(\d+)$", subj)
        short_id = m_id.group(1)[-6:] if m_id else subj[-6:]
        vi = st.get("valid_interval") or [None, None]
        t_first = float(vi[0]) if vi[0] is not None else None
        t_last = float(vi[1]) if vi[1] is not None else t_first
        objs.append({
            "entity_id": subj,
            "short_id": short_id,
            "class_name": cls,
            "name_zh": CLASS_ZH.get(cls, cls),
            "mobility": str(st.get("mobility") or "movable"),
            "position": [float(pos[0]), float(pos[1]), float(pos[2]) if len(pos) > 2 else 0.0],
            "t_first": t_first,
            "t_last": t_last,
        })
    return objs


def find_nearby_objects(
    pos_xyz: list[float],
    objs: list[dict],
    *,
    ev_t0: float | None = None,
    ev_t1: float | None = None,
    max_dist_m: float = 5.5,
    limit: int = 3,
) -> list[dict]:
    px, py = float(pos_xyz[0]), float(pos_xyz[1])
    hits = []
    for o in objs:
        # Movable objects must temporally overlap the event (+/- 25s) so a cart seen 8 min later is never linked!
        if o["mobility"] != "immovable" and ev_t0 is not None and o.get("t_first") is not None:
            e1 = ev_t1 if ev_t1 is not None else ev_t0
            o0 = o["t_first"]
            o1 = o["t_last"] if o.get("t_last") is not None else o0
            if (e1 + 25.0) < o0 or (o1 + 25.0) < ev_t0:
                continue
        d = math.hypot(o["position"][0] - px, o["position"][1] - py)
        # Allow slightly wider radius for large vehicles
        thresh = max_dist_m + (1.5 if o["class_name"] in {"car", "bus"} else 0.0)
        if d <= thresh:
            hits.append({
                "entity_id": o["entity_id"],
                "short_id": o["short_id"],
                "class_name": o["class_name"],
                "name_zh": o["name_zh"],
                "mobility": o["mobility"],
                "distance_m": round(d, 2),
                "position": [round(v, 2) for v in o["position"]],
            })
    # Prefer meaningful classified objects over unclassified
    hits.sort(key=lambda x: (1 if x["class_name"] == "unclassified" else 0, x["distance_m"]))
    return hits[:limit]


def project_box_to_world(frame_idx: int, box_xyxy: list[float], K: np.ndarray, pose: np.ndarray) -> list[float]:
    dp = DATASET_1280 / "depth" / f"{frame_idx:06d}.npy"
    cam_pos = pose[:3, 3].astype(float)
    if not dp.is_file():
        return [round(float(v), 2) for v in cam_pos]
    try:
        depth = np.load(dp)
        x0, y0, x1, y1 = [int(round(v)) for v in box_xyxy]
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(depth.shape[1], x1), min(depth.shape[0], y1)
        # Inner torso patch (middle 50% of box) avoids background bleed
        mx0 = x0 + (x1 - x0) // 4
        mx1 = x1 - (x1 - x0) // 4
        my0 = y0 + (y1 - y0) // 4
        my1 = y1 - (y1 - y0) // 4
        patch = depth[my0:max(my0 + 1, my1), mx0:max(mx0 + 1, mx1)]
        valid = patch[np.isfinite(patch) & (patch > 0.5) & (patch < 15.0)]
        if valid.size < 10:
            return [round(float(v), 2) for v in cam_pos]
        z = float(np.percentile(valid, 35))
        u = 0.5 * (x0 + x1)
        v = 0.5 * (y0 + y1)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        p_cam = np.array([(u - cx) * z / fx, (v - cy) * z / fy, z, 1.0], dtype=float)
        p_world = pose @ p_cam
        return [round(float(p_world[0]), 2), round(float(p_world[1]), 2), round(float(p_world[2]), 2)]
    except Exception:
        return [round(float(v), 2) for v in cam_pos]


def main() -> None:
    t0 = time.monotonic()
    timestamps = json.loads((DATASET_1280 / "timestamps.json").read_text(encoding="utf-8"))
    poses = np.loadtxt(DATASET_1280 / "pose/poses.txt").reshape(-1, 4, 4)
    cam_info = json.loads((DATASET_1280 / "camera_info.json").read_text(encoding="utf-8"))
    K = np.array(cam_info["intrinsics"], dtype=float)
    live_objs = load_live_objects(MEMORY_DB)
    print(f"Loaded {len(live_objs)} live objects for 3D spatial interaction matching.", flush=True)

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    rich_events = []
    idx = 0

    # 1. Dynamic object motion episodes from episodes.ndjson
    if EPISODES_NDJSON.is_file():
        for line in EPISODES_NDJSON.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            traj = ep.get("trajectory") or []
            if not traj:
                continue
            f_start = int(traj[0].get("frame_index", 0))
            f_end = int(traj[-1].get("frame_index", f_start))
            p_start = [round(float(v), 2) for v in (traj[0].get("position_m") or [0.0, 0.0, 0.0])[:3]]
            p_end = [round(float(v), 2) for v in (traj[-1].get("position_m") or p_start)[:3]]
            t_start = float(traj[0].get("timestamp") or 0.0)
            t_end = float(traj[-1].get("timestamp") or t_start)
            dur_s = round(max(0.0, t_end - t_start), 1)
            disp_m = round(math.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1]), 2)
            native_id = str(ep.get("native_node_id") or "")

            # Lookup entity class from live_objs or sqlite; human-pushed objects (cart/bicycle)
            # belong to human_object_interaction, while dynamic_object_motion is reserved for
            # self-propelled vehicles (bus/car/truck).
            cls_name = "cart"
            for o in live_objs:
                if native_id and native_id in str(o.get("entity_id") or ""):
                    cls_name = str(o.get("class_name") or "cart")
                    break
            cls_zh = CLASS_ZH.get(cls_name, cls_name)
            is_human_driven = cls_name in {"cart", "bicycle", "suitcase"}
            ev_type = "human_object_interaction" if is_human_driven else "dynamic_object_motion"
            nearby = find_nearby_objects(p_start, live_objs, ev_t0=t_start, ev_t1=t_end, max_dist_m=6.0, limit=3)

            rgb_s = DATASET_1280 / "rgb" / f"{f_start:06d}.png"
            rgb_e = DATASET_1280 / "rgb" / f"{f_end:06d}.png"
            summary_zh = f"园区工作人员推着蓝色手推车在 {dur_s} 秒内沿道路行进约 {disp_m} 米（共 {len(traj)} 个轨迹点）。" if is_human_driven else f"一辆{cls_zh}在 {dur_s} 秒内沿园区道路移动了 {disp_m} 米（共 {len(traj)} 个轨迹点）。"
            activity_tag = "推车移动" if is_human_driven else f"{cls_zh}行驶"
            if rgb_s.is_file() and rgb_e.is_file():
                im_s = Image.open(rgb_s).convert("RGB").resize((480, 270))
                im_e = Image.open(rgb_e).convert("RGB").resize((480, 270))
                combo = Image.new("RGB", (960, 270))
                combo.paste(im_s, (0, 0))
                combo.paste(im_e, (480, 0))
                prompt = (
                    "这是同一场景前后10秒的两张对比图（左图起点、右图终点）。"
                    f"系统检测到一辆手推车/移动物体位移了{disp_m}米。"
                    "请只输出JSON：{\"activity_tag\":\"4-8字简短动作标签\",\"summary_zh\":\"1-2句客观中文描述，说明是什么物体、谁在推/移动它、以及周边环境\"}。"
                )
                try:
                    v = call_vlm_json(combo, prompt)
                    if v.get("summary_zh"):
                        summary_zh = str(v["summary_zh"]).strip()
                    if v.get("activity_tag"):
                        activity_tag = str(v["activity_tag"]).strip()
                except Exception as exc:
                    print(f"VLM warn (dynamic): {exc}", flush=True)

            idx += 1
            prefix_zh = "人-物交互" if ev_type == "human_object_interaction" else "动态物体运动"
            rich_events.append({
                "id": f"event:ledger:{ep.get('id')}",
                "index": idx,
                "event_type": ev_type,
                "status": "observed",
                "activity_tag": activity_tag,
                "label": f"{prefix_zh} · {activity_tag}（移动 {disp_m} m）",
                "summary_zh": summary_zh,
                "frame": f_start,
                "frame_start": f_start,
                "frame_end": f_end,
                "frame_count": len(traj),
                "timestamp": t_start,
                "timestamp_end": t_end,
                "duration_s": dur_s,
                "position": p_start,
                "position_end": p_end,
                "displacement_m": disp_m,
                "human_count": 0,
                "max_conf": 1.0,
                "boxes": [],
                "nearby_objects": nearby,
                "native_node_id": native_id,
                "evidence_frames": [f_start, f_end],
            })

    # 2. Cluster clean human frames into localized temporal-spatial episodes
    records = []
    if HUMANS_LOG.is_file():
        for line in HUMANS_LOG.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            fi = int(d["frame_index"])
            clean = filter_human_event_boxes(d.get("humans") or [])
            # Reject edge-clipped narrow boxes (like frame 522)
            clean = [
                h for h in clean
                if not ((h["bbox_xyxy"][2] >= 1278 or h["bbox_xyxy"][0] <= 2) and (h["bbox_xyxy"][2] - h["bbox_xyxy"][0]) < 45)
            ]
            if clean and 0 <= fi < len(timestamps) and 0 <= fi < len(poses):
                records.append((fi, float(timestamps[fi]), poses[fi][:3, 3], clean))

    clusters = []
    for rec in records:
        fi, t, pos, clean = rec
        if not clusters:
            clusters.append([rec])
            continue
        cur = clusters[-1]
        p_fi, p_t, p_pos, _ = cur[-1]
        s_fi, s_t, s_pos, _ = cur[0]
        if (
            (t - p_t) > 3.5
            or (fi - p_fi) > 40
            or float(np.linalg.norm(pos[:2] - p_pos[:2])) > 8.0
        ):
            clusters.append([rec])
        else:
            cur.append(rec)

    valid_clusters = [c for c in clusters if len(c) >= 8 and (c[-1][1] - c[0][1]) >= 1.5]
    print(f"Clustered {len(records)} clean human frames -> {len(valid_clusters)} localized episodes (>=8 frames, >=1.5s). Running VLM...", flush=True)

    dropped_by_vlm = 0
    for c_idx, ep in enumerate(valid_clusters, 1):
        f_start, t_start, pos_start, _ = ep[0]
        f_end, t_end, pos_end, _ = ep[-1]
        dur_s = round(max(0.1, t_end - t_start), 1)

        # Pick peak keyframe: maximize (best_conf + 0.15 * min(area_ratio*10, 1))
        def _score(r):
            best = max(r[3], key=lambda h: float(h["confidence"]))
            bx = best["bbox_xyxy"]
            area = max(1, (bx[2] - bx[0]) * (bx[3] - bx[1])) / (1280.0 * 720.0)
            return float(best["confidence"]) + 0.25 * min(area * 8.0, 1.0)

        peak = max(ep, key=_score)
        p_fi, p_t, p_cam, p_humans = peak
        best_h = max(p_humans, key=lambda h: float(h["confidence"]))
        max_conf = round(float(best_h["confidence"]), 3)
        max_people = max(len(r[3]) for r in ep)

        # Compute 3D world position of the person from depth + camera intrinsics
        person_pos = project_box_to_world(p_fi, best_h["bbox_xyxy"], K, poses[p_fi])
        end_best = max(ep[-1][3], key=lambda h: float(h["confidence"]))
        start_best = max(ep[0][3], key=lambda h: float(h["confidence"]))
        w_start = project_box_to_world(f_start, start_best["bbox_xyxy"], K, poses[f_start])
        w_end = project_box_to_world(f_end, end_best["bbox_xyxy"], K, poses[f_end])
        disp_m = round(math.hypot(w_end[0] - w_start[0], w_end[1] - w_start[1]), 2)

        # Find nearby live map objects around the person's 3D position (with temporal overlap for movable objects)
        nearby = find_nearby_objects(person_pos, live_objs, ev_t0=t_start, ev_t1=t_end, max_dist_m=5.5, limit=3)

        # Draw purple boxes on peak frame for VLM
        rgb_path = DATASET_1280 / "rgb" / f"{p_fi:06d}.png"
        if not rgb_path.is_file():
            continue
        im = Image.open(rgb_path).convert("RGB")
        ann = im.copy()
        dr = ImageDraw.Draw(ann)
        for h in p_humans:
            bx = [int(round(v)) for v in h["bbox_xyxy"]]
            dr.rectangle(bx, outline=(147, 51, 234), width=4)

        # Do NOT inject map object hints into VLM prompt — avoid hallucinating unseen objects!
        prompt = (
            "请仔细查看图中框出的人物及紧邻画面。"
            "严格只根据画面肉眼真实可见的内容回答，禁止猜测画面中看不见的物体，也禁止在描述中出现“检测框/紫框/橙框/红框”等字样！只输出一个JSON对象："
            "{\"has_person\":true或false（框内是否真的有人）,"
            "\"activity_tag\":\"4-8字动作标签，如步行经过/骑车通过/坐在长椅上/车旁停留/多人交谈/推车行走\","
            "\"interacts_with_object\":true或false（画面中人是否明确正在接触、使用或紧挨着车/长椅/推车/消防柜/门等物体）,"
            "\"summary_zh\":\"1-2句简洁客观的中文自然语言描述，说明人数、正在做什么以及与周围物体的实际关系（不要提检测框或框的颜色）\"}"
        )
        vlm_res = {}
        try:
            vlm_res = call_vlm_json(ann, prompt)
        except Exception as exc:
            print(f"VLM error on frame {p_fi}: {exc}", flush=True)

        if vlm_res.get("has_person") is False:
            dropped_by_vlm += 1
            print(f"  [{c_idx}/{len(valid_clusters)}] frame {p_fi}: VLM rejected (no person)", flush=True)
            continue

        activity_tag = str(vlm_res.get("activity_tag") or "人物活动").strip()[:16]
        summary_zh = str(vlm_res.get("summary_zh") or f"第 {f_start}→{f_end} 帧持续 {dur_s} 秒，检出 {len(p_humans)} 位人员在园区道路活动。").strip()
        summary_zh = re.sub(r"(?:图中|画面中)?(?:的)?[紫橙红绿蓝]?色?(?:检测)?框(?:内|中|里|旁边)?(?:的)?", "", summary_zh).strip("，。 ")
        if not summary_zh:
            summary_zh = f"第 {f_start}→{f_end} 帧持续 {dur_s} 秒，{len(p_humans)} 位人员在园区内{activity_tag}。"
        vlm_interacts = bool(vlm_res.get("interacts_with_object"))
        close_meaningful = [o for o in nearby if o["class_name"] != "unclassified" and o["distance_m"] <= (5.0 if o["class_name"] in {"car", "bus", "bench", "fire_cabinet"} else 3.5)]
        is_interaction = vlm_interacts or bool(close_meaningful)
        ev_type = "human_object_interaction" if is_interaction else "human_activity"

        idx += 1
        rich_events.append({
            "id": f"event:ep:{f_start:06d}-{f_end:06d}",
            "index": idx,
            "event_type": ev_type,
            "status": "observed",
            "activity_tag": activity_tag,
            "label": f"{'人-物交互' if is_interaction else '人物活动'} · {activity_tag}（{len(p_humans)}人）",
            "summary_zh": summary_zh,
            "frame": p_fi,
            "frame_start": f_start,
            "frame_end": f_end,
            "frame_count": len(ep),
            "timestamp": t_start,
            "timestamp_end": t_end,
            "duration_s": dur_s,
            "position": person_pos,
            "position_end": w_end,
            "displacement_m": disp_m,
            "human_count": len(p_humans),
            "max_people_in_ep": max_people,
            "max_conf": max_conf,
            "boxes": [{"bbox_xyxy": h["bbox_xyxy"], "confidence": round(float(h["confidence"]), 3)} for h in p_humans],
            "nearby_objects": nearby,
            "evidence_frames": sorted(set([f_start, p_fi, f_end])),
        })
        if c_idx % 10 == 0 or c_idx == len(valid_clusters):
            print(f"  Progress: {c_idx}/{len(valid_clusters)} clusters processed ({len(rich_events)} kept, {dropped_by_vlm} VLM-rejected)", flush=True)

    from dynamic_tracker import deduplicate_session_events
    before_dedup = len(rich_events)
    rich_events = deduplicate_session_events(rich_events)
    for new_i, ev in enumerate(rich_events, 1):
        ev["index"] = new_i
    print(f"Deduplicated session events: {before_dedup} -> {len(rich_events)}", flush=True)

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "session_id": "20260813_152548",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "vlm_model": "Qwen2.5-VL-7B-Instruct-Q4_K_M",
        "counts": {
            "total": len(rich_events),
            "dynamic_object_motion": sum(1 for e in rich_events if e["event_type"] == "dynamic_object_motion"),
            "human_object_interaction": sum(1 for e in rich_events if e["event_type"] == "human_object_interaction"),
            "human_activity": sum(1 for e in rich_events if e["event_type"] == "human_activity"),
            "vlm_rejected_false_positives": dropped_by_vlm,
        },
        "events": rich_events,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "out": str(OUT_JSON),
        "total": len(rich_events),
        "dynamic_object_motion": sum(1 for e in rich_events if e["event_type"] == "dynamic_object_motion"),
        "human_object_interaction": sum(1 for e in rich_events if e["event_type"] == "human_object_interaction"),
        "human_activity": sum(1 for e in rich_events if e["event_type"] == "human_activity"),
        "vlm_rejected": dropped_by_vlm,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
