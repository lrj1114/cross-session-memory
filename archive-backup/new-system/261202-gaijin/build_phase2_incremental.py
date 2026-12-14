#!/usr/bin/env python3
"""Fast (~1.5-2 min) incremental Phase 2 (20260827_151638) scan on top of Phase 1 map:
1. Detects newly appeared objects (08-13 empty -> 08-27 present) via 3D projection + GDINO + VLM.
2. Extracts Phase 2 human activity & human-object interaction episodes in Phase 1 map frame.
"""
from __future__ import annotations

import base64
import io
import json
import math
import re
import sqlite3
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from change_visibility import clear_location_frames
from object_quality import filter_human_event_boxes

PROJECT = HERE.parents[1]
DS_1 = PROJECT / "new-system/261130/dataset-1280x720"
DS_2 = PROJECT / "daaam-runtime/multi-session-20261031/datasets/20260827_151638"
GDINO_DIR = PROJECT / "daaam-runtime/models/grounding-dino-tiny"
MEMORY_DB = HERE / "verification/phase1-gdino-sam2/memory.sqlite3"
ALIGN_JSON = HERE / "verification/phase1-gdino-sam2/align-0827-to-0813.json"
XCHG_JSON = HERE / "verification/phase1-gdino-sam2/cross-session-changes-0813-vs-0827.json"
OUT_JSON = HERE / "verification/phase1-gdino-sam2/phase2-0827-incremental.json"

VLM_URL = "http://127.0.0.1:8799/v1/chat/completions"

CLASS_ZH = {
    "car": "汽车",
    "bus": "大巴/客车",
    "bicycle": "自行车",
    "cart": "手推车",
    "trash_can": "垃圾桶",
    "bench": "园区长椅",
    "fire_cabinet": "银色金属灭火器箱",
    "electrical_box": "配电/金属柜箱",
    "drain_grate": "井盖/格栅",
    "traffic_cone": "路锥",
    "barrier": "隔离围挡",
    "sign": "标牌/警示牌",
    "temporary_sign": "临时标牌",
}

SCAN_PROMPT = "person. pedestrian. car. suv. van. bus. bicycle. cart."
CHECK_PROMPTS = {
    "car": ("car. suv. sedan. van. truck.", 0.34),
    "bus": ("bus. coach.", 0.34),
    "bicycle": ("bicycle. bike. scooter.", 0.34),
    "cart": ("cart. trolley. handcart.", 0.34),
}


def map_label(raw: str) -> str:
    s = raw.lower()
    if any(k in s for k in ("person", "pedestrian")):
        return "person"
    if "bus" in s:
        return "bus"
    if any(k in s for k in ("car", "suv", "van", "truck")):
        return "car"
    if "bicycle" in s or "bike" in s:
        return "bicycle"
    if "cart" in s or "trolley" in s:
        return "cart"
    if "trash" in s or "bin" in s:
        return "trash_can"
    return "other"


def _iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    ua = max(1, (a[2] - a[0]) * (a[3] - a[1])) + max(1, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / float(ua)


def project_box_world(ds_dir: Path, fi: int, box: list[int], K: np.ndarray, pose: np.ndarray, z_max: float = 13.0) -> tuple[np.ndarray, float] | tuple[None, None]:
    dp = ds_dir / "depth" / f"{fi:06d}.npy"
    if not dp.is_file():
        return None, None
    try:
        depth = np.load(dp)
        x0, y0, x1, y1 = [max(0, int(v)) for v in box]
        x1, y1 = min(depth.shape[1], x1), min(depth.shape[0], y1)
        if x1 <= x0 or y1 <= y0:
            return None, None
        mx0 = x0 + (x1 - x0) // 4
        mx1 = max(mx0 + 1, x1 - (x1 - x0) // 4)
        my0 = y0 + (y1 - y0) // 4
        my1 = max(my0 + 1, y1 - (y1 - y0) // 4)
        patch = depth[my0:my1, mx0:mx1]
        valid = patch[np.isfinite(patch) & (patch > 0.5) & (patch < z_max)]
        if valid.size < 10:
            return None, None
        z = float(np.percentile(valid, 35))
        u, v = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        p_cam = np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, 1.0], dtype=float)
        return (pose @ p_cam)[:3], z
    except Exception:
        return None, None


def call_vlm(im: Image.Image, prompt: str) -> dict:
    img = im.convert("RGB").copy()
    img.thumbnail((880, 440), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    req = urllib.request.Request(
        VLM_URL,
        data=json.dumps({
            "model": "qwen2.5-vl-7b",
            "temperature": 0.05,
            "max_tokens": 200,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": prompt},
            ]}],
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        txt = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()
    m = re.search(r"\{.*\}", txt, re.S)
    return json.loads(m.group(0)) if m else {"raw": txt}


def clean_summary(s: str) -> str:
    return re.sub(r"(?:图中|画面中|左图|右图)?(?:的)?[紫橙红绿蓝]?色?(?:检测)?框(?:内|中|里|旁边)?(?:的)?", "", s or "").strip("，。 ")


def stamp_label(im: Image.Image, text: str, font, bg=(24, 57, 67)) -> Image.Image:
    out = im.copy()
    dr = ImageDraw.Draw(out)
    tb = dr.textbbox((8, 8), text, font=font)
    dr.rectangle([tb[0] - 4, tb[1] - 3, tb[2] + 6, tb[3] + 3], fill=bg)
    dr.text((8, 8), text, fill=(255, 255, 255), font=font)
    return out


def best_view_in_p1(pos_w: np.ndarray, poses1: np.ndarray, K1: np.ndarray, W1: int, H1: int, ref_dir: np.ndarray, ref_cam_xy: np.ndarray, step: int = 5):
    best = None
    for fi in range(0, len(poses1), step):
        R, t = poses1[fi][:3, :3], poses1[fi][:3, 3]
        cam_d = float(np.linalg.norm(t[:2] - ref_cam_xy))
        if cam_d > 3.5:
            continue
        p_cam = R.T @ (pos_w - t)
        z = float(p_cam[2])
        if z < 2.0 or z > 13.5:
            continue
        u = float(K1[0, 0] * p_cam[0] / z + K1[0, 2])
        v = float(K1[1, 1] * p_cam[1] / z + K1[1, 2])
        if not (W1 * 0.14 <= u <= W1 * 0.86 and H1 * 0.12 <= v <= H1 * 0.88):
            continue
        fwd = R[:, 2] / max(float(np.linalg.norm(R[:, 2])), 1e-6)
        cos_sim = float(np.dot(fwd, ref_dir))
        if cos_sim < 0.78:
            continue
        sc = abs(u - W1 / 2) / (W1 / 2) + abs(v - H1 / 2) / (H1 / 2) + cam_d * 0.3 + (1.0 - cos_sim) * 3.0
        if best is None or sc < best[0]:
            best = (sc, fi, z)
    return best


def main() -> None:
    t0 = time.monotonic()
    align = json.loads(ALIGN_JSON.read_text(encoding="utf-8"))
    T_1_from_2 = np.array(align["T_target_from_source"], dtype=float)

    poses1 = np.loadtxt(DS_1 / "pose/poses.txt").reshape(-1, 4, 4)
    poses2_raw = np.loadtxt(DS_2 / "pose/poses.txt").reshape(-1, 4, 4)
    poses2 = np.einsum("ij,njk->nik", T_1_from_2, poses2_raw)
    ts1 = json.loads((DS_1 / "timestamps.json").read_text(encoding="utf-8"))
    ts2 = json.loads((DS_2 / "timestamps.json").read_text(encoding="utf-8"))
    cam1 = json.loads((DS_1 / "camera_info.json").read_text(encoding="utf-8"))
    cam2 = json.loads((DS_2 / "camera_info.json").read_text(encoding="utf-8"))
    K1, W1, H1 = np.array(cam1["intrinsics"], dtype=float), int(cam1["width"]), int(cam1["height"])
    K2, W2, H2 = np.array(cam2["intrinsics"], dtype=float), int(cam2["width"]), int(cam2["height"])

    # Load Phase 1 live objects + existing cross-session change positions (to avoid duplicates)
    conn = sqlite3.connect(str(MEMORY_DB))
    states = [json.loads(r[0]) for r in conn.execute("SELECT payload FROM memory_records WHERE kind='state'").fetchall()]
    metas = {d["subject"]: d for d in (json.loads(r[0]) for r in conn.execute("SELECT payload FROM memory_records WHERE kind='meta'").fetchall()) if d.get("subject")}
    conn.close()

    p1_objs = []
    for st in states:
        subj = str(st.get("subject") or "")
        if (metas.get(subj) or {}).get("lifecycle") == "retired":
            continue
        pos = st.get("position_m") or [0.0, 0.0, 0.0]
        cls = str(st.get("class_name") or "unclassified")
        m_id = re.search(r":dsg:(\d+)$", subj)
        p1_objs.append({
            "entity_id": subj,
            "short_id": m_id.group(1)[-6:] if m_id else subj[-6:],
            "class_name": cls,
            "name_zh": CLASS_ZH.get(cls, cls),
            "mobility": str(st.get("mobility") or "movable"),
            "position": [float(pos[0]), float(pos[1]), float(pos[2])],
        })

    existing_xchg_pos = []
    if XCHG_JSON.is_file():
        for e in json.loads(XCHG_JSON.read_text(encoding="utf-8")).get("events") or []:
            if e.get("position") and e.get("status") not in {"pending_review", "rejected"}:
                existing_xchg_pos.append(np.array(e["position"][:2], dtype=float))

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    print(f"Loading GroundingDINO-tiny on {device} for 1Hz Phase 2 scan...", flush=True)
    processor = AutoProcessor.from_pretrained(str(GDINO_DIR))
    model = AutoModelForZeroShotObjectDetection.from_pretrained(str(GDINO_DIR)).to(device).eval()

    @torch.inference_mode()
    def detect(im: Image.Image, prompt: str, thresh: float = 0.35):
        inputs = processor(images=im, text=prompt, return_tensors="pt").to(device)
        outputs = model(**inputs)
        res = processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=thresh, text_threshold=thresh, target_sizes=[im.size[::-1]]
        )[0]
        out = []
        for box, score, label in zip(res["boxes"].tolist(), res["scores"].tolist(), res["text_labels"]):
            x0, y0, x1, y1 = [int(round(v)) for v in box]
            if (x1 - x0) < 20 or (y1 - y0) < 20:
                continue
            if ((x1 - x0) * (y1 - y0)) / float(im.width * im.height) > 0.55:
                continue
            out.append({"box": [x0, y0, x1, y1], "score": float(score), "label": str(label)})
        return out

    # Step 1: Single-pass 1Hz scan (step=10 -> ~599 frames)
    t_scan = time.monotonic()
    p2_obj_dets = []
    p2_human_frames = []
    sample_indices = list(range(0, len(poses2), 10))
    for k_i, fi in enumerate(sample_indices, 1):
        rgb_p = DS_2 / "rgb" / f"{fi:06d}.png"
        if not rgb_p.is_file():
            continue
        im = Image.open(rgb_p).convert("RGB")
        dets = detect(im, SCAN_PROMPT, thresh=0.36)
        raw_humans = []
        for d in dets:
            cls = map_label(d["label"])
            if cls == "person":
                raw_humans.append({"class_name": "person", "bbox_xyxy": d["box"], "confidence": d["score"], "description": d["label"]})
            elif cls in CHECK_PROMPTS and d["score"] >= 0.42:
                x0, y0, x1, y1 = d["box"]
                if (x1 - x0) >= 45 and (y1 - y0) >= 40:
                    pw, z = project_box_world(DS_2, fi, d["box"], K2, poses2[fi], z_max=11.5)
                    if pw is not None and z >= 2.0:
                        p2_obj_dets.append({"cls": cls, "frame": fi, "box": d["box"], "score": d["score"], "pos": pw, "z": z})
        clean_h = filter_human_event_boxes(raw_humans)
        clean_h = [
            h for h in clean_h
            if not ((h["bbox_xyxy"][2] >= 1278 or h["bbox_xyxy"][0] <= 2) and (h["bbox_xyxy"][2] - h["bbox_xyxy"][0]) < 45)
        ]
        if clean_h and 0 <= fi < len(ts2):
            p2_human_frames.append((fi, float(ts2[fi]), poses2[fi][:3, 3], clean_h))
        if k_i % 150 == 0 or k_i == len(sample_indices):
            print(f"  1Hz Scan progress: {k_i}/{len(sample_indices)} frames ({time.monotonic()-t_scan:.1f}s) | obj_dets={len(p2_obj_dets)}, human_frames={len(p2_human_frames)}", flush=True)

    # =========================================================================
    # PART A: Newly Appeared Objects (08-13 empty -> 08-27 present)
    # =========================================================================
    obj_clusters = []
    for d in p2_obj_dets:
        placed = False
        for cl in obj_clusters:
            if cl["cls"] == d["cls"] and float(np.linalg.norm(cl["centroid"][:2] - d["pos"][:2])) <= 2.8:
                cl["items"].append(d)
                cl["centroid"] = np.mean([x["pos"] for x in cl["items"]], axis=0)
                placed = True
                break
        if not placed:
            obj_clusters.append({"cls": d["cls"], "items": [d], "centroid": d["pos"].copy()})

    novel_cands = []
    for cl in obj_clusters:
        if len({d["frame"] for d in cl["items"]}) < 2:
            continue
        cpos = cl["centroid"]
        # Skip if Phase 1 already has a same-class object within 3.8m
        if any(o["class_name"] == cl["cls"] and math.hypot(o["position"][0] - cpos[0], o["position"][1] - cpos[1]) <= 3.8 for o in p1_objs):
            continue
        # Skip if already reported in cross-session changes within 3.8m
        if any(float(np.linalg.norm(ep - cpos[:2])) <= 3.8 for ep in existing_xchg_pos):
            continue
        # Skip edge-clipped small detections (e.g. [0, 350, 183, 415]) unless it is a large foreground bus (>=260px)
        cand_items = [
            x for x in cl["items"]
            if (x["box"][0] > 6 and x["box"][2] < 1274) or (x["box"][2] - x["box"][0]) >= 260
        ]
        if not cand_items:
            continue
        best_d = max(cand_items, key=lambda x: x["score"] - abs(x["z"] - 5.5) * 0.04)
        novel_cands.append({**cl, "best": best_d})

    print(f"[Part A] Found {len(novel_cands)} novel 08-27 object clusters (>=2 frames, >3.8m from Phase 1). Verifying vs 08-13...", flush=True)
    appeared_events = []
    for nc in novel_cands:
        bd = nc["best"]
        f2 = bd["frame"]
        pos2 = nc["centroid"]
        fwd2 = poses2[f2][:3, 2] / max(float(np.linalg.norm(poses2[f2][:3, 2])), 1e-6)
        v1 = best_view_in_p1(pos2, poses1, K1, W1, H1, ref_dir=fwd2, ref_cam_xy=poses2[f2][:2, 3])
        if not v1:
            continue
        clear_frames = clear_location_frames(DS_1, v1[1], pos2, poses1, K1)
        if not clear_frames:
            # 08-13 is occluded by a foreground vehicle/obstacle at this 3D location -> cannot claim newly appeared!
            continue
        f1 = clear_frames[0]
        p1_rgb, p2_rgb = DS_1 / "rgb" / f"{f1:06d}.png", DS_2 / "rgb" / f"{f2:06d}.png"
        if not (p1_rgb.is_file() and p2_rgb.is_file()):
            continue
        im1, im2 = Image.open(p1_rgb).convert("RGB"), Image.open(p2_rgb).convert("RGB")
        # Check each usable view for prior occupancy before asking the VLM.
        chk_prompt, chk_th = CHECK_PROMPTS[nc["cls"]]
        has_in_p1 = False
        for check_frame in clear_frames or [f1]:
            with Image.open(DS_1 / "rgb" / f"{check_frame:06d}.png") as check_image:
                detections = detect(check_image.convert("RGB"), chk_prompt, thresh=chk_th)
            for hit in detections:
                pw1, _ = project_box_world(DS_1, check_frame, hit["box"], K1, poses1[check_frame], z_max=14.0)
                if pw1 is not None and float(np.linalg.norm(pw1[:2] - pos2[:2])) <= 2.8:
                    has_in_p1 = True
                    break
            if has_in_p1:
                break
        if has_in_p1:
            continue

        # Visual blind verification with Qwen2.5-VL-7B (left=08-13 unboxed, right=08-27 real boxed)
        a2 = im2.copy()
        ImageDraw.Draw(a2).rectangle(bd["box"], outline=(16, 185, 129), width=5)
        combo = Image.new("RGB", (960, 270))
        combo.paste(stamp_label(im1.resize((480, 270)), f"2026-08-13 f={f1}", font, bg=(24, 57, 67)), (0, 0))
        combo.paste(stamp_label(a2.resize((480, 270)), f"2026-08-27 f={f2}", font, bg=(5, 150, 105)), (480, 0))

        cls_zh = CLASS_ZH.get(nc["cls"], nc["cls"])
        vlm_prompt = (
            f"左右两图是同一园区相隔14天拍摄的同一地点（左=2026-08-13，右=2026-08-27），右图绿框标出了一个候选目标（预期类别：{cls_zh}），左图未画框请看整张左图。"
            "请严格对照背景建筑/道路/路沿判断：\n"
            "1. same_place: 左右两图是否明确是同一地点？(true/false)\n"
            f"2. box_is_target: 右图绿框内的物体是否真的是「{cls_zh}」？如果框内其实是摩托车/电动车/垃圾桶/三轮车/路牌/阴影而非{cls_zh}，必须填 false！\n"
            f"3. newly_appeared: 2026-08-13该位置清晰且为空、08-27才出现{cls_zh}时填 true；08-13该位置已有同类物体或被前景车辆/大巴遮挡时填 false！\n"
            "4. confidence: 只有肉眼非常确定 box_is_target 为 true、左图清晰无遮挡且为空、右图新出现时才填 \"high\"。\n"
            "5. summary_zh: 1-2句客观中文说明08-13与08-27的真实变化（若画面中还有草坪修剪/施工/大巴等其他明显变化，也可一并补充，禁止提检测框或绿框）。\n"
            "只输出JSON。"
        )
        try:
            res = call_vlm(combo, vlm_prompt)
        except Exception:
            continue
        if (
            res.get("same_place") is not True
            or res.get("box_is_target") is not True
            or res.get("newly_appeared") is not True
            or str(res.get("confidence", "")).lower() != "high"
        ):
            continue

        status = "observed"
        reason = ""
        summary = clean_summary(res.get("summary_zh") or f"2026-08-13该位置为空，2026-08-27出现{cls_zh}。")
        ev_id = f"event:xsession:0813-0827:new-{nc['cls']}-{f2:05d}"
        print(f"  [{status}] {cls_zh} | 08-13 f={f1} vs 08-27 f={f2} | {summary[:70]}", flush=True)
        appeared_events.append({
            "id": ev_id,
            "event_type": "object_state_change",
            "change_type": "appeared",
            "is_group": False,
            "status": status,
            "clear_frames_before": clear_frames,
            "review_reason": reason,
            "activity_tag": f"{cls_zh}新增出现",
            "label": f"跨期物体变化 · {cls_zh}新增出现（08-13→08-27）",
            "summary_zh": summary,
            "short_id": f"new-{f2}",
            "class_name": nc["cls"],
            "name_zh": cls_zh,
            "mobility": "movable",
            "position": [round(float(v), 2) for v in pos2[:3]],
            "frame_before": f1,
            "frame_after": f2,
            "boxes_before": [],
            "boxes_after": [bd["box"]],
            "count_before": 0,
            "count_after": 1,
            "timestamp_before": float(ts1[f1]) if 0 <= f1 < len(ts1) else None,
            "timestamp_after": float(ts2[f2]) if 0 <= f2 < len(ts2) else None,
            "session_before": "20260813_152548",
            "session_after": "20260827_151638",
            "nearby_objects": [{
                "entity_id": f"entity:20260827:new:{f2}",
                "short_id": f"new-{f2}",
                "class_name": nc["cls"],
                "name_zh": f"新增{cls_zh}",
                "mobility": "movable",
                "distance_m": 0.0,
                "position": [round(float(v), 2) for v in pos2[:3]],
            }],
        })

    # =========================================================================
    # PART B: Phase 2 Human Activity & Human-Object Interaction Episodes
    # =========================================================================
    h_clusters = []
    for rec in p2_human_frames:
        fi, t, pos, clean = rec
        if not h_clusters:
            h_clusters.append([rec])
            continue
        cur = h_clusters[-1]
        _, p_t, p_pos, _ = cur[-1]
        _, s_t, s_pos, _ = cur[0]
        if (t - p_t) > 4.0 or float(np.linalg.norm(pos[:2] - p_pos[:2])) > 9.0 or (t - s_t) > 15.0 or float(np.linalg.norm(pos[:2] - s_pos[:2])) > 12.0:
            h_clusters.append([rec])
        else:
            cur.append(rec)

    valid_h = [c for c in h_clusters if len(c) >= 2]
    print(f"[Part B] Clustered {len(p2_human_frames)} 1Hz Phase 2 human frames -> {len(valid_h)} episodes (>=2s). Running VLM...", flush=True)

    p2_human_events = []
    vlm_rej_h = 0
    for ep in valid_h:
        f_start, t_start, _, _ = ep[0]
        f_end, t_end, _, _ = ep[-1]
        dur_s = round(max(1.0, t_end - t_start), 1)
        peak = max(ep, key=lambda r: max(h["confidence"] for h in r[3]))
        p_fi, _, p_cam, p_humans = peak
        best_h = max(p_humans, key=lambda h: float(h["confidence"]))
        pw, _ = project_box_world(DS_2, p_fi, best_h["bbox_xyxy"], K2, poses2[p_fi], z_max=15.0)
        person_pos = [round(float(v), 2) for v in (pw if pw is not None else p_cam)[:3]]

        # Match nearby immovable Phase 1 objects within 5.5m
        nearby = []
        for o in p1_objs:
            if o["mobility"] != "immovable":
                continue
            d = math.hypot(o["position"][0] - person_pos[0], o["position"][1] - person_pos[1])
            if d <= 5.5:
                nearby.append({**o, "distance_m": round(d, 2)})
        nearby.sort(key=lambda x: x["distance_m"])
        nearby = nearby[:3]

        rgb_p = DS_2 / "rgb" / f"{p_fi:06d}.png"
        if not rgb_p.is_file():
            continue
        im = Image.open(rgb_p).convert("RGB")
        ann = im.copy()
        dr = ImageDraw.Draw(ann)
        for h in p_humans:
            dr.rectangle([int(round(v)) for v in h["bbox_xyxy"]], outline=(147, 51, 234), width=4)

        prompt = (
            "请仔细查看图中框出的人物及紧邻画面。"
            "严格只根据画面肉眼真实可见的内容回答，禁止猜测画面中看不见的物体，也禁止在描述中出现“检测框/紫框/橙框/红框”等字样！只输出JSON："
            "{\"has_person\":true或false,"
            "\"activity_tag\":\"4-8字动作标签，如步行经过/骑车通过/坐在长椅上/车旁停留/多人交谈/推车行走\","
            "\"interacts_with_object\":true或false,"
            "\"summary_zh\":\"1-2句简洁客观的中文自然语言描述（不要提检测框或框的颜色）\"}"
        )
        try:
            vres = call_vlm(ann, prompt)
        except Exception:
            continue
        if vres.get("has_person") is False:
            vlm_rej_h += 1
            continue

        act_tag = str(vres.get("activity_tag") or "人物活动").strip()[:16]
        summary = clean_summary(vres.get("summary_zh") or f"第2期（08-27）{len(p_humans)}位人员在园区内{act_tag}。")
        is_hoi = bool(vres.get("interacts_with_object")) or any(o["distance_m"] <= 3.5 for o in nearby)
        ev_type = "human_object_interaction" if is_hoi else "human_activity"
        p2_human_events.append({
            "id": f"event:p2-0827:ep:{f_start:06d}-{f_end:06d}",
            "session_id": "20260827_151638",
            "event_type": ev_type,
            "status": "observed",
            "activity_tag": act_tag,
            "label": f"[第2期 08-27] {'人-物交互' if is_hoi else '人物活动'} · {act_tag}（{len(p_humans)}人）",
            "summary_zh": summary,
            "frame": p_fi,
            "frame_start": f_start,
            "frame_end": f_end,
            "frame_count": len(ep) * 10,
            "timestamp": t_start,
            "timestamp_end": t_end,
            "duration_s": dur_s,
            "position": person_pos,
            "displacement_m": 0.0,
            "human_count": len(p_humans),
            "max_conf": round(float(best_h["confidence"]), 3),
            "boxes": [{"bbox_xyxy": h["bbox_xyxy"], "confidence": round(float(h["confidence"]), 3)} for h in p_humans],
            "nearby_objects": nearby,
        })

    verified_count = sum(e["status"] == "observed" for e in appeared_events)
    OUT_JSON.write_text(json.dumps({
        "session_id": "20260827_151638",
        "base_map_session": "20260813_152548",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "counts": {
            "appeared_objects": verified_count,
            "appeared_pending_review": len(appeared_events) - verified_count,
            "p2_human_events": len(p2_human_events),
            "p2_hoi": sum(1 for e in p2_human_events if e["event_type"] == "human_object_interaction"),
            "p2_activity": sum(1 for e in p2_human_events if e["event_type"] == "human_activity"),
            "p2_vlm_rejected_humans": vlm_rej_h,
        },
        "appeared_events": appeared_events,
        "human_events": p2_human_events,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "out": str(OUT_JSON),
        "appeared_objects": verified_count,
        "appeared_pending_review": len(appeared_events) - verified_count,
        "p2_human_events": len(p2_human_events),
        "p2_vlm_rejected": vlm_rej_h,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
