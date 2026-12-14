#!/usr/bin/env python3
"""Detect visually verified cross-session object state changes (20260813 vs 20260827) using real GroundingDINO detections + dense object grouping + VLM verification."""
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
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from change_visibility import clear_location_frames

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
DS_1 = PROJECT / "new-system/261130/dataset-1280x720"
DS_2 = PROJECT / "daaam-runtime/multi-session-20261031/datasets/20260827_151638"
GDINO_DIR = PROJECT / "daaam-runtime/models/grounding-dino-tiny"
MEMORY_DB = HERE / "verification/phase1-gdino-sam2/memory.sqlite3"
ALIGN_JSON = HERE / "verification/phase1-gdino-sam2/align-0827-to-0813.json"
OUT_JSON = HERE / "verification/phase1-gdino-sam2/cross-session-changes-0813-vs-0827.json"

VLM_URL = "http://127.0.0.1:8799/v1/chat/completions"

CLASS_ZH = {
    "car": "汽车",
    "bus": "大巴/客车",
    "cart": "手推车",
    "bicycle": "自行车",
    "motorcycle": "电动车",
    "traffic_cone": "路锥",
    "barrier": "隔离围挡",
    "trash_can": "垃圾桶",
    "temporary_sign": "临时标牌",
    "fire_cabinet": "银色金属灭火器箱",
    "bench": "园区长椅",
}

# GroundingDINO prompts & detection thresholds per class
GDINO_PROMPTS = {
    "car": ("car. suv. sedan. van. truck.", 0.36),
    "bus": ("bus. coach.", 0.36),
    "bicycle": ("bicycle. bike. scooter.", 0.36),
    "cart": ("cart. trolley. handcart. pushcart.", 0.34),
    "trash_can": ("trash can. garbage bin. waste bin. rubbish bin.", 0.32),
    "fire_cabinet": ("metal box. silver metal cabinet. fire extinguisher box. electrical box.", 0.30),
    "bench": ("bench. park bench. wooden bench.", 0.32),
    "traffic_cone": ("traffic cone. road cone. safety cone.", 0.34),
    "temporary_sign": ("warning sign. traffic sign. road sign. sign board.", 0.34),
    "barrier": ("barrier. barricade. guardrail. roadblock.", 0.34),
}

INDIVIDUAL_CLASSES = {"car", "bus", "bicycle", "cart", "trash_can", "fire_cabinet", "bench"}
GROUP_CLASSES = {"traffic_cone", "temporary_sign", "barrier"}
IMMOVABLE_PROTECTED = {"fire_cabinet", "bench", "trash_can"}


def _iou(a, b) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    ua = max(1, (a[2] - a[0]) * (a[3] - a[1])) + max(1, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / float(ua)


class GDINODetector:
    def __init__(self, model_dir: Path, device: str = "cuda:0"):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.processor = AutoProcessor.from_pretrained(str(model_dir))
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(str(model_dir)).to(self.device).eval()

    @torch.inference_mode()
    def detect(self, im: Image.Image, prompt: str, thresh: float = 0.34) -> list[dict]:
        inputs = self.processor(images=im, text=prompt, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        res = self.processor.post_process_grounded_object_detection(
            outputs, inputs.input_ids, threshold=thresh, text_threshold=thresh, target_sizes=[im.size[::-1]]
        )[0]
        raw = []
        for box, score in zip(res["boxes"].tolist(), res["scores"].tolist()):
            x0, y0, x1, y1 = [int(round(v)) for v in box]
            if (x1 - x0) < 18 or (y1 - y0) < 18:
                continue
            # Drop giant >55% image boxes
            if ((x1 - x0) * (y1 - y0)) / float(im.width * im.height) > 0.55:
                continue
            raw.append({"box": [x0, y0, x1, y1], "score": float(score)})
        raw.sort(key=lambda r: r["score"], reverse=True)
        kept = []
        for r in raw:
            if any(_iou(k["box"], r["box"]) >= 0.45 for k in kept):
                continue
            kept.append(r)
        return kept


def project_det_to_world(ds_dir: Path, fi: int, box: list[int], K: np.ndarray, pose: np.ndarray) -> np.ndarray | None:
    dp = ds_dir / "depth" / f"{fi:06d}.npy"
    if not dp.is_file():
        return None
    try:
        depth = np.load(dp)
        x0, y0, x1, y1 = [max(0, int(v)) for v in box]
        x1, y1 = min(depth.shape[1], x1), min(depth.shape[0], y1)
        if x1 <= x0 or y1 <= y0:
            return None
        mx0 = x0 + (x1 - x0) // 4
        mx1 = max(mx0 + 1, x1 - (x1 - x0) // 4)
        my0 = y0 + (y1 - y0) // 4
        my1 = max(my0 + 1, y1 - (y1 - y0) // 4)
        patch = depth[my0:my1, mx0:mx1]
        valid = patch[np.isfinite(patch) & (patch > 0.4) & (patch < 16.0)]
        if valid.size < 8:
            return None
        z = float(np.percentile(valid, 35))
        u, v = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        p_cam = np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, 1.0], dtype=float)
        return (pose @ p_cam)[:3]
    except Exception:
        return None


def sample_group_views(pos_w: np.ndarray, poses: np.ndarray, K: np.ndarray, W: int, H: int, ref_dir: np.ndarray | None = None, step: int = 5, max_views: int = 3):
    """Select up to 3 spatially separated views (head / mid / tail) covering the group area."""
    cands = []
    for fi in range(0, len(poses), step):
        R, t = poses[fi][:3, :3], poses[fi][:3, 3]
        p_cam = R.T @ (pos_w - t)
        z = float(p_cam[2])
        if z < 3.0 or z > 14.5:
            continue
        u = float(K[0, 0] * p_cam[0] / z + K[0, 2])
        v = float(K[1, 1] * p_cam[1] / z + K[1, 2])
        if not (W * 0.12 <= u <= W * 0.88 and H * 0.10 <= v <= H * 0.90):
            continue
        fwd = R[:, 2]
        fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
        if ref_dir is not None and float(np.dot(fwd, ref_dir)) < 0.70:
            continue
        cands.append((fi, z, t.copy(), fwd))
    if not cands:
        return []
    # Pick Head (first), Mid (closest to 6.5m), Tail (last) with spatial spread
    if len(cands) <= max_views:
        return cands
    head = cands[0]
    tail = cands[-1]
    mid = min(cands, key=lambda x: abs(x[1] - 6.5))
    picked = []
    for item in (head, mid, tail):
        if not any(abs(item[0] - p[0]) < 15 for p in picked):
            picked.append(item)
    return sorted(picked, key=lambda x: x[0])


def dedup_3d_points(pts: list[np.ndarray], radius_m: float = 0.85) -> list[np.ndarray]:
    clusters: list[list[np.ndarray]] = []
    for p in pts:
        placed = False
        for cl in clusters:
            if float(np.linalg.norm(p[:2] - np.mean(cl, axis=0)[:2])) <= radius_m:
                cl.append(p)
                placed = True
                break
        if not placed:
            clusters.append([p])
    return [np.mean(cl, axis=0) for cl in clusters]


def best_view(pos_w: np.ndarray, poses: np.ndarray, K: np.ndarray, W: int, H: int, ref_dir: np.ndarray | None = None, ref_cam_xy: np.ndarray | None = None, step: int = 5, z_min: float = 2.4):
    best = None
    for fi in range(0, len(poses), step):
        R, t = poses[fi][:3, :3], poses[fi][:3, 3]
        if ref_cam_xy is not None and float(np.linalg.norm(t[:2] - ref_cam_xy)) > 3.5:
            continue
        p_cam = R.T @ (pos_w - t)
        z = float(p_cam[2])
        if z < z_min or z > 13.5:
            continue
        u = float(K[0, 0] * p_cam[0] / z + K[0, 2])
        v = float(K[1, 1] * p_cam[1] / z + K[1, 2])
        if not (W * 0.20 <= u <= W * 0.80 and H * 0.14 <= v <= H * 0.86):
            continue
        fwd = R[:, 2]
        fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-6)
        ang_pen = 0.0
        if ref_dir is not None:
            cos_sim = float(np.dot(fwd, ref_dir))
            if cos_sim < 0.78:
                continue
            ang_pen = (1.0 - cos_sim) * 3.0
        cam_pen = 0.0 if ref_cam_xy is None else float(np.linalg.norm(t[:2] - ref_cam_xy)) * 0.25
        sc = abs(u - W / 2) / (W / 2) + abs(v - H / 2) / (H / 2) + abs(z - 6.0) / 6.0 + ang_pen + cam_pen
        if best is None or sc < best[0]:
            best = (sc, fi, z, (u, v), fwd, t[:2].copy())
    return best


def call_vlm(combo: Image.Image, prompt: str) -> dict:
    buf = io.BytesIO()
    combo.save(buf, format="JPEG", quality=82)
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
    s = re.sub(r"(?:图中|画面中|左图|右图)?(?:的)?[紫橙红绿蓝]?色?(?:检测)?框(?:内|中|里|旁边)?(?:的)?", "", s or "").strip("，。 ")
    return s


def stamp_label(im: Image.Image, text: str, font, bg=(24, 57, 67)) -> Image.Image:
    out = im.copy()
    dr = ImageDraw.Draw(out)
    tb = dr.textbbox((8, 8), text, font=font)
    dr.rectangle([tb[0] - 4, tb[1] - 3, tb[2] + 6, tb[3] + 3], fill=bg)
    dr.text((8, 8), text, fill=(255, 255, 255), font=font)
    return out


def nearest_det_3d(dets: list[dict], ds_dir: Path, fi: int, K: np.ndarray, pose: np.ndarray, target_xyz: np.ndarray, max_dist_m: float) -> tuple[dict, np.ndarray] | tuple[None, None]:
    """Match a GroundingDINO box to a 3D world position using real depth projection (prevents matching adjacent cars in other spots)."""
    best = None
    for d in dets:
        pw = project_det_to_world(ds_dir, fi, d["box"], K, pose)
        if pw is None:
            continue
        dist = float(np.linalg.norm(pw[:2] - target_xyz[:2]))
        if dist <= max_dist_m and (best is None or dist < best[0]):
            best = (dist, d, pw)
    return (best[1], best[2]) if best else (None, None)


def nearest_det(dets: list[dict], uv: tuple[float, float], max_px: float) -> dict | None:
    best = None
    for d in dets:
        x0, y0, x1, y1 = d["box"]
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        dist = math.hypot(cx - uv[0], cy - uv[1])
        if dist <= max_px and (best is None or dist < best[0]):
            best = (dist, d)
    return best[1] if best else None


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

    conn = sqlite3.connect(str(MEMORY_DB))
    states = [json.loads(r[0]) for r in conn.execute("SELECT payload FROM memory_records WHERE kind='state'").fetchall()]
    metas = {d["subject"]: d for d in (json.loads(r[0]) for r in conn.execute("SELECT payload FROM memory_records WHERE kind='meta'").fetchall()) if d.get("subject")}
    conn.close()

    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    except Exception:
        font = ImageFont.load_default()

    print("Loading GroundingDINO-tiny on GPU for dual-session real box detection...", flush=True)
    det_model = GDINODetector(GDINO_DIR, device="cuda:0")

    live_objs = []
    for st in states:
        subj = str(st.get("subject") or "")
        if (metas.get(subj) or {}).get("lifecycle") == "retired":
            continue
        cls = str(st.get("class_name") or "unclassified")
        if cls not in (INDIVIDUAL_CLASSES | GROUP_CLASSES):
            continue
        pos = np.array(st.get("position_m") or [0.0, 0.0, 0.0], dtype=float)
        m_id = re.search(r":dsg:(\d+)$", subj)
        short_id = m_id.group(1)[-6:] if m_id else subj[-6:]
        live_objs.append({
            "entity_id": subj,
            "short_id": short_id,
            "cls": cls,
            "cls_zh": CLASS_ZH.get(cls, cls),
            "mobility": str(st.get("mobility") or "movable"),
            "pos": pos,
        })

    changes = []
    stats = {
        "indiv_checked": 0,
        "indiv_no_left_det": 0,
        "indiv_unchanged_by_gdino": 0,
        "indiv_unchanged_by_vlm": 0,
        "indiv_changes": 0,
        "indiv_pending_review": 0,
        "groups_checked": 0,
        "group_changes": 0,
    }

    # =========================================================================
    # TRACK A: Individual Objects (cars, bicycles, carts, trash_can, fire_cabinet, bench)
    # =========================================================================
    indiv_cands = []
    for o in live_objs:
        if o["cls"] not in INDIVIDUAL_CLASSES:
            continue
        if any(c["cls"] == o["cls"] and float(np.linalg.norm(c["pos"][:2] - o["pos"][:2])) < 3.0 for c in indiv_cands):
            continue
        v1 = best_view(o["pos"], poses1, K1, W1, H1, ref_dir=None, step=6)
        if not v1:
            continue
        v2 = best_view(o["pos"], poses2, K2, W2, H2, ref_dir=v1[4], ref_cam_xy=v1[5], step=5)
        if not v2:
            continue
        indiv_cands.append({**o, "v1": v1, "v2": v2})

    print(f"[Track A] Checking {len(indiv_cands)} individual objects with real dual-session GroundingDINO...", flush=True)
    for c in indiv_cands:
        stats["indiv_checked"] += 1
        f1, uv1 = c["v1"][1], c["v1"][3]
        f2, uv2 = c["v2"][1], c["v2"][3]
        p1, p2 = DS_1 / "rgb" / f"{f1:06d}.png", DS_2 / "rgb" / f"{f2:06d}.png"
        if not (p1.is_file() and p2.is_file()):
            continue
        im1 = Image.open(p1).convert("RGB")
        im2 = Image.open(p2).convert("RGB")
        prompt_str, thresh = GDINO_PROMPTS[c["cls"]]

        # Gate 1: Must have a REAL GroundingDINO detection matching the 3D object position in 08-13!
        dets1 = det_model.detect(im1, prompt_str, thresh=thresh)
        hit1, pw1 = nearest_det_3d(dets1, DS_1, f1, K1, poses1[f1], c["pos"], max_dist_m=2.8)
        if hit1 is None or pw1 is None:
            stats["indiv_no_left_det"] += 1
            continue

        # Gate 2: Run REAL GroundingDINO on full 08-27 frame and match by TRUE 3D world distance!
        dets2 = det_model.detect(im2, prompt_str, thresh=max(0.28, thresh - 0.04))
        max_3d = 3.2 if c["cls"] in IMMOVABLE_PROTECTED else 2.2
        hit2, pw2 = nearest_det_3d(dets2, DS_2, f2, K2, poses2[f2], pw1, max_dist_m=max_3d)
        # Fallback for immovable objects: also check wide 2D box proximity so depth holes never cause false 'departed'
        if c["cls"] in IMMOVABLE_PROTECTED and hit2 is None:
            hit2 = nearest_det(dets2, uv2, max_px=380.0)

        # For non-vehicle objects (bench, fire_cabinet, trash_can, bicycle, cart):
        # if GroundingDINO sees the same class within wide tolerance in 08-27 -> UNCHANGED!
        if c["cls"] not in {"car", "bus"} and hit2 is not None:
            stats["indiv_unchanged_by_gdino"] += 1
            continue

        clear_frames = []
        if hit2 is None:
            clear_frames = clear_location_frames(DS_2, f2, pw1, poses2, K2)
            found_again = False
            for check_frame in clear_frames:
                if check_frame == f2:
                    continue
                with Image.open(DS_2 / "rgb" / f"{check_frame:06d}.png") as check_image:
                    check_dets = det_model.detect(check_image.convert("RGB"), prompt_str, thresh=max(0.28, thresh - 0.04))
                match, _ = nearest_det_3d(check_dets, DS_2, check_frame, K2, poses2[check_frame], pw1, max_dist_m=max_3d)
                if match is not None:
                    found_again = True
                    break
            if found_again:
                stats["indiv_unchanged_by_gdino"] += 1
                continue
            if clear_frames and clear_frames[0] != f2:
                f2 = clear_frames[0]
                with Image.open(DS_2 / "rgb" / f"{f2:06d}.png") as check_image:
                    im2 = check_image.convert("RGB")

        # Prepare visual comparison with REAL boxes only!
        a1, a2 = im1.copy(), im2.copy()
        ImageDraw.Draw(a1).rectangle(hit1["box"], outline=(255, 94, 20), width=5)
        boxes_after = []
        if hit2 is not None:
            ImageDraw.Draw(a2).rectangle(hit2["box"], outline=(255, 94, 20), width=5)
            boxes_after = [hit2["box"]]

        combo = Image.new("RGB", (960, 270))
        combo.paste(stamp_label(a1.resize((480, 270)), f"2026-08-13 f={f1}", font, bg=(24, 57, 67)), (0, 0))
        combo.paste(stamp_label(a2.resize((480, 270)), f"2026-08-27 f={f2}", font, bg=(190, 18, 60)), (480, 0))

        if c["cls"] in {"car", "bus"} and hit2 is not None:
            vlm_prompt = (
                "左右两图是同一园区相隔14天拍摄的同一停车区域（左=2026-08-13，右=2026-08-27），两图各自标出了一辆车。"
                "请严格根据画面判断：\n"
                "1. same_place: 背景建筑/道路是否明确是同一地点？(true/false)\n"
                "2. same_object: 左右两辆车是不是同一辆车（同颜色、同车型）？如果角度不同但颜色车型一致，必须填 true！\n"
                "3. confidence: 只有非常确定换了不同颜色/不同车型的车时才填 \"high\"，否则 \"low\"。\n"
                "4. summary_zh: 1句客观中文对比前后两天的车辆变化（禁止出现“检测框/橙框”字样）。\n"
                "只输出JSON。"
            )
            try:
                res = call_vlm(combo, vlm_prompt)
            except Exception:
                continue
            if not res.get("same_place") or res.get("same_object") is not False or str(res.get("confidence", "")).lower() != "high":
                stats["indiv_unchanged_by_vlm"] += 1
                continue
            ctype, clbl = "replaced_or_moved", "更换车辆"
            summary = clean_summary(res.get("summary_zh") or f"2026-08-13与2026-08-27同一车位停放的{c['cls_zh']}发生了更换。")
        else:
            # hit2 is None: ask VLM on full unboxed right image whether the object is truly gone!
            vlm_prompt = (
                "左右两图是同一园区相隔14天拍摄的同一地点（左=2026-08-13，右=2026-08-27），左图橙框标出了一个目标物体，右图未画框请看整张右图。"
                "注意：左右相机站位可能有1-2米偏差，请对照背景建筑、标牌、路沿、井盖等固定参照物仔细寻找！\n"
                "1. same_place: 左右两图是否明确是同一地点？(true/false)\n"
                "2. still_present: 08-27右图该车位/位置上原物体仍可辨认时填 true；原位置清晰空出或已换为完全不同的车辆/空地时填 false；因前景车辆遮挡无法判断时填 null。\n"
                "3. confidence: 只有确认同一地点清晰无遮挡且变化明确时才填 \"high\"。\n"
                "4. summary_zh: 1句客观中文直接说明左右两图真实看到的物体变化（例如原本停放的黑色轿车已开走、或原本的深色车辆换成了白色轿车，禁止出现“检测框/橙框”字样）。\n"
                "只输出JSON。"
            )
            try:
                res = call_vlm(combo, vlm_prompt)
            except Exception:
                continue
            if res.get("same_place") is not True or res.get("still_present") is not False or str(res.get("confidence", "")).lower() != "high":
                stats["indiv_unchanged_by_vlm"] += 1
                continue
            ctype, clbl = "departed", "消失/开走"
            summary = clean_summary(res.get("summary_zh") or f"2026-08-13停放/位于该处的{c['cls_zh']}，在2026-08-27重访时已不在原地。")

        # Skip if 08-27 had zero clear unoccluded depth views
        if ctype == "departed" and len(clear_frames) < 1:
            stats["indiv_pending_review"] += 1
            continue
        status = "observed"
        stats["indiv_changes"] += 1
        print(f"  [{status}] {c['cls_zh']} #{c['short_id']} -> {ctype} | 08-13 f={f1} vs 08-27 f={f2} | {summary[:70]}", flush=True)
        changes.append({
            "id": f"event:xsession:0813-0827:{c['short_id']}",
            "event_type": "object_state_change",
            "change_type": ctype,
            "is_group": False,
            "status": status,
            "clear_frames_after": clear_frames,
            "review_reason": summary if status == "pending_review" else "",
            "activity_tag": f"{c['cls_zh']}{clbl}",
            "label": f"跨期物体变化 · {c['cls_zh']}{clbl}（08-13→08-27）",
            "summary_zh": summary,
            "entity_id": c["entity_id"],
            "short_id": c["short_id"],
            "class_name": c["cls"],
            "name_zh": c["cls_zh"],
            "mobility": c["mobility"],
            "position": [round(float(v), 2) for v in c["pos"][:3]],
            "frame_before": f1,
            "frame_after": f2,
            "boxes_before": [hit1["box"]],
            "boxes_after": boxes_after,
            "count_before": 1,
            "count_after": len(boxes_after),
            "timestamp_before": float(ts1[f1]) if 0 <= f1 < len(ts1) else None,
            "timestamp_after": float(ts2[f2]) if 0 <= f2 < len(ts2) else None,
            "session_before": "20260813_152548",
            "session_after": "20260827_151638",
            "nearby_objects": [{
                "entity_id": c["entity_id"],
                "short_id": c["short_id"],
                "class_name": c["cls"],
                "name_zh": c["cls_zh"],
                "mobility": c["mobility"],
                "distance_m": 0.0,
                "position": [round(float(v), 2) for v in c["pos"][:3]],
            }],
        })

    # =========================================================================
    # TRACK B: Dense Movable Object Groups (traffic_cone, temporary_sign, barrier)
    # Cluster within 10m -> count real GroundingDINO detections in 08-13 vs 08-27!
    # =========================================================================
    groups = []
    for cls in sorted(GROUP_CLASSES):
        members = [o for o in live_objs if o["cls"] == cls]
        used = [False] * len(members)
        for i, m in enumerate(members):
            if used[i]:
                continue
            grp = [m]
            used[i] = True
            changed = True
            while changed:
                changed = False
                for j, o in enumerate(members):
                    if not used[j] and any(float(np.linalg.norm(o["pos"][:2] - g["pos"][:2])) <= 10.0 for g in grp):
                        grp.append(o)
                        used[j] = True
                        changed = True
            centroid = np.mean([g["pos"] for g in grp], axis=0)
            groups.append({
                "cls": cls,
                "cls_zh": CLASS_ZH[cls],
                "members": grp,
                "centroid": centroid,
                "group_id": f"{cls}-g{len(groups)+1}",
            })

    print(f"[Track B] Checking {len(groups)} dense object groups with multi-frame (head/mid/tail) 3D deduplicated counting...", flush=True)
    for g in groups:
        views1 = sample_group_views(g["centroid"], poses1, K1, W1, H1, ref_dir=None, step=6, max_views=3)
        if not views1:
            continue
        ref_dir = views1[len(views1) // 2][3]
        views2 = sample_group_views(g["centroid"], poses2, K2, W2, H2, ref_dir=ref_dir, step=5, max_views=3)
        if not views2:
            continue
        stats["groups_checked"] += 1
        prompt_str, _ = GDINO_PROMPTS[g["cls"]]
        # High-recall threshold (0.25) across head/mid/tail views so no cone/sign in the group is missed
        grp_thresh = 0.25

        pts1, pts2 = [], []
        v_rec1, v_rec2 = [], []
        for fi, _, _, _ in views1:
            p1 = DS_1 / "rgb" / f"{fi:06d}.png"
            if not p1.is_file():
                continue
            im1 = Image.open(p1).convert("RGB")
            dets = det_model.detect(im1, prompt_str, thresh=grp_thresh)
            kept_boxes = []
            for d in dets:
                pw = project_det_to_world(DS_1, fi, d["box"], K1, poses1[fi])
                if pw is not None and float(np.linalg.norm(pw[:2] - g["centroid"][:2])) <= 12.0:
                    pts1.append(pw)
                    kept_boxes.append(d["box"])
            v_rec1.append({"frame": fi, "boxes": kept_boxes})

        for fi, _, _, _ in views2:
            p2 = DS_2 / "rgb" / f"{fi:06d}.png"
            if not p2.is_file():
                continue
            im2 = Image.open(p2).convert("RGB")
            dets = det_model.detect(im2, prompt_str, thresh=grp_thresh)
            kept_boxes = []
            for d in dets:
                pw = project_det_to_world(DS_2, fi, d["box"], K2, poses2[fi])
                if pw is not None and float(np.linalg.norm(pw[:2] - g["centroid"][:2])) <= 12.0:
                    pts2.append(pw)
                    kept_boxes.append(d["box"])
            v_rec2.append({"frame": fi, "boxes": kept_boxes})

        n1 = len(dedup_3d_points(pts1, radius_m=0.85))
        n2 = len(dedup_3d_points(pts2, radius_m=0.85))
        print(f"  [Group 3D] {g['cls_zh']} {g['group_id']}: views=({len(v_rec1)},{len(v_rec2)}) | 3D dedup count: 08-13={n1} vs 08-27={n2}", flush=True)

        # Require significant real 3D count change (|n1-n2| >= 2, and ignore 1->0 single shaky det)
        if not (abs(n1 - n2) >= 2 and (n1 >= 2 or n2 >= 2)):
            continue

        # Build multi-row (head/mid/tail) side-by-side strip for blind VLM verification (NO count leaked!)
        n_rows = min(max(len(v_rec1), len(v_rec2)), 3)
        strip = Image.new("RGB", (760, 214 * n_rows), (240, 244, 242))
        row_tags = ["头部视角", "中部视角", "尾部视角"]
        for r_i in range(n_rows):
            if r_i < len(v_rec1):
                r1 = v_rec1[r_i]
                im1 = Image.open(DS_1 / "rgb" / f"{r1['frame']:06d}.png").convert("RGB")
                dr1 = ImageDraw.Draw(im1)
                for bx in r1["boxes"]:
                    dr1.rectangle(bx, outline=(255, 94, 20), width=4)
                strip.paste(stamp_label(im1.resize((380, 214)), f"08-13 {row_tags[r_i]} f={r1['frame']}", font, bg=(24, 57, 67)), (0, r_i * 214))
            if r_i < len(v_rec2):
                r2 = v_rec2[r_i]
                im2 = Image.open(DS_2 / "rgb" / f"{r2['frame']:06d}.png").convert("RGB")
                dr2 = ImageDraw.Draw(im2)
                for bx in r2["boxes"]:
                    dr2.rectangle(bx, outline=(14, 165, 233), width=4)
                strip.paste(stamp_label(im2.resize((380, 214)), f"08-27 {row_tags[r_i]} f={r2['frame']}", font, bg=(190, 18, 60)), (380, r_i * 214))

        # Blind VLM verification: DO NOT leak N1 or N2 counts into prompt!
        vlm_prompt = (
            f"左列是2026-08-13同一路段的前/中/后多视角照片，右列是2026-08-27同一路段的前/中/后多视角照片（目标类型：{g['cls_zh']}）。"
            "请独立用肉眼仔细对照左右两列照片，注意不要被画框遗漏或行人/车辆遮挡误导！\n"
            "1. same_place: 左右两列是否明确是同一路段？(true/false)\n"
            f"2. real_change: 排除漏框和行人遮挡后，该路段的{g['cls_zh']}实际数量或摆放是否真的发生了明显增减或整排撤除？(true/false)\n"
            "3. confidence: 只有肉眼在多个视角下都非常确认真实变化时才填 \"high\"，否则填 \"low\"。\n"
            "4. summary_zh: 1句客观中文说明左右两期实际观察到的变化（禁止提检测框或颜色框）。\n"
            "只输出JSON。"
        )
        try:
            res = call_vlm(strip, vlm_prompt)
        except Exception:
            continue
        if not res.get("same_place") or not res.get("real_change") or str(res.get("confidence", "")).lower() != "high":
            print(f"    -> VLM rejected group change ({res})", flush=True)
            continue

        stats["group_changes"] += 1
        ctype = "group_cleared" if n2 == 0 else ("group_decreased" if n2 < n1 else "group_increased")
        clbl = f"3D去重数量 {n1}→{n2}个"
        summary = clean_summary(res.get("summary_zh") or f"多视角3D核对：该路段{g['cls_zh']}组从{n1}个变为{n2}个。")
        f1_mid = v_rec1[len(v_rec1) // 2]["frame"]
        f2_mid = v_rec2[len(v_rec2) // 2]["frame"]
        print(f"  [GROUP CHANGE #{stats['group_changes']}] {g['cls_zh']}组 (3D: {n1}->{n2}) | {summary[:70]}", flush=True)
        changes.append({
            "id": f"event:xsession:0813-0827:{g['group_id']}",
            "event_type": "object_state_change",
            "change_type": ctype,
            "is_group": True,
            "status": "observed",
            "activity_tag": f"{g['cls_zh']}{clbl}",
            "label": f"跨期物体组变化 · {g['cls_zh']}组（3D去重 {n1}个 → {n2}个）",
            "summary_zh": summary,
            "entity_id": g["members"][0]["entity_id"],
            "short_id": g["group_id"],
            "class_name": g["cls"],
            "name_zh": f"{g['cls_zh']}组",
            "mobility": "movable",
            "position": [round(float(v), 2) for v in g["centroid"][:3]],
            "frame_before": f1_mid,
            "frame_after": f2_mid,
            "boxes_before": v_rec1[len(v_rec1) // 2]["boxes"],
            "boxes_after": v_rec2[len(v_rec2) // 2]["boxes"],
            "views_before": v_rec1,
            "views_after": v_rec2,
            "count_before": n1,
            "count_after": n2,
            "timestamp_before": float(ts1[f1_mid]) if 0 <= f1_mid < len(ts1) else None,
            "timestamp_after": float(ts2[f2_mid]) if 0 <= f2_mid < len(ts2) else None,
            "session_before": "20260813_152548",
            "session_after": "20260827_151638",
            "nearby_objects": [{
                "entity_id": m["entity_id"],
                "short_id": m["short_id"],
                "class_name": m["cls"],
                "name_zh": m["cls_zh"],
                "mobility": m["mobility"],
                "distance_m": 0.0,
                "position": [round(float(v), 2) for v in m["pos"][:3]],
            } for m in g["members"][:3]],
        })

    verified_count = sum(e["status"] != "pending_review" for e in changes)
    OUT_JSON.write_text(json.dumps({
        "session_before": "20260813_152548",
        "session_after": "20260827_151638",
        "alignment": align,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "stats": stats,
        "verified_changes": verified_count,
        "events": changes,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "out": str(OUT_JSON),
        "verified_changes": verified_count,
        "stats": stats,
        "elapsed_s": round(time.monotonic() - t0, 1),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
