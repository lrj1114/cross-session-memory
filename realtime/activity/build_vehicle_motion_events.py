#!/usr/bin/env python3
"""Detect true moving vehicles (car/bus/truck) across Phase 1 (08-13) and Phase 2 (08-27).

Why a dedicated module is needed:
- Phase 1 static mapping uses a <= 8.5 m depth pre-gate to avoid far-range 3D drift,
  which discards vehicles driving along campus roads at 8.5-25 m.
- Phase 2 incremental scan only tracks static appeared objects and pedestrians.

This module scans both sessions at 1 Hz with a relaxed 25 m depth gate for vehicles,
tracks 3D world-space trajectories, filters out parked-car viewpoint drift (disp >= 5.0 m,
straightness >= 0.65, speed 1.0-18.0 m/s), and optionally verifies candidates via local VLM.
"""
from __future__ import annotations

import base64
import io
import json
import math
import re
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from workspace_paths import CROSS_SESSION, PROJECT

HERE = CROSS_SESSION.parent
DS_1 = PROJECT / "new-system/261130/dataset-1280x720"
DS_2 = PROJECT / "daaam-runtime/multi-session-20261031/datasets/20260827_151638"
GDINO_DIR = PROJECT / "daaam-runtime/models/grounding-dino-tiny"
ALIGN_JSON = HERE / "verification/phase1-gdino-sam2/align-0827-to-0813.json"
OUT_JSON = HERE / "verification/phase1-gdino-sam2/vehicle-motion-events.json"
PREVIEW_DIR = HERE / "verification/phase1-gdino-sam2/vehicle-motion-previews"
VLM_URL = "http://127.0.0.1:8799/v1/chat/completions"

VEHICLE_PROMPT = "person. car. suv. van. bus. truck. tricycle."
CLASS_ZH = {"bus": "大巴/客车", "car": "汽车", "truck": "工程车/货车"}


def map_vehicle_class(raw: str) -> str:
    s = raw.lower()
    if "person" in s:
        return "person"
    if "bus" in s:
        return "bus"
    if any(k in s for k in ("truck", "tricycle")):
        return "truck"
    return "car"


def box_color_hist(im: Image.Image, box: list[int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    crop = im.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1))).convert("HSV").resize((32, 32))
    arr = np.asarray(crop, dtype=np.uint8)
    h_hist, _ = np.histogram(arr[:, :, 0], bins=16, range=(0, 256))
    s_hist, _ = np.histogram(arr[:, :, 1], bins=8, range=(0, 256))
    vec = np.concatenate([h_hist, s_hist]).astype(np.float32)
    n = float(np.linalg.norm(vec))
    return vec / n if n > 1e-6 else vec


def _iou(a: list[int], b: list[int]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    ua = max(1, (a[2] - a[0]) * (a[3] - a[1])) + max(1, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / float(ua)


def project_vehicle_world(
    ds_dir: Path, fi: int, box: list[int], K: np.ndarray, pose: np.ndarray, z_max: float = 25.0
) -> tuple[np.ndarray, float] | tuple[None, None]:
    dp = ds_dir / "depth" / f"{fi:06d}.npy"
    if not dp.is_file():
        return None, None
    depth = np.load(dp)
    x0, y0, x1, y1 = [max(0, int(v)) for v in box]
    x1, y1 = min(depth.shape[1], x1), min(depth.shape[0], y1)
    if x1 - x0 < 30 or y1 - y0 < 25:
        return None, None
    mx0 = x0 + (x1 - x0) // 4
    mx1 = max(mx0 + 1, x1 - (x1 - x0) // 4)
    my0 = y0 + (y1 - y0) // 4
    my1 = max(my0 + 1, y1 - (y1 - y0) // 4)
    patch = depth[my0:my1, mx0:mx1]
    valid = patch[np.isfinite(patch) & (patch > 0.8) & (patch < z_max)]
    if valid.size < 16:
        return None, None
    z = float(np.percentile(valid, 30))
    u, v = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    p_cam = np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z, 1.0], dtype=float)
    return (pose @ p_cam)[:3], z


def call_vlm_optional(im: Image.Image, prompt: str) -> dict | None:
    img = im.convert("RGB").copy()
    img.thumbnail((960, 320), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=82)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    req = urllib.request.Request(
        VLM_URL,
        data=json.dumps({
            "model": "qwen2.5-vl-7b",
            "temperature": 0.05,
            "max_tokens": 220,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": prompt},
            ]}],
        }).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            txt = json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()
        m = re.search(r"\{.*\}", txt, re.S)
        return json.loads(m.group(0)) if m else {"raw": txt}
    except Exception:
        return None


def scan_session(
    session_tag: str,
    session_id: str,
    ds_dir: Path,
    poses: np.ndarray,
    timestamps: list[float],
    K: np.ndarray,
    W: int,
    H: int,
    processor,
    model,
    device: str,
    step: int = 10,
    z_max: float = 25.0,
    *,
    frame_start: int = 0,
    frame_end_exclusive: int | None = None,
) -> list[dict]:
    t0 = time.monotonic()
    tracks: list[dict] = []
    finished: list[dict] = []
    n_frames = min(len(poses), len(timestamps))
    stop = n_frames if frame_end_exclusive is None else frame_end_exclusive
    if not 0 <= frame_start <= stop <= n_frames:
        raise ValueError("Vehicle frame range is outside the recording")
    # Keep the same cadence relative to the original recording.
    first_sample = frame_start + (-frame_start % step)
    frame_indices = range(first_sample, stop, step)
    print(f"[{session_tag}] Scanning {len(frame_indices)} frames (step={step}, z_max={z_max}m)...", flush=True)

    for idx_i, fi in enumerate(frame_indices):
        rgb_p = ds_dir / "rgb" / f"{fi:06d}.png"
        if not rgb_p.is_file():
            continue
        im = Image.open(rgb_p).convert("RGB")
        inputs = processor(images=im, text=VEHICLE_PROMPT, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        res = processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=0.34,
            text_threshold=0.28,
            target_sizes=[(H, W)],
        )[0]

        raw_dets = []
        for box, score, label in zip(res["boxes"], res["scores"], res["labels"]):
            b = [int(round(float(v))) for v in box.tolist()]
            b = [max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])]
            bw, bh = b[2] - b[0], b[3] - b[1]
            if bw < 45 or bh < 35:
                continue
            cls_mapped = map_vehicle_class(str(label))
            if cls_mapped == "person":
                continue
            raw_dets.append({
                "box": b,
                "score": float(score),
                "cls": cls_mapped,
                "raw_label": str(label),
                "hist": box_color_hist(im, b),
            })
        raw_dets.sort(key=lambda d: -d["score"])
        dets = []
        for d in raw_dets:
            if not any(_iou(d["box"], k["box"]) >= 0.45 for k in dets):
                p3, z = project_vehicle_world(ds_dir, fi, d["box"], K, poses[fi], z_max=z_max)
                if p3 is not None:
                    d["pos"] = p3
                    d["z"] = z
                    dets.append(d)

        t_now = float(timestamps[fi])
        # Expire stale tracks
        active = []
        for tr in tracks:
            if t_now - tr["pts"][-1]["t"] > 3.2:
                finished.append(tr)
            else:
                active.append(tr)
        tracks = active

        # Greedy nearest 3D world association
        used_tracks = set()
        for d in dets:
            best_ti = None
            best_dist = 1e9
            for ti, tr in enumerate(tracks):
                if ti in used_tracks:
                    continue
                last = tr["pts"][-1]
                dt = max(0.1, t_now - last["t"])
                dist = float(np.linalg.norm(d["pos"][:2] - last["pos"][:2]))
                max_step = max(4.5, 16.0 * dt)
                app_sim = float(np.dot(d["hist"], last["hist"])) if "hist" in last else 1.0
                if dist <= max_step and app_sim >= 0.65 and dist < best_dist:
                    best_dist = dist
                    best_ti = ti
            pt = {"frame": fi, "t": t_now, "pos": d["pos"], "z": d["z"], "box": d["box"], "score": d["score"], "cls": d["cls"], "hist": d["hist"]}
            if best_ti is not None:
                tracks[best_ti]["pts"].append(pt)
                used_tracks.add(best_ti)
            else:
                tracks.append({"pts": [pt]})

        if (idx_i + 1) % 200 == 0:
            print(f"  [{session_tag}] {idx_i + 1}/{len(frame_indices)} frames ({time.monotonic() - t0:.1f}s)", flush=True)

    finished.extend(tracks)

    # Filter candidate moving vehicle tracks
    candidates = []
    for tr in finished:
        pts = tr["pts"]
        if len(pts) < 3:
            continue
        t_start, t_end = pts[0]["t"], pts[-1]["t"]
        dur = t_end - t_start
        if dur < 1.8:
            continue
        p0, p1 = pts[0]["pos"], pts[-1]["pos"]
        net_disp = float(np.linalg.norm(p1[:2] - p0[:2]))
        if net_disp < 5.0:
            continue
        step_dists = [float(np.linalg.norm(pts[i]["pos"][:2] - pts[i - 1]["pos"][:2])) for i in range(1, len(pts))]
        path_len = sum(step_dists)
        straightness = net_disp / max(path_len, 1e-6)
        avg_speed = net_disp / max(dur, 1e-6)
        if straightness < 0.65 or avg_speed < 1.0 or avg_speed > 18.0:
            continue

        # Majority class
        cls_counts: dict[str, int] = {}
        for pt in pts:
            cls_counts[pt["cls"]] = cls_counts.get(pt["cls"], 0) + 1
        cls_name = "bus" if cls_counts.get("bus", 0) >= max(1, len(pts) // 3) else max(cls_counts, key=cls_counts.get)

        mid_pt = pts[len(pts) // 2]
        candidates.append({
            "session_tag": session_tag,
            "session_id": session_id,
            "ds_dir": str(ds_dir),
            "class_name": cls_name,
            "frame_start": pts[0]["frame"],
            "frame_mid": mid_pt["frame"],
            "frame_end": pts[-1]["frame"],
            "box_start": pts[0]["box"],
            "box_mid": mid_pt["box"],
            "box_end": pts[-1]["box"],
            "timestamp": round(t_start, 3),
            "timestamp_end": round(t_end, 3),
            "duration_s": round(dur, 1),
            "position": [round(float(v), 2) for v in p0],
            "position_end": [round(float(v), 2) for v in p1],
            "displacement_m": round(net_disp, 2),
            "straightness": round(straightness, 3),
            "avg_speed_mps": round(avg_speed, 2),
            "track_points": len(pts),
            "min_z_m": round(min(pt["z"] for pt in pts), 2),
            "max_z_m": round(max(pt["z"] for pt in pts), 2),
        })

    print(f"[{session_tag}] Done in {time.monotonic() - t0:.1f}s -> {len(candidates)} raw moving-vehicle candidates.", flush=True)
    return candidates


def main() -> None:
    t0 = time.monotonic()
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(str(GDINO_DIR))
    model = AutoModelForZeroShotObjectDetection.from_pretrained(str(GDINO_DIR)).to(device).eval()

    align = json.loads(ALIGN_JSON.read_text(encoding="utf-8"))
    T_1_from_2 = np.array(align["T_target_from_source"], dtype=float)

    poses1 = np.loadtxt(DS_1 / "pose/poses.txt").reshape(-1, 4, 4)
    ts1 = json.loads((DS_1 / "timestamps.json").read_text(encoding="utf-8"))
    cam1 = json.loads((DS_1 / "camera_info.json").read_text(encoding="utf-8"))
    K1, W1, H1 = np.array(cam1["intrinsics"], dtype=float), int(cam1["width"]), int(cam1["height"])

    poses2_raw = np.loadtxt(DS_2 / "pose/poses.txt").reshape(-1, 4, 4)
    poses2 = np.einsum("ij,njk->nik", T_1_from_2, poses2_raw)
    ts2 = json.loads((DS_2 / "timestamps.json").read_text(encoding="utf-8"))
    cam2 = json.loads((DS_2 / "camera_info.json").read_text(encoding="utf-8"))
    K2, W2, H2 = np.array(cam2["intrinsics"], dtype=float), int(cam2["width"]), int(cam2["height"])

    cands = []
    cands.extend(scan_session("p1", "20260813_152548", DS_1, poses1, ts1, K1, W1, H1, processor, model, device))
    cands.extend(scan_session("p2", "20260827_151638", DS_2, poses2, ts2, K2, W2, H2, processor, model, device))

    verified = []
    for i, c in enumerate(cands, 1):
        ds_dir = Path(c["ds_dir"])
        panels = []
        for tag, fr, bx in [
            ("start", c["frame_start"], c["box_start"]),
            ("mid", c["frame_mid"], c["box_mid"]),
            ("end", c["frame_end"], c["box_end"]),
        ]:
            im = Image.open(ds_dir / "rgb" / f"{fr:06d}.png").convert("RGB")
            ImageDraw.Draw(im).rectangle(bx, outline=(2, 132, 199), width=5)
            panels.append(im.resize((420, 236)))
        combo = Image.new("RGB", (420 * 3, 236))
        for j, p in enumerate(panels):
            combo.paste(p, (j * 420, 0))
        prev_path = PREVIEW_DIR / f"cand_{i:02d}_{c['session_tag']}_f{c['frame_start']}-{c['frame_end']}.jpg"
        combo.save(prev_path, quality=85)
        c["preview_path"] = str(prev_path)

        vlm_res = call_vlm_optional(
            combo,
            "这是同一路段按时间顺序（左→中→右）拍摄的三帧画面，蓝框标出了系统跟踪的同一辆车。"
            "请仔细对比车辆相对地面标线、路灯杆或旁边停放车辆的位置：这辆车是在【真实行驶/开走】，还是【停在原地不动（仅相机移动）】？"
            "只输出JSON：{\"is_moving\":true或false,\"vehicle_type\":\"bus/car/truck\",\"activity_tag\":\"4-8字标签如大巴车行驶、汽车驶离\",\"summary_zh\":\"1-2句客观中文描述\"}。",
        )
        c["vlm"] = vlm_res
        if vlm_res is None or vlm_res.get("is_moving") is True:
            cls_name = str((vlm_res or {}).get("vehicle_type") or c["class_name"])
            if cls_name not in CLASS_ZH:
                cls_name = c["class_name"]
            cls_zh = CLASS_ZH.get(cls_name, "车辆")
            tag = str((vlm_res or {}).get("activity_tag") or f"{cls_zh}行驶").strip()
            summary = str((vlm_res or {}).get("summary_zh") or f"一辆{cls_zh}在 {c['duration_s']} 秒内沿园区道路行驶了 {c['displacement_m']} 米。").strip()
            verified.append({
                "id": f"event:vehicle:{c['session_tag']}:{c['frame_start']:06d}-{c['frame_end']:06d}",
                "event_type": "dynamic_object_motion",
                "status": "observed" if vlm_res is not None else "candidate_unverified",
                "session_tag": c["session_tag"],
                "session_id": c["session_id"],
                "vehicle_class": cls_name,
                "activity_tag": tag,
                "label": f"动态物体运动 · {tag}（移动 {c['displacement_m']} m）",
                "summary_zh": summary,
                "frame": c["frame_start"],
                "frame_start": c["frame_start"],
                "frame_mid": c["frame_mid"],
                "frame_end": c["frame_end"],
                "box_start": c["box_start"],
                "box_end": c["box_end"],
                "frame_count": c["track_points"],
                "timestamp": c["timestamp"],
                "timestamp_end": c["timestamp_end"],
                "duration_s": c["duration_s"],
                "position": c["position"],
                "position_end": c["position_end"],
                "displacement_m": c["displacement_m"],
                "avg_speed_mps": c["avg_speed_mps"],
                "straightness": c["straightness"],
                "preview_path": c["preview_path"],
                "evidence_frames": [c["frame_start"], c["frame_end"]],
            })

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "z_max_m": 25.0,
        "raw_candidates_count": len(cands),
        "verified_count": len(verified),
        "elapsed_s": round(time.monotonic() - t0, 1),
        "raw_candidates": cands,
        "events": verified,
    }
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "out": str(OUT_JSON),
        "raw_candidates": len(cands),
        "verified_events": len(verified),
        "elapsed_s": out["elapsed_s"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
