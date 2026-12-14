#!/usr/bin/env python3
"""Build a leak-free closed-set YOLO training dataset from Phase 1 (20260813_152548) only.

Uses Phase 1 audited entities from master_memory-reviewed.sqlite3 as 3D ground-truth
anchors, runs GroundingDINO-tiny at low threshold on strided Phase 1 frames, unprojects
each box to 3D map_v1, and keeps ONLY detections that match an audited Phase 1 entity
(relabeling them with the audited class_name). Also includes all audited 2D boxes directly.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sqlite3
import time

import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

from perception_tracker import unproject_box_aabb
from workspace_paths import HERE, PROJECT
MODELS_DIR = PROJECT / "daaam-runtime/models"

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PARK_CLASSES = [
    "sign",
    "drain_grate",
    "traffic_cone",
    "temporary_sign",
    "car",
    "pillar",
    "lamp_post",
    "railing",
    "fire_cabinet",
    "trash_can",
    "barrier",
    "cart",
    "bench",
    "electrical_box",
    "door",
    "shelf",
    "furniture",
    "tree",
    "building",
    "bus",
    "bicycle",
    "charging_station",
]
CLASS_TO_ID = {c: i for i, c in enumerate(PARK_CLASSES)}

PROMPT = (
    "sign . signboard . warning sign . temporary sign . drain grate . manhole cover . "
    "traffic cone . car . pillar . column . lamp post . street light . railing . handrail . "
    "fire cabinet . fire hydrant . trash can . garbage bin . barrier . cart . bench . "
    "electrical box . utility box . glass door . door . shelf . furniture . tree . building ."
)


def load_phase1_audited_entities(reviewed_db: Path) -> tuple[list[dict], dict[int, list[tuple[str, list[float]]]]]:
    con = sqlite3.connect(f"file:{reviewed_db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        """SELECT e.entity_id, e.class_name, o.position_m AS obs_pos, e.position_m AS ent_pos,
                  o.source_frame_path, o.bbox_2d
           FROM entities e
           JOIN entity_observations o ON e.entity_id = o.entity_id
           WHERE o.session_id = '20260813_152548'
             AND e.entity_kind = 'object'
             AND o.observation_kind IN ('seen', 'member')
           GROUP BY e.entity_id"""
    ).fetchall()
    con.close()

    entities = []
    audited_frame_boxes: dict[int, list[tuple[str, list[float]]]] = defaultdict(list)
    for r in rows:
        cls = r["class_name"]
        if cls not in CLASS_TO_ID:
            continue
        pos = np.asarray(json.loads(r["obs_pos"] or r["ent_pos"]), dtype=np.float64)
        entities.append({"entity_id": r["entity_id"], "class_name": cls, "pos": pos})
        if r["source_frame_path"] and r["bbox_2d"]:
            stem = Path(r["source_frame_path"]).stem
            if stem.isdigit():
                fidx = int(stem)
                box = json.loads(r["bbox_2d"])
                if len(box) == 4 and box[2] > box[0] + 6 and box[3] > box[1] + 6:
                    audited_frame_boxes[fidx].append((cls, [float(v) for v in box]))
    return entities, audited_frame_boxes


def box_to_yolo_line(cls: str, box: list[float], w: int, h: int) -> str:
    cid = CLASS_TO_ID[cls]
    x1, y1, x2, y2 = box
    x1 = max(0.0, min(float(w), x1))
    x2 = max(0.0, min(float(w), x2))
    y1 = max(0.0, min(float(h), y1))
    y2 = max(0.0, min(float(h), y2))
    cx = ((x1 + x2) * 0.5) / w
    cy = ((y1 + y2) * 0.5) / h
    bw = (x2 - x1) / w
    bh = (y2 - y1) / h
    return f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def nms_boxes(items: list[tuple[str, list[float], float]], iou_thr: float = 0.55) -> list[tuple[str, list[float]]]:
    items = sorted(items, key=lambda x: -x[2])
    kept = []
    for cls, b1, score in items:
        a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
        ok = True
        for _, b2 in kept:
            ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
            ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
            if inter / max(1.0, a1 + a2 - inter) >= iou_thr:
                ok = False
                break
        if ok:
            kept.append((cls, b1))
    return kept


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase1-dir", type=Path, default=PROJECT / "new-system/261130/dataset-1280x720")
    p.add_argument("--reviewed-db", type=Path, default=HERE / "backup/master_memory-reviewed.sqlite3")
    p.add_argument("--out-dir", type=Path, default=HERE / "yolo_park_dataset")
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--device", type=str, default="cuda:0")
    args = p.parse_args()

    out = args.out_dir
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    entities, audited_frame_boxes = load_phase1_audited_entities(args.reviewed_db)
    ent_pos = np.stack([e["pos"] for e in entities], axis=0)
    print(f"[yolo-data] Loaded {len(entities)} Phase 1 audited entities across {len(audited_frame_boxes)} anchor frames")

    cam = json.loads((args.phase1_dir / "camera_info.json").read_text())
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    w, h = int(cam["width"]), int(cam["height"])
    poses = np.loadtxt(args.phase1_dir / "pose/poses.txt").reshape(-1, 4, 4)
    n_frames = len(poses)

    target_frames = sorted(set(range(0, n_frames, args.stride)) | set(audited_frame_boxes.keys()))
    print(f"[yolo-data] Labeling {len(target_frames)} Phase 1 frames (stride={args.stride})...")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    gdino_dir = str(MODELS_DIR / "grounding-dino-tiny")
    proc = AutoProcessor.from_pretrained(gdino_dir, local_files_only=True)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(gdino_dir, local_files_only=True).to(device).eval()

    cls_counts: dict[str, int] = defaultdict(int)
    written = 0
    t0 = time.perf_counter()

    for idx_i, fidx in enumerate(target_frames):
        rgb_path = args.phase1_dir / "rgb" / f"{fidx:06d}.png"
        depth_path = args.phase1_dir / "depth" / f"{fidx:06d}.npy"
        if not rgb_path.is_file() or not depth_path.is_file():
            continue

        bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        depth = np.load(depth_path)
        pose = poses[fidx]

        small = Image.fromarray(rgb).resize((640, 360), Image.BILINEAR)
        inp = proc(images=small, text=PROMPT, return_tensors="pt").to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            gd_out = model(**inp)
        parsed = proc.post_process_grounded_object_detection(
            gd_out, inp["input_ids"], threshold=0.20, text_threshold=0.20, target_sizes=[(h, w)]
        )[0]

        cands: list[tuple[str, list[float], float]] = []
        # Priority 1: audited boxes on this frame
        for cls, box in audited_frame_boxes.get(fidx, []):
            cands.append((cls, box, 2.0))

        # Priority 2: GDINO boxes matched to audited 3D entities in map_v1
        boxes = parsed["boxes"].cpu().numpy()
        scores = parsed["scores"].cpu().numpy()
        for box, score in zip(boxes, scores):
            b = box.tolist()
            proj = unproject_box_aabb(b, depth, pose, k, "sign")
            if proj is None:
                continue
            pos3d, _, _ = proj
            dists_xy = np.linalg.norm(ent_pos[:, :2] - pos3d[:2], axis=1)
            dists_z = np.abs(ent_pos[:, 2] - pos3d[2])
            best_j = int(np.argmin(dists_xy))
            ent = entities[best_j]
            gate = 3.2 if ent["class_name"] in ("car", "railing", "building", "tree") else 2.2
            if dists_xy[best_j] <= gate and dists_z[best_j] <= 2.5:
                cands.append((ent["class_name"], b, float(score)))

        kept = nms_boxes(cands, iou_thr=0.55)
        if not kept:
            continue

        # Temporal block split: every 10th block of 50 frames -> val (keeps val temporally distinct)
        split = "val" if ((fidx // 50) % 10 == 9 and fidx not in audited_frame_boxes) else "train"
        img_dst = out / "images" / split / f"{fidx:06d}.png"
        lbl_dst = out / "labels" / split / f"{fidx:06d}.txt"
        if not img_dst.exists():
            os.symlink(rgb_path.resolve(), img_dst)

        lines = [box_to_yolo_line(cls, box, w, h) for cls, box in kept]
        lbl_dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
        for cls, _ in kept:
            cls_counts[cls] += 1
        written += 1

        if (idx_i + 1) % 250 == 0 or idx_i + 1 == len(target_frames):
            elapsed = time.perf_counter() - t0
            print(f"[yolo-data] {idx_i+1}/{len(target_frames)} frames | labeled_imgs={written} | {elapsed:.1f}s")

    yaml_text = (
        f"path: {out.resolve()}\n"
        f"train: images/train\n"
        f"val: images/val\n"
        f"nc: {len(PARK_CLASSES)}\n"
        f"names: {json.dumps(PARK_CLASSES)}\n"
    )
    (out / "data.yaml").write_text(yaml_text, encoding="utf-8")
    (out / "class_counts.json").write_text(json.dumps(dict(sorted(cls_counts.items(), key=lambda x: -x[1])), indent=2))
    print("[yolo-data] Done! Class counts:", dict(sorted(cls_counts.items(), key=lambda x: -x[1])))


if __name__ == "__main__":
    main()
