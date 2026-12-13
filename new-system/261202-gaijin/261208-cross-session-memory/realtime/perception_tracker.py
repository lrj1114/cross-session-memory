#!/usr/bin/env python3
"""Step 3a: Real-time hybrid perception + 3D AABB + online tracking in map_v1.

Hybrid 10 FPS strategy:
  - Every localized frame (10 FPS): YOLO11n (~4 ms) for fast COCO targets (car, bus, bench, bicycle, etc.)
  - Every Nth localized frame (default N=5 -> 2 Hz): GroundingDINO-tiny FP16 (640x360, no SAM2)
    for full park vocabulary (sign, temporary_sign, traffic_cone, barrier, drain_grate,
    fire_cabinet, electrical_box, trash_can, pillar, lamp_post, door, charging_station, etc.)
  - Robust box-interior 35th-percentile depth unprojection -> 3D map_v1 center + AABB (no Hydra needed)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image
import torch

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PROJECT = BASE.parents[2]
MODELS_DIR = PROJECT / "daaam-runtime/models"

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# COCO class ID -> canonical park class
YOLO_COCO_MAP = {
    1: "bicycle",
    2: "car",
    3: "bicycle",      # motorcycle -> bicycle
    5: "bus",
    7: "car",          # truck -> car
    10: "fire_cabinet",  # fire hydrant
    11: "sign",        # stop sign
    13: "bench",
}

# GroundingDINO prompt & phrase -> canonical park class
GDINO_PROMPT = (
    "car . bus . bicycle . bench . traffic cone . temporary sign . warning sign . "
    "signboard . barrier . drain grate . manhole cover . fire cabinet . electrical box . "
    "trash can . pillar . lamp post . glass door . charging station . railing ."
)

PHRASE_TO_CLASS = [
    ("charging station", "charging_station"),
    ("traffic cone", "traffic_cone"),
    ("temporary sign", "temporary_sign"),
    ("warning sign", "sign"),
    ("signboard", "sign"),
    ("drain grate", "drain_grate"),
    ("manhole cover", "drain_grate"),
    ("fire cabinet", "fire_cabinet"),
    ("electrical box", "electrical_box"),
    ("trash can", "trash_can"),
    ("lamp post", "lamp_post"),
    ("glass door", "door"),
    ("barrier", "barrier"),
    ("railing", "railing"),
    ("pillar", "pillar"),
    ("bicycle", "bicycle"),
    ("bench", "bench"),
    ("bus", "bus"),
    ("car", "car"),
    ("sign", "sign"),
]

MOVABLE_CLASSES = {
    "car", "bus", "bicycle", "cart", "trash_can", "traffic_cone",
    "temporary_sign", "barrier", "shelf", "furniture",
}

MAX_DEPTH_BY_CLASS = {
    "bus": 26.0,
    "car": 18.0,
    "building": 20.0,
}

TRACK_MERGE_RADIUS = {
    "bus": 4.5,
    "car": 2.4,
    "railing": 2.5,
}


def map_gdino_label(raw: str) -> str | None:
    text = raw.strip().lower()
    for phrase, cls in PHRASE_TO_CLASS:
        if phrase in text:
            return cls
    return None


def class_mobility(cls: str) -> str:
    return "movable" if cls in MOVABLE_CLASSES else "immovable"


def is_truncated(box: list[float], w: int, h: int, margin: int = 8) -> bool:
    x1, y1, x2, y2 = box
    return x1 <= margin or y1 <= margin or x2 >= (w - margin) or y2 >= (h - margin)


def unproject_box_aabb(
    box: list[float],
    depth: np.ndarray,
    pose: np.ndarray,
    k: np.ndarray,
    cls: str,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Compute robust 3D center and AABB dimensions in map_v1 from box-interior depth."""
    h, w = depth.shape
    x1, y1, x2, y2 = [float(v) for v in box]
    bw, bh = x2 - x1, y2 - y1
    if bw < 14 or bh < 14:
        return None
    if (bw * bh) / float(w * h) > 0.55:
        return None

    # Shrink to inner core to avoid background edges
    ix1 = max(0, int(round(x1 + 0.18 * bw)))
    ix2 = min(w, int(round(x2 - 0.18 * bw)))
    iy1 = max(0, int(round(y1 + 0.18 * bh)))
    iy2 = min(h, int(round(y2 - 0.18 * bh)))
    if ix2 <= ix1 + 2 or iy2 <= iy1 + 2:
        return None

    patch = depth[iy1:iy2, ix1:ix2]
    max_d = MAX_DEPTH_BY_CLASS.get(cls, 13.0)
    # Stride for speed
    step_y = max(1, (iy2 - iy1) // 24)
    step_x = max(1, (ix2 - ix1) // 24)
    sub = patch[::step_y, ::step_x]
    valid_mask = np.isfinite(sub) & (sub > 0.45) & (sub < max_d)
    if int(valid_mask.sum()) < 10:
        return None

    z_vals = sub[valid_mask]
    z_ref = float(np.percentile(z_vals, 35))
    tol = 2.5 if cls in ("bus", "car") else 0.85
    fg_mask = valid_mask & (np.abs(sub - z_ref) <= tol)
    if int(fg_mask.sum()) < 6:
        fg_mask = valid_mask

    ys_local, xs_local = np.where(fg_mask)
    u = ix1 + xs_local * step_x
    v = iy1 + ys_local * step_y
    z = sub[fg_mask].astype(np.float64)

    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    x_c = (u - cx) * z / fx
    y_c = (v - cy) * z / fy
    pts_cam = np.stack([x_c, y_c, z], axis=1)
    pts_map = pts_cam @ pose[:3, :3].T + pose[:3, 3]

    center = np.median(pts_map, axis=0)
    p10 = np.percentile(pts_map, 10, axis=0)
    p90 = np.percentile(pts_map, 90, axis=0)
    dims = np.maximum(p90 - p10, 0.15)
    return center.astype(np.float64), dims.astype(np.float64), z_ref


@dataclass
class OnlineTrack:
    track_id: int
    cls: str
    mobility: str
    first_frame: int
    last_frame: int
    positions: list[np.ndarray] = field(default_factory=list)
    dims_list: list[np.ndarray] = field(default_factory=list)
    frames: list[int] = field(default_factory=list)
    best_frame: int = -1
    best_box: list[int] = field(default_factory=list)
    best_score: float = -1.0
    best_truncated: bool = True
    sources: set[str] = field(default_factory=set)
    committed: bool = False
    matched_entity_id: str | None = None

    @property
    def center(self) -> np.ndarray:
        return np.median(np.asarray(self.positions), axis=0)

    @property
    def dimensions(self) -> np.ndarray:
        return np.median(np.asarray(self.dims_list), axis=0)

    def add_obs(
        self,
        frame_idx: int,
        pos: np.ndarray,
        dims: np.ndarray,
        box: list[float],
        conf: float,
        depth_m: float,
        truncated: bool,
        source: str,
    ):
        self.last_frame = frame_idx
        self.positions.append(pos)
        self.dims_list.append(dims)
        self.frames.append(frame_idx)
        self.sources.add(source)
        # Prefer non-truncated, closer, higher-confidence views
        quality = conf + (0.35 if not truncated else 0.0) - 0.015 * depth_m
        if quality > self.best_score:
            self.best_score = quality
            self.best_frame = frame_idx
            self.best_box = [int(round(v)) for v in box]
            self.best_truncated = truncated


class HybridPerceptionTracker:
    def __init__(
        self,
        camera_k: np.ndarray,
        img_w: int,
        img_h: int,
        device_str: str = "cuda:0",
        gdino_interval: int = 5,
        yolo_conf: float = 0.35,
        gdino_conf: float = 0.30,
    ):
        self.k = np.asarray(camera_k, dtype=np.float64)
        self.w = img_w
        self.h = img_h
        self.device_str = device_str
        self.device = torch.device(device_str if torch.cuda.is_available() else "cpu")
        self.gdino_interval = gdino_interval
        self.yolo_conf = yolo_conf
        self.gdino_conf = gdino_conf

        self._load_models()
        self.tracks: dict[int, OnlineTrack] = {}
        self.next_track_id = 1
        self.localized_count = 0

    def _load_models(self):
        from ultralytics import YOLO
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.yolo = YOLO(str(MODELS_DIR / "yolo11n.pt"))
        self.yolo.to(self.device)

        gdino_dir = str(MODELS_DIR / "grounding-dino-tiny")
        self.gdino_proc = AutoProcessor.from_pretrained(gdino_dir, local_files_only=True)
        self.gdino_model = (
            AutoModelForZeroShotObjectDetection.from_pretrained(gdino_dir, local_files_only=True)
            .to(self.device)
            .eval()
        )

    @torch.no_grad()
    def _detect_yolo(self, bgr: np.ndarray) -> list[dict]:
        res = self.yolo.predict(bgr, conf=self.yolo_conf, imgsz=640, verbose=False, device=self.device_str)[0]
        dets = []
        if res.boxes is None or len(res.boxes) == 0:
            return dets
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        for box, conf, cid in zip(xyxy, confs, clss):
            cls = YOLO_COCO_MAP.get(int(cid))
            if cls is None:
                continue
            dets.append({"cls": cls, "box": box.tolist(), "conf": float(conf), "source": "yolo11n"})
        return dets

    @torch.no_grad()
    def _detect_gdino(self, rgb: np.ndarray) -> list[dict]:
        small = Image.fromarray(rgb).resize((640, 360), Image.BILINEAR)
        inp = self.gdino_proc(images=small, text=GDINO_PROMPT, return_tensors="pt").to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.device.type == "cuda"):
            out = self.gdino_model(**inp)
        parsed = self.gdino_proc.post_process_grounded_object_detection(
            out,
            inp["input_ids"],
            threshold=self.gdino_conf,
            text_threshold=0.25,
            target_sizes=[(self.h, self.w)],
        )[0]
        dets = []
        boxes = parsed["boxes"].cpu().numpy()
        scores = parsed["scores"].cpu().numpy()
        labels = parsed.get("text_labels", parsed.get("labels", []))
        for box, score, raw_lbl in zip(boxes, scores, labels):
            cls = map_gdino_label(str(raw_lbl))
            if cls is None:
                continue
            dets.append({"cls": cls, "box": box.tolist(), "conf": float(score), "source": "gdino_tiny"})
        return dets

    def _nms_merge(self, dets: list[dict], iou_thr: float = 0.55) -> list[dict]:
        if len(dets) <= 1:
            return dets
        dets = sorted(dets, key=lambda d: d["conf"], reverse=True)
        kept = []
        for d in dets:
            b1 = d["box"]
            a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
            suppressed = False
            for k in kept:
                b2 = k["box"]
                ix1, iy1 = max(b1[0], b2[0]), max(b1[1], b2[1])
                ix2, iy2 = min(b1[2], b2[2]), min(b1[3], b2[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
                iou = inter / max(1.0, a1 + a2 - inter)
                if iou >= iou_thr:
                    suppressed = True
                    break
            if not suppressed:
                kept.append(d)
        return kept

    def _compatible(self, c1: str, c2: str) -> bool:
        if c1 == c2:
            return True
        pair = frozenset((c1, c2))
        return pair in (
            frozenset(("sign", "temporary_sign")),
            frozenset(("fire_cabinet", "electrical_box")),
        )

    def process_frame(self, frame_idx: int, bgr: np.ndarray, rgb: np.ndarray, depth: np.ndarray, pose: np.ndarray) -> dict:
        t0 = time.perf_counter()
        self.localized_count += 1
        dets = self._detect_yolo(bgr)
        ran_gdino = False
        if self.gdino_interval > 0 and (self.localized_count % self.gdino_interval == 1):
            dets.extend(self._detect_gdino(rgb))
            ran_gdino = True
        dets = self._nms_merge(dets)

        frame_obs = []
        updated_track_ids = []
        for d in dets:
            proj = unproject_box_aabb(d["box"], depth, pose, self.k, d["cls"])
            if proj is None:
                continue
            pos, dims, z_ref = proj
            trunc = is_truncated(d["box"], self.w, self.h)
            radius = TRACK_MERGE_RADIUS.get(d["cls"], 1.8)

            # Match to existing track in map_v1
            best_tid = None
            best_dist = radius
            for tid, tr in self.tracks.items():
                if not self._compatible(tr.cls, d["cls"]):
                    continue
                dist_xy = float(np.linalg.norm(tr.center[:2] - pos[:2]))
                if dist_xy < best_dist:
                    best_dist = dist_xy
                    best_tid = tid

            if best_tid is None:
                tid = self.next_track_id
                self.next_track_id += 1
                tr = OnlineTrack(
                    track_id=tid,
                    cls=d["cls"],
                    mobility=class_mobility(d["cls"]),
                    first_frame=frame_idx,
                    last_frame=frame_idx,
                )
                tr.add_obs(frame_idx, pos, dims, d["box"], d["conf"], z_ref, trunc, d["source"])
                self.tracks[tid] = tr
                updated_track_ids.append(tid)
            else:
                tr = self.tracks[best_tid]
                tr.add_obs(frame_idx, pos, dims, d["box"], d["conf"], z_ref, trunc, d["source"])
                updated_track_ids.append(best_tid)

            frame_obs.append({"cls": d["cls"], "pos": pos, "box": d["box"], "track_id": updated_track_ids[-1]})

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "frame_idx": frame_idx,
            "ran_gdino": ran_gdino,
            "num_dets": len(dets),
            "num_projected": len(frame_obs),
            "obs": frame_obs,
            "updated_track_ids": updated_track_ids,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    def ready_tracks(self, current_frame: int, min_obs: int = 2) -> list[OnlineTrack]:
        ready = []
        for tr in self.tracks.values():
            if not tr.committed and len(tr.frames) >= min_obs:
                ready.append(tr)
        return ready
