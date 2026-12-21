#!/usr/bin/env python3
"""Step 3a: Real-time hybrid perception + 3D AABB + online tracking in map_v1.

Hybrid 10 FPS strategy:
  - Every localized frame (10 FPS): YOLO11n (~4 ms) for fast COCO targets (car, bus, bench, bicycle, etc.)
  - Furniture: retain COCO chair/table proposals and, when indicated, query the local
    GroundingDINO-tiny on CUDA at most once per 8 detection frames. Pixel masks and
    multi-view furniture reconstruction run separately at the end of the recording.
  - Optional every Nth localized frame (disabled by default): GroundingDINO-tiny FP16 (640x360, no SAM2)
    for full park vocabulary (sign, temporary_sign, traffic_cone, barrier, drain_grate,
    fire_cabinet, electrical_box, trash_can, pillar, lamp_post, door, charging_station, etc.)
  - Robust box-interior 35th-percentile depth unprojection -> 3D map_v1 center + AABB (no Hydra needed)
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
from activity_people import PERSON_CLASS, person_boxes
from furniture_detection import COCO_ROLES, FurnitureDetector
from PIL import Image
from workspace_paths import HERE, PROJECT
from static_observations import (
    HUMAN, MOTION, STEP, VEHICLES, MotionGate, area, evidence, grid_input, motion_state, overlap, possible_fire_label, separate_parts,
)

MODELS_DIR = PROJECT / "daaam-runtime/models"

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# COCO class ID -> canonical park class
YOLO_COCO_MAP = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "car",  # truck -> car
    # COCO 10 is a hydrant, not evidence of an extinguisher cabinet.
    11: "sign",  # stop sign
    13: "bench",
}

# GroundingDINO prompt & phrase -> canonical park class
GDINO_PROMPT = (
    "car . bus . bicycle . motorcycle . bench . traffic cone . temporary sign . warning sign . "
    "signboard . barrier . road drain grate . manhole cover . fire extinguisher cabinet . electrical box . "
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
    ("fire extinguisher cabinet", "fire_cabinet"),
    ("fire cabinet", "fire_cabinet"),
    ("electrical box", "electrical_box"),
    ("trash can", "trash_can"),
    ("lamp post", "lamp_post"),
    ("glass door", "door"),
    ("barrier", "barrier"),
    ("railing", "railing"),
    ("pillar", "pillar"),
    ("bicycle", "bicycle"),
    ("motorcycle", "motorcycle"),
    ("bench", "bench"),
    ("bus", "bus"),
    ("car", "car"),
    ("sign", "sign"),
]

MOVABLE_CLASSES = {
    "car",
    "bus",
    "bicycle",
    "motorcycle",
    "cart",
    "trash_can",
    "traffic_cone",
    "temporary_sign",
    "barrier",
    "shelf",
    "furniture",
}

MAX_DEPTH_BY_CLASS = {
    "bus": 26.0,
    "car": 18.0,
    "building": 20.0,
    "tree": 18.0,
}

TRACK_MERGE_RADIUS = {
    "bus": 4.5,
    "car": 2.4,
    "railing": 2.5,
    "tree": 3.5,
    "building": 5.0,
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


def _depth_samples(box, depth):
    """Copy a sparse depth patch for delayed masking, not a full RGB-D frame."""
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
    # Stride for speed
    step_y = max(1, (iy2 - iy1) // 24)
    step_x = max(1, (ix2 - ix1) // 24)
    return patch[::step_y, ::step_x].copy(), ix1, iy1, step_x, step_y


def sample_box_cloud(
    box: list[float],
    depth: np.ndarray,
    k: np.ndarray,
    cls: str,
) -> tuple[np.ndarray, float] | None:
    return _lift_samples(_depth_samples(box, depth), k, cls)


def _lift_samples(samples, k, cls, mask=None, detection=None):
    if samples is None:
        return None
    sub, ix1, iy1, step_x, step_y = samples
    max_d = MAX_DEPTH_BY_CLASS.get(cls, 13.0)
    valid_mask = np.isfinite(sub) & (sub > 0.45) & (sub < max_d)
    if mask is not None:
        rows = (iy1 + np.arange(sub.shape[0]) * step_y) // STEP
        cols = (ix1 + np.arange(sub.shape[1]) * step_x) // STEP
        labels = mask[rows[:,None], cols]
        detection["occlusion"] = round(float(np.mean((labels & HUMAN) != 0)), 4)
        detection["motion_ratio"] = round(float(np.mean((labels & MOTION) != 0)), 4)
        # Compute neither depth percentile nor world points from moving pixels.
        valid_mask &= labels == 0
        if float(np.mean(labels != 0)) >= .48:
            detection["blocked"] = "human_occlusion" if detection["occlusion"] > detection["motion_ratio"] else "motion"
            return None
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
    return pts_cam, z_ref


def unproject_box_aabb(
    box: list[float],
    depth: np.ndarray,
    pose: np.ndarray,
    k: np.ndarray,
    cls: str,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Compute robust 3D center and AABB dimensions in map_v1 from box-interior depth."""
    cloud = sample_box_cloud(box, depth, k, cls)
    return _map_box(cloud, pose) if cloud is not None else None


def _map_box(cloud: tuple[np.ndarray, float], pose: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    pts_cam, z_ref = cloud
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

    observations: list[dict] = field(default_factory=list)
    motion_state: str = "static"
    instance_type: str | None = None
    class_votes: dict[str, float] = field(default_factory=dict)
    last_box: list[float] = field(default_factory=list)
    max_conf: float = 0.0
    sum_conf: float = 0.0
    _center: np.ndarray | None = field(default=None, init=False, repr=False)

    @property
    def center(self) -> np.ndarray:
        if self._center is None:
            self._center = np.median(np.asarray(self.positions), axis=0)
        return self._center

    def stable(self, min_obs: int) -> bool:
        # Weak or clipped detections require sustained support before publishing.
        if len(self.frames) < min_obs:
            return False
        if self.cls in VEHICLES and self.motion_state != "parked":
            return False
        if self.cls == "furniture":
            # The park detector also predicts individual legs and casters.
            # Only typed, repeatedly visible subjects can trigger a live update.
            if self.instance_type is None or self.best_truncated or len(self.frames) < 4:
                return False
            return self.max_conf >= (.50 if self.instance_type == "chair" else .34)
        if "gdino_tiny" in self.sources:
            return True
        if self.max_conf < 0.4 or self.best_truncated:
            return len(self.frames) >= 12
        if self.cls in {"car", "bus", "sign", "traffic_cone"}:
            return len(self.frames) >= 8
        return True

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
        observed_class: str | None = None,
        detection: dict | None = None,
    ):
        if self.frames and self.frames[-1] >= frame_idx:
            raise ValueError("track observations must be unique and chronological")
        label = observed_class or self.cls
        self._center = None
        self.last_box = box
        self.max_conf = max(self.max_conf, conf)
        self.sum_conf += conf
        self.class_votes[label] = self.class_votes.get(label, 0.0) + conf * (0.6 if truncated else 1.0)
        if not self.committed:
            self.cls = max(self.class_votes, key=self.class_votes.get)
            self.mobility = class_mobility(self.cls)
        self.last_frame = frame_idx
        self.positions.append(pos)
        self.dims_list.append(dims)
        self.frames.append(frame_idx)
        self.sources.add(source)
        # Prefer non-truncated, closer, higher-confidence views
        quality = conf + (0.35 if not truncated else 0.0) - 0.015 * depth_m
        det = detection or {}
        blocked = det.get("occlusion", 0.)
        moving = det.get("motion_ratio", 0.)
        sharpness = det.get("sharpness", 0.)
        # Prefer sharp, sufficiently large crops and avoid person-overlapped evidence.
        quality += .06 * min(1., math.sqrt(area(box))/100) + .04 * min(1., sharpness/150)
        quality -= 1.5 * blocked + .8 * moving
        self.observations.append({
            "frame_idx": frame_idx, "box": [round(v) for v in box], "conf": round(float(conf),5),
            "source": source, "class_name": label, "position_m": [round(float(v),4) for v in pos],
            "depth_m": round(float(depth_m),4), "truncated": truncated, "occlusion": blocked,
            "motion_ratio": moving, "quality": round(quality,5), "sharpness": sharpness,
            "parts": det.get("parts", []),
        })
        if label == "furniture":
            self.instance_type = det.get("instance_type")
            self.observations[-1].update(
                instance_type=self.instance_type, phrase=det.get("phrase"),
                dimensions_m=[round(float(v), 4) for v in dims]
            )
        if self.cls in VEHICLES and not self.committed and self.motion_state != "moving":
            self.motion_state = motion_state(self.frames, self.positions, self.observations)
        if self.best_frame < 0 or quality > self.best_score:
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
        gdino_interval: int = 0,
        yolo_conf: float = 0.21,
        gdino_conf: float = 0.30,
        park_yolo_weights: Path | None = None,
    ):
        self.k = np.asarray(camera_k, dtype=np.float64)
        self.w = img_w
        self.h = img_h
        self.device_str = device_str
        self.device = torch.device(device_str if torch.cuda.is_available() else "cpu")
        self.gdino_interval = gdino_interval
        self.yolo_conf = yolo_conf
        self.gdino_conf = gdino_conf
        default_park_w = HERE / "models/yolo11n_park_p1.pt"
        self.park_yolo_weights = (
            park_yolo_weights
            if park_yolo_weights is not None
            else (default_park_w if default_park_w.is_file() else None)
        )

        self._load_models()
        self.tracks: dict[int, OnlineTrack] = {}
        self.grid: dict[tuple[int, int], set[int]] = {}
        self.next_track_id = 1
        self.localized_count = 0
        self.motion_gate = MotionGate(self.k)

    def _load_models(self):
        from ultralytics import YOLO

        self.yolo_coco = YOLO(str(MODELS_DIR / "yolo11n.pt"))
        self.yolo_coco.to(self.device)
        self.furniture_detector = None
        if self.device.type == "cuda" and (MODELS_DIR / "grounding-dino-tiny").is_dir():
            self.furniture_detector = FurnitureDetector(MODELS_DIR, self.device)

        self.yolo_park = None
        if self.park_yolo_weights is not None and self.park_yolo_weights.is_file():
            self.yolo_park = YOLO(str(self.park_yolo_weights))
            self.yolo_park.to(self.device)

        self.gdino_proc = None
        self.gdino_model = None
        if self.gdino_interval > 0:
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

            gdino_dir = str(MODELS_DIR / "grounding-dino-tiny")
            self.gdino_proc = AutoProcessor.from_pretrained(gdino_dir, local_files_only=True)
            self.gdino_model = (
                AutoModelForZeroShotObjectDetection.from_pretrained(gdino_dir, local_files_only=True)
                .to(self.device)
                .eval()
            )
        if self.furniture_detector is not None:
            if self.gdino_model is None:
                self.furniture_detector.load()
            else:
                self.furniture_detector.processor = self.gdino_proc
                self.furniture_detector.model = self.gdino_model

    @torch.no_grad()
    def _detect_yolo_park(self, bgr: np.ndarray) -> list[dict]:
        if self.yolo_park is None:
            return []
        res = self.yolo_park.predict(bgr, conf=self.yolo_conf, imgsz=640, verbose=False, device=self.device_str)[0]
        dets = []
        if res.boxes is None or len(res.boxes) == 0:
            return dets
        names = res.names
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        for box, conf, cid in zip(xyxy, confs, clss):
            cls = str(names[int(cid)])
            dets.append({"cls": cls, "box": box.tolist(), "conf": float(conf), "source": "yolo11n_park"})
        return dets

    @torch.no_grad()
    def _detect_yolo(self, bgr: np.ndarray) -> list[dict]:
        # Complement the park model with high-confidence bench and car detections.
        coco_allow = {1, 2, 3, 5, 13} if self.yolo_park is not None else set(YOLO_COCO_MAP.keys())
        coco_conf = 0.35 if self.yolo_park is not None else self.yolo_conf
        res = self.yolo_coco.predict(bgr, conf=coco_conf, imgsz=640, verbose=False, device=self.device_str)[0]
        dets = []
        if res.boxes is None or len(res.boxes) == 0:
            return dets
        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)
        for box, conf, cid in zip(xyxy, confs, clss):
            if cid == PERSON_CLASS:
                dets.append({"cls": "person", "box": box.tolist(), "conf": float(conf), "source": "yolo11n"})
                continue
            if int(cid) in COCO_ROLES:
                dets.append({"cls":"furniture", "instance_type":COCO_ROLES[int(cid)], "box":box.tolist(),
                             "conf":float(conf), "source":"yolo11n"})
                continue
            if int(cid) not in coco_allow or (int(cid) in (2, 13) and self.yolo_park is not None and conf < 0.50):
                continue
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

    def _nms_merge(self, dets: list[dict], iou_thr: float = 0.55, rejected=None) -> list[dict]:
        kept = []
        for d in sorted(dets, key=lambda r: -r["conf"]):
            a = area(d["box"])
            for other in kept:
                if "furniture" in (d["cls"], other["cls"]) and (
                    d["cls"] != other["cls"] or d.get("instance_type") != other.get("instance_type")
                ):
                    continue
                b = area(other["box"])
                intersection = overlap(d["box"], other["box"])
                if not intersection:
                    continue
                iou = intersection / (a+b-intersection)
                same = self._compatible(d["cls"], other["cls"])
                if iou < (iou_thr if same else .82) and not (
                    same and intersection/min(a,b) >= .90 and min(a,b)/max(a,b) >= .45
                ):
                    continue
                if d.get("cloud") is not None and other.get("cloud") is not None:
                    if abs(d["cloud"][1]-other["cloud"][1]) > .65:
                        continue
                if rejected is not None:
                    rejected.append(evidence(d, "duplicate_box", other))
                other.setdefault("also_detected_by", set()).add(d["source"])
                break
            else:
                kept.append(d)
        return kept

    def _compatible(self, c1: str, c2: str) -> bool:
        if c1 == c2:
            return True
        pair = frozenset((c1, c2))
        return pair in (
            frozenset(("bicycle", "motorcycle")),
            frozenset(("sign", "temporary_sign")),
        )

    @staticmethod
    def _cell(pos: np.ndarray) -> tuple[int, int]:
        return math.floor(pos[0] / 5), math.floor(pos[1] / 5)

    def _match(self, cls: str, pos: np.ndarray, frame_idx: int, box: list[float], instance_type=None) -> OnlineTrack | None:
        # 5 m grid covers all class gates. Preserve one-to-one assignments per
        # frame and use 2D overlap only for recent views (never across revisits).
        x, y = self._cell(pos)
        radius = TRACK_MERGE_RADIUS.get(cls, 1.8)
        if cls == "furniture" and instance_type:
            radius = .58 if instance_type == "chair" else .85
        choices = []
        for i in range(x - 1, x + 2):
            for j in range(y - 1, y + 2):
                for tid in self.grid.get((i, j), ()):
                    tr = self.tracks[tid]
                    if tr.last_frame >= frame_idx or not self._compatible(getattr(tr, "detector_class", tr.cls), cls):
                        continue
                    if cls == "furniture" and tr.instance_type != instance_type:
                        continue
                    if cls in VEHICLES and tr.motion_state == "moving" and frame_idx - tr.last_frame > 3:
                        continue
                    delta = tr.center - pos
                    d = math.hypot(delta[0], delta[1])
                    if d > radius or abs(delta[2]) > max(1.15, 0.7 * radius):
                        continue
                    score = d + 0.25 * abs(delta[2])
                    if tr.last_box and frame_idx - tr.last_frame <= 3:
                        a, b, c, e = tr.last_box
                        x1, y1, x2, y2 = box
                        intersection = max(0, min(c, x2) - max(a, x1)) * max(0, min(e, y2) - max(b, y1))
                        union = (c - a) * (e - b) + (x2 - x1) * (y2 - y1) - intersection
                        score -= min(1.0, radius / 2) * intersection / max(1, union)
                    choices.append((score, tid))
        return self.tracks[min(choices)[1]] if choices else None

    def detect_people(self, bgr: np.ndarray) -> list[dict]:
        return person_boxes(self._detect_yolo(bgr))

    def detect_foreground(self, bgr: np.ndarray) -> list[dict]:
        """Share the same YOLO predictions with localization and the object tracker."""
        dets = self._detect_yolo_park(bgr)
        dets.extend(self._detect_yolo(bgr))
        return dets

    def prepare_detections(self, bgr: np.ndarray, rgb: np.ndarray, depth: np.ndarray, *,
                           foreground=None) -> dict:
        """Detect without mutating tracks. Safe to cache before an anchor is available."""
        dets = self.detect_foreground(bgr) if foreground is None else foreground
        people = person_boxes(dets)
        dets = [d for d in dets if d["cls"] != "person"]
        if getattr(self, "furniture_detector", None) is not None:
            dets.extend(self.furniture_detector.online(rgb, dets))
        ran_gdino = False
        if self.gdino_interval > 0 and self.gdino_model is not None and self.localized_count % self.gdino_interval == 0:
            dets.extend(self._detect_gdino(rgb))
            ran_gdino = True
        # Pose can arrive later. Keep sparse sensor samples and delay all
        # foreground selection and world-coordinate lifting until then.
        grid = grid_input(bgr, depth)
        candidates = []
        for row in dets:
            d = dict(row)
            if d["cls"] == "sign" and possible_fire_label(bgr, d["box"]):
                d["possible_fire_label"] = True
            d["samples"] = _depth_samples(d["box"], depth)
            x1,y1,x2,y2 = [max(0,round(x / STEP)) for x in d["box"]]
            patch = grid[1][y1:y2,x1:x2]
            d["sharpness"] = round(float(cv2.Laplacian(patch, cv2.CV_32F).var()),2) if patch.size else 0.
            candidates.append(d)
        return {"dets": candidates, "ran_gdino": ran_gdino, "people": people, "grid": grid}

    def process_frame(
        self, frame_idx: int, bgr: np.ndarray, rgb: np.ndarray, depth: np.ndarray, pose: np.ndarray
    ) -> dict:
        t0 = time.perf_counter()
        prepared = self.prepare_detections(bgr, rgb, depth)
        result = self.track_prepared(frame_idx, pose, prepared)
        result["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
        return result

    def track_prepared(self, frame_idx: int, pose: np.ndarray, prepared: dict) -> dict:
        t0 = time.perf_counter()
        self.localized_count += 1
        mask = self.motion_gate.mask(frame_idx, pose, prepared["grid"], prepared["people"])
        candidates, rejected = [], []
        for d in prepared["dets"]:
            d["cloud"] = _lift_samples(d["samples"], self.k, d["cls"], mask, d)
            if d["cloud"] is None:
                if d.get("blocked") or d.get("occlusion") or d.get("motion_ratio"):
                    rejected.append(evidence(d, d.get("blocked", "insufficient_clean_depth")))
                continue
            candidates.append(d)
        dets = separate_parts(self._nms_merge(candidates, rejected=rejected), rejected)
        ran_gdino = prepared["ran_gdino"]
        frame_obs = []
        updated_track_ids = []
        for d in dets:
            if d["cloud"] is None:
                continue
            pos, dims, z_ref = _map_box(d["cloud"], pose)
            if d["cls"] in {"car", "bus"}:
                x1, y1, x2, y2 = d["box"]
                extent = z_ref * max((x2-x1) / self.k[0,0], (y2-y1) / self.k[1,1])
                if extent < .95:
                    rejected.append(evidence(d, "vehicle_fragment"))
                    continue
            trunc = is_truncated(d["box"], self.w, self.h)
            tr = self._match(d["cls"], pos, frame_idx, d["box"], d.get("instance_type"))
            if tr is None:
                tid = self.next_track_id
                self.next_track_id += 1
                tr = OnlineTrack(tid, d["cls"], class_mobility(d["cls"]), frame_idx, frame_idx)
                self.tracks[tid] = tr
            else:
                self.grid[self._cell(tr.center)].discard(tr.track_id)
            tr.add_obs(frame_idx, pos, dims, d["box"], d["conf"], z_ref, trunc, d["source"], d["cls"], d)
            if d.get("possible_fire_label"):
                tr.observations[-1]["possible_fire_label"] = True
            if d["cls"] == "drain_grate":
                tr.observations[-1]["camera_relative_height_m"] = round(float(pos[2] - pose[2, 3]), 4)
            tr.sources.update(d.get("also_detected_by", ()))
            self.grid.setdefault(self._cell(tr.center), set()).add(tr.track_id)
            updated_track_ids.append(tr.track_id)

            frame_obs.append({"cls": d["cls"], "pos": pos, "box": d["box"], "track_id": updated_track_ids[-1]})

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "frame_idx": frame_idx,
            "ran_gdino": ran_gdino,
            "num_dets": len(dets),
            "num_projected": len(frame_obs),
            "obs": frame_obs,
            "updated_track_ids": updated_track_ids,
            "people": prepared.get("people", []),
            "static_mask": mask,
            "rejected": rejected,
            "elapsed_ms": round(elapsed_ms, 2),
        }

    def ready_tracks(self, current_frame: int, min_obs: int = 2) -> list[OnlineTrack]:
        ready = []
        for tr in self.tracks.values():
            if tr.last_frame == current_frame and not tr.committed and tr.stable(min_obs):
                ready.append(tr)
        return ready


def consolidate_tracks(raw: list[dict]) -> list[dict]:
    """Join spatial fragments after a pass, preserving all frame and crop provenance.

    New streams have frame-level RGB-D evidence. Retain the v4 fallback
    below only for archives without it, where a shared frame is a veto.
    """
    if any(row.get("observations") or row.get("part_of_class") for row in raw):
        from instance_fusion import fuse_instances

        return fuse_instances(raw)[0]
    if not all(row.get("frames") for row in raw):
        return [dict(row) for row in raw]

    def quality(row):
        return (not row.get("best_truncated", True), row.get("best_score", 0), row["num_obs"])

    def compatible_parts(a, b):
        cls = a["class_name"]
        if cls != b["class_name"]:
            return False
        # Width/height variations under changing view angle are expected.
        # Avoid collapsing a pole or road sign into an adjacent much larger object.
        size_a = float(np.linalg.norm(a["dimensions_m"]))
        size_b = float(np.linalg.norm(b["dimensions_m"]))
        if max(size_a, size_b) > 3 * max(min(size_a, size_b), 0.3):
            return False
        radius = {"bus": 5.0, "car": 2.4, "traffic_cone": 0.8, "drain_grate": 1.1, "temporary_sign": 1.2}.get(cls, 2.0)
        delta = np.asarray(a["position_m"]) - b["position_m"]
        return np.hypot(*delta[:2]) <= radius and abs(delta[2]) <= min(1.15, radius * 0.5)

    clusters = []
    for row in sorted(raw, key=lambda r: (-r["num_obs"], r["track_id"])):
        frames = set(row["frames"])
        if len(frames) != row["num_obs"] or row["best_frame"] not in frames:
            raise ValueError(f"invalid frame support for track {row['track_id']}")
        choices = []
        for index, (parts, used) in enumerate(clusters):
            if not used.isdisjoint(frames):
                continue
            if all(compatible_parts(row, p) for p in parts):
                dist = np.linalg.norm(np.asarray(row["position_m"]) - parts[0]["position_m"])
                choices.append((dist, index))
        if choices:
            parts, used = clusters[min(choices)[1]]
            used.update(frames)
            parts.append(row)
        else:
            clusters.append(([row], frames))

    result = []
    for parts, frames in clusters:
        row = dict(max(parts, key=quality))
        row["merged_track_ids"] = sorted(p["track_id"] for p in parts)
        if len(parts) > 1:
            row.update(first_frame=min(frames), last_frame=max(frames), frames=sorted(frames), num_obs=len(frames))
            row["sources"] = sorted({s for p in parts for s in p["sources"]})
            row["matched_entity_id"] = None
            weights = [p["num_obs"] for p in parts]
            for key in ("position_m", "dimensions_m"):
                row[key] = np.average([p[key] for p in parts], axis=0, weights=weights).round(4).tolist()
            row["max_conf"] = max(p["max_conf"] for p in parts)
            row["mean_conf"] = round(float(np.average([p["mean_conf"] for p in parts], weights=weights)), 5)
            votes = {}
            for p in parts:
                for cls, weight in p["class_votes"].items():
                    votes[cls] = votes.get(cls, 0.0) + weight
            row["class_votes"] = votes
        result.append(row)
    return sorted(result, key=lambda r: r["track_id"])
