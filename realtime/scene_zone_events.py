"""Scene-level zone event detector (e.g. far-field construction / maintenance zones).

Designed from real failure analysis on 2026-08-13 frame 4901:
- Far-field construction areas (15-25 m away: sand piles, stacked bags, utility
  dump carts, barriers) are outside reliable RGB-D depth and closed-set YOLO classes.
- Stage 1 (2-5 ms / keyframe): 3x2 local grid OpenCLIP scoring against construction
  vs normal campus road prompts (does not rely on 3D object detection).
- Stage 2 (async VLM, no foreground person box): Qwen2.5-VL confirms construction
  activity and returns a 2D region box + Chinese description.
- Stage 3 (ground-plane ray projection + multi-view hull): intersects bottom-edge
  camera rays with the campus ground plane to estimate 3D location and a large
  area polygon `footprint_xy` + `area_m2` even when depth is missing.
"""
from __future__ import annotations

import base64
import io
import json
import math
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

VLM_URL = "http://127.0.0.1:8799/v1/chat/completions"

POS_PROMPTS = [
    "a construction site with sand pile, stacked bags and utility cart",
    "outdoor road construction with barriers, traffic cones and building materials",
    "maintenance work area with dirt mound, cement bags and construction equipment",
    "campus construction zone with materials piled near trees and grass",
]
NEG_PROMPTS = [
    "a clean empty paved campus road with trees and buildings",
    "parked cars along a neat sidewalk in a business park",
    "pedestrians walking on a clean stone plaza with green lawn",
    "glass office building entrance with benches and plants",
]


def extract_grid_crops(im: Image.Image) -> list[tuple[Image.Image, list[float]]]:
    """Return full frame + 3x2 overlapping mid/far-field tiles with normalized [x1,y1,x2,y2]."""
    w, h = im.size
    crops: list[tuple[Image.Image, list[float]]] = [(im, [0.0, 0.0, 1.0, 1.0])]
    # Focus vertical bands on horizon/mid-ground (15%-85% height) where far-field zones sit
    rows = [(0.15, 0.62), (0.38, 0.88)]
    cols = [(0.0, 0.42), (0.29, 0.71), (0.58, 1.0)]
    for y1, y2 in rows:
        for x1, x2 in cols:
            box = (int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h))
            crops.append((im.crop(box), [x1, y1, x2, y2]))
    return crops


def _convex_hull_2d(points: list[list[float]]) -> list[list[float]]:
    pts = sorted({(round(float(p[0]), 3), round(float(p[1]), 3)) for p in points})
    if len(pts) <= 2:
        return [[p[0], p[1]] for p in pts]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return [[round(p[0], 2), round(p[1], 2)] for p in hull]


def polygon_area_m2(poly: list[list[float]]) -> float:
    if len(poly) < 3:
        return 0.0
    area = 0.0
    for a, b in zip(poly, poly[1:] + poly[:1]):
        area += a[0] * b[1] - b[0] * a[1]
    return round(abs(area) * 0.5, 2)


def clip_footprint_from_traversable_path(
    footprint_xy: list[list[float]],
    cam_xy: list[list[float]] | list[tuple[float, float]],
    *,
    road_half_width_m: float = 2.8,
    min_road_half_width_m: float = 1.6,
    min_area_m2: float = 6.0,
) -> tuple[list[list[float]], float, list[float] | None]:
    """Subtract the robot's traversed road corridor from a zone footprint polygon.

    A construction zone cannot include the paved road centerline that the robot
    physically walked along. Returns (clipped_xy, area_m2, centroid_xy_or_none).
    """
    if len(footprint_xy) < 3 or len(cam_xy) < 2:
        area = polygon_area_m2(footprint_xy)
        return footprint_xy, area, None
    try:
        from shapely.geometry import LineString, MultiPolygon, Polygon
    except ImportError:
        area = polygon_area_m2(footprint_xy)
        return footprint_xy, area, None

    poly = Polygon(footprint_xy)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        return footprint_xy, 0.0, None

    cam_line = LineString([(float(p[0]), float(p[1])) for p in cam_xy])
    best = None
    for width in (road_half_width_m, min_road_half_width_m):
        diff = poly.difference(cam_line.buffer(width))
        if diff.is_empty:
            continue
        parts = list(diff.geoms) if isinstance(diff, MultiPolygon) else [diff]
        polys = [g for g in parts if isinstance(g, Polygon) and g.area >= min_area_m2]
        if polys:
            best = max(polys, key=lambda g: g.area)
            break
    if best is None:
        area = polygon_area_m2(footprint_xy)
        return footprint_xy, area, None
    simp = best.simplify(0.35, preserve_topology=True)
    if not isinstance(simp, Polygon) or simp.is_empty:
        simp = best
    coords = [[round(float(x), 2), round(float(y), 2)] for x, y in list(simp.exterior.coords)[:-1]]
    ctr = simp.centroid
    return coords, round(float(simp.area), 2), [round(float(ctr.x), 2), round(float(ctr.y), 2)]


def project_box_to_ground_footprint(
    bbox_xyxy: list[float],
    K: np.ndarray,
    pose: np.ndarray,
    *,
    cam_height_m: float = 1.35,
    min_range_m: float = 3.0,
    max_range_m: float = 38.0,
    depth_pad_m: float = 4.0,
) -> dict | None:
    """Intersect camera rays from the 2D box bottom edge with the ground plane.

    Works reliably at 15-35 m even when RGB-D depth is noisy or completely missing.
    """
    if pose is None or not np.isfinite(pose).all() or len(bbox_xyxy) < 4:
        return None
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
    R = pose[:3, :3].astype(np.float64)
    cam = pose[:3, 3].astype(np.float64)
    ground_z = float(cam[2] - cam_height_m)
    K_inv = np.linalg.inv(K.astype(np.float64))

    def ray_ground(u: float, v: float) -> np.ndarray | None:
        d_cam = K_inv @ np.array([u, v, 1.0], dtype=np.float64)
        d_world = R @ d_cam
        if d_world[2] >= -1e-3:
            # Ray points above horizon; clamp slightly downward to estimate far-field direction
            d_world[2] = -0.055
        t = (ground_z - cam[2]) / d_world[2]
        if t <= 0:
            return None
        pt = cam + t * d_world
        horiz = math.hypot(pt[0] - cam[0], pt[1] - cam[1])
        if horiz < min_range_m:
            return None
        if horiz > max_range_m:
            scale = max_range_m / horiz
            pt[0] = cam[0] + (pt[0] - cam[0]) * scale
            pt[1] = cam[1] + (pt[1] - cam[1]) * scale
            pt[2] = ground_z
        return pt

    u_mid = 0.5 * (x1 + x2)
    # Bottom edge gives nearest ground boundary; slightly higher gives back depth estimate
    p_left = ray_ground(x1, y2)
    p_mid = ray_ground(u_mid, y2)
    p_right = ray_ground(x2, y2)
    valid = [p for p in (p_left, p_mid, p_right) if p is not None]
    if not valid:
        return None
    center = np.mean(valid, axis=0)
    # Build an oriented ground quad extending depth_pad_m away from camera
    view_dir = center[:2] - cam[:2]
    norm = float(np.linalg.norm(view_dir))
    if norm < 1e-3:
        return None
    fwd = view_dir / norm
    right_vec = np.array([-fwd[1], fwd[0]], dtype=np.float64)
    if p_left is not None and p_right is not None:
        half_w = max(2.0, min(12.0, 0.5 * float(np.linalg.norm(p_right[:2] - p_left[:2]))))
    else:
        half_w = 3.5
    front_c = center[:2]
    back_c = front_c + fwd * depth_pad_m
    quad = [
        (front_c - right_vec * half_w).tolist(),
        (front_c + right_vec * half_w).tolist(),
        (back_c + right_vec * half_w).tolist(),
        (back_c - right_vec * half_w).tolist(),
    ]
    hull = _convex_hull_2d(quad)
    return {
        "position_m": [round(float(center[0]), 2), round(float(center[1]), 2), round(ground_z, 2)],
        "footprint_xy": hull,
        "area_m2": polygon_area_m2(hull),
        "range_m": round(norm, 2),
    }


def confirm_construction_vlm(
    im: Image.Image,
    *,
    vlm_url: str = VLM_URL,
    timeout: int = 30,
) -> dict:
    """Ask local Qwen2.5-VL on an unboxed full frame whether a construction zone is visible."""
    img = im.convert("RGB").copy()
    w0, h0 = img.size
    img.thumbnail((896, 504), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    prompt = (
        "请仔细检查整张园区画面（包括中远景和草坪/绿篱后方的背景区域），"
        "判断是否存在施工、维修、土方/沙土堆放、成堆编织袋/建材或施工工程车作业场景。"
        "只输出一个JSON对象："
        "{\"has_construction\":true或false,"
        "\"bbox_norm\":[x1,y1,x2,y2](0到1归一化坐标，标出施工区域；无施工则为空数组),"
        "\"summary_zh\":\"1-2句客观中文描述施工区域的位置和可见施工要素\"}"
    )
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
        vlm_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"].strip()
    m = re.search(r"\{.*\}", content, re.S)
    parsed = {}
    if m:
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            parsed = {}
    box_px = None
    bn = parsed.get("bbox_norm")
    if isinstance(bn, list) and len(bn) == 4 and all(isinstance(v, (int, float)) for v in bn):
        # Handle either 0..1 normalized or 0..1000 Qwen-VL pixel coordinates
        scale_x = w0 if max(bn) <= 1.05 else (w0 / 1000.0 if max(bn) <= 1000 and w0 > 1000 else 1.0)
        scale_y = h0 if max(bn) <= 1.05 else (h0 / 1000.0 if max(bn) <= 1000 and h0 > 1000 else 1.0)
        x1, y1, x2, y2 = bn[0] * scale_x, bn[1] * scale_y, bn[2] * scale_x, bn[3] * scale_y
        if x2 > x1 + 10 and y2 > y1 + 10:
            box_px = [round(max(0.0, x1), 1), round(max(0.0, y1), 1), round(min(w0, x2), 1), round(min(h0, y2), 1)]
    return {
        "has_construction": bool(parsed.get("has_construction")),
        "bbox_xyxy": box_px,
        "summary_zh": str(parsed.get("summary_zh") or "").strip(),
        "raw": content,
    }


@dataclass
class ZoneObservation:
    frame_idx: int
    timestamp_s: float
    position_m: list[float]
    footprint_xy: list[list[float]]
    bbox_xyxy: list[float]
    clip_margin: float
    summary_zh: str


def _polygons_overlap_or_near(poly_a: list[list[float]], poly_b: list[list[float]], margin_m: float = 4.0) -> bool:
    if not poly_a or not poly_b:
        return False
    ax0, ax1 = min(p[0] for p in poly_a) - margin_m, max(p[0] for p in poly_a) + margin_m
    ay0, ay1 = min(p[1] for p in poly_a) - margin_m, max(p[1] for p in poly_a) + margin_m
    bx0, bx1 = min(p[0] for p in poly_b), max(p[0] for p in poly_b)
    by0, by1 = min(p[1] for p in poly_b), max(p[1] for p in poly_b)
    return not (ax1 < bx0 or bx1 < ax0 or ay1 < by0 or by1 < ay0)


class SceneZoneEventDetector:
    """Stateful keyframe detector that merges multi-view far-field construction sightings into 1 zone event."""

    def __init__(
        self,
        session_id: str,
        *,
        device: str = "cuda:0",
        clip_model=None,
        clip_preprocess=None,
        clip_tokenizer=None,
        margin_threshold: float = 0.015,
        keyframe_dist_m: float = 3.5,
        merge_radius_m: float = 16.0,
    ):
        self.session_id = session_id
        self.device = device
        self.margin_threshold = margin_threshold
        self.keyframe_dist_m = keyframe_dist_m
        self.merge_radius_m = merge_radius_m
        self._model = clip_model
        self._preprocess = clip_preprocess
        self._tokenizer = clip_tokenizer
        self._pos_feats = None
        self._neg_feats = None
        self._last_kf_xy: tuple[float, float] | None = None
        self.observations: list[ZoneObservation] = []

    def _ensure_clip(self):
        import torch
        if self._model is None:
            from memory_visual import Clip
            clip_wrap = Clip(device=self.device)
            self._model = clip_wrap.model
            self._preprocess = clip_wrap.transform
            self._tokenizer = clip_wrap.tokenize
        if self._pos_feats is None:
            with torch.inference_mode():
                p_tok = self._tokenizer(POS_PROMPTS).to(self.device)
                n_tok = self._tokenizer(NEG_PROMPTS).to(self.device)
                pf = self._model.encode_text(p_tok).float()
                nf = self._model.encode_text(n_tok).float()
                self._pos_feats = pf / pf.norm(dim=-1, keepdim=True)
                self._neg_feats = nf / nf.norm(dim=-1, keepdim=True)

    def should_scan(self, pose: np.ndarray) -> bool:
        if pose is None or not np.isfinite(pose).all():
            return False
        xy = (float(pose[0, 3]), float(pose[1, 3]))
        if self._last_kf_xy is None or math.hypot(xy[0] - self._last_kf_xy[0], xy[1] - self._last_kf_xy[1]) >= self.keyframe_dist_m:
            self._last_kf_xy = xy
            return True
        return False

    def score_frame(self, im: Image.Image) -> tuple[float, list[float]]:
        """Run 3x2 grid OpenCLIP screening (2-5 ms on GPU). Returns (best_margin, best_tile_box_px)."""
        import torch
        self._ensure_clip()
        w, h = im.size
        crops = extract_grid_crops(im)
        batch = torch.stack([self._preprocess(c) for c, _ in crops]).to(self._model.visual.conv1.weight)
        with torch.inference_mode():
            feats = self._model.encode_image(batch).float()
            feats = feats / feats.norm(dim=-1, keepdim=True)
            pos_sim = (feats @ self._pos_feats.T).max(dim=-1).values
            neg_sim = (feats @ self._neg_feats.T).max(dim=-1).values
            margins = (pos_sim - neg_sim).detach().cpu().tolist()
        best_i = max(range(len(margins)), key=lambda i: margins[i])
        nx1, ny1, nx2, ny2 = crops[best_i][1]
        return float(margins[best_i]), [round(nx1 * w, 1), round(ny1 * h, 1), round(nx2 * w, 1), round(ny2 * h, 1)]

    def process_keyframe(
        self,
        frame_idx: int,
        timestamp_s: float,
        im: Image.Image,
        K: np.ndarray,
        pose: np.ndarray,
        *,
        use_vlm: bool = True,
        force: bool = False,
        skip_scan_gate: bool = False,
    ) -> ZoneObservation | None:
        if not force and not skip_scan_gate and not self.should_scan(pose):
            return None
        margin, tile_box = self.score_frame(im)
        if not force and margin < self.margin_threshold:
            return None
        box = tile_box
        summary = "中远景区域检测到疑似施工与建材堆放场景。"
        if use_vlm:
            try:
                verdict = confirm_construction_vlm(im)
                if not verdict["has_construction"]:
                    return None
                if verdict["bbox_xyxy"]:
                    box = verdict["bbox_xyxy"]
                if verdict["summary_zh"]:
                    summary = verdict["summary_zh"]
            except Exception:
                # Fallback to CLIP tile if VLM service is offline
                pass
        proj = project_box_to_ground_footprint(box, K, pose)
        if proj is None:
            return None
        obs = ZoneObservation(
            frame_idx=frame_idx,
            timestamp_s=timestamp_s,
            position_m=proj["position_m"],
            footprint_xy=proj["footprint_xy"],
            bbox_xyxy=box,
            clip_margin=round(margin, 4),
            summary_zh=summary,
        )
        self.observations.append(obs)
        return obs

    def build_zone_events(self) -> list[dict]:
        """Cluster multi-view sightings into deduplicated large-area construction_zone events.

        Performs iterative transitive merging so overlapping or nested zone polygons
        (e.g. a 16 m² sub-sighting inside a 220 m² convex hull) are always unified.
        """
        clusters: list[list[ZoneObservation]] = [[o] for o in sorted(self.observations, key=lambda o: o.frame_idx)]
        changed = True
        while changed and len(clusters) > 1:
            changed = False
            i = 0
            while i < len(clusters):
                hull_i = _convex_hull_2d([pt for o in clusters[i] for pt in o.footprint_xy])
                cxi = sum(o.position_m[0] for o in clusters[i]) / len(clusters[i])
                cyi = sum(o.position_m[1] for o in clusters[i]) / len(clusters[i])
                j = i + 1
                while j < len(clusters):
                    hull_j = _convex_hull_2d([pt for o in clusters[j] for pt in o.footprint_xy])
                    cxj = sum(o.position_m[0] for o in clusters[j]) / len(clusters[j])
                    cyj = sum(o.position_m[1] for o in clusters[j]) / len(clusters[j])
                    if math.hypot(cxi - cxj, cyi - cyj) <= self.merge_radius_m or _polygons_overlap_or_near(hull_i, hull_j, margin_m=3.0):
                        clusters[i].extend(clusters.pop(j))
                        hull_i = _convex_hull_2d([pt for o in clusters[i] for pt in o.footprint_xy])
                        cxi = sum(o.position_m[0] for o in clusters[i]) / len(clusters[i])
                        cyi = sum(o.position_m[1] for o in clusters[i]) / len(clusters[i])
                        changed = True
                    else:
                        j += 1
                i += 1

        events = []
        for idx, cl in enumerate(clusters, 1):
            all_pts = [pt for o in cl for pt in o.footprint_xy]
            hull = _convex_hull_2d(all_pts)
            cx = round(sum(p[0] for p in hull) / max(1, len(hull)), 2)
            cy = round(sum(p[1] for p in hull) / max(1, len(hull)), 2)
            cz = round(sum(o.position_m[2] for o in cl) / len(cl), 2)
            best = max(cl, key=lambda o: o.clip_margin)
            events.append({
                "id": f"event:zone:{self.session_id}:construction:{idx:02d}",
                "session_id": self.session_id,
                "event_type": "construction_zone",
                "status": "observed",
                "activity_tag": "施工场景",
                "label": f"区域施工场景（约 {polygon_area_m2(hull):.0f} m²）",
                "summary_zh": best.summary_zh,
                "frame": best.frame_idx,
                "frame_start": min(o.frame_idx for o in cl),
                "frame_end": max(o.frame_idx for o in cl),
                "timestamp": min(o.timestamp_s for o in cl),
                "timestamp_end": max(o.timestamp_s for o in cl),
                "position": [cx, cy, cz],
                "footprint_xy": hull,
                "area_m2": polygon_area_m2(hull),
                "best_bbox_xyxy": best.bbox_xyxy,
                "evidence_frames": sorted({o.frame_idx for o in cl})[:8],
                "sightings": len(cl),
            })
        return events


class AsyncSceneZoneWorker:
    """Non-blocking background thread wrapper for SceneZoneEventDetector in run_realtime.py."""

    def __init__(
        self,
        session_id: str,
        camera_k: np.ndarray,
        *,
        device: str = "cuda:0",
        use_vlm: bool = True,
        keyframe_dist_m: float = 3.5,
    ):
        import queue
        import threading

        self.detector = SceneZoneEventDetector(
            session_id, device=device, keyframe_dist_m=keyframe_dist_m
        )
        self.camera_k = camera_k
        self.use_vlm = use_vlm
        self._queue: queue.Queue = queue.Queue(maxsize=16)
        self._stop = object()
        self.scanned_keyframes = 0
        self.dropped_keyframes = 0
        self._thread = threading.Thread(target=self._loop, name="scene-zone-worker", daemon=True)
        self._thread.start()

    def _loop(self):
        while True:
            item = self._queue.get()
            try:
                if item is self._stop:
                    return
                fidx, ts, rgb_arr, pose = item
                im = Image.fromarray(rgb_arr)
                self.detector.process_keyframe(
                    fidx, ts, im, self.camera_k, pose, use_vlm=self.use_vlm, skip_scan_gate=True
                )
                self.scanned_keyframes += 1
            except Exception:
                pass
            finally:
                self._queue.task_done()

    def submit(self, frame_idx: int, timestamp_s: float, rgb: np.ndarray, pose: np.ndarray) -> bool:
        if not self.detector.should_scan(pose):
            return False
        try:
            self._queue.put_nowait((frame_idx, timestamp_s, rgb.copy(), pose.copy()))
            return True
        except Exception:
            self.dropped_keyframes += 1
            return False

    def flush(self) -> list[dict]:
        self._queue.put(self._stop)
        self._queue.join()
        self._thread.join(timeout=30.0)
        return self.detector.build_zone_events()

