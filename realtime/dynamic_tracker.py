"""Within-session multi-object tracking (MOT) for movable objects and event deduplication.

Solves two core write-path defects shared by Phase-1 and cross-session pipelines:
1. Moving objects (e.g. blue carts pushed along a path) splitting into multiple
   static entities ("one object -> many entities") when matched only by static 3D distance.
2. Continuous activities being artificially sliced every 15s or duplicated across
   dynamic-motion and human-activity event branches.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

DYNAMIC_CLASSES = frozenset({"cart", "bicycle", "motorcycle", "car", "bus"})
MAX_SPEED_MPS = {
    "cart": 4.5,
    "bicycle": 9.0,
    "motorcycle": 14.0,
    "car": 18.0,
    "bus": 15.0,
}


def estimate_dominant_color(bgr: np.ndarray | None, bbox_xyxy: list[float] | tuple[float, ...]) -> str:
    """Fast (<0.2 ms) dominant color label inside the central 60% of a 2D box."""
    if bgr is None or bgr.size == 0 or len(bbox_xyxy) < 4:
        return "unknown"
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    cx1 = max(0, min(w - 1, int(round(x1 + 0.20 * bw))))
    cy1 = max(0, min(h - 1, int(round(y1 + 0.20 * bh))))
    cx2 = max(cx1 + 1, min(w, int(round(x2 - 0.20 * bw))))
    cy2 = max(cy1 + 1, min(h, int(round(y2 - 0.20 * bh))))
    patch = bgr[cy1:cy2, cx1:cx2]
    if patch.size == 0:
        return "unknown"
    if patch.shape[0] * patch.shape[1] > 1600:
        patch = cv2.resize(patch, (40, 40), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    sat_mask = (S >= 55) & (V >= 45)
    sat_ratio = float(sat_mask.mean())
    if sat_ratio >= 0.18:
        h_vals = H[sat_mask]
        bins = {
            "red": int(((h_vals <= 10) | (h_vals >= 170)).sum()),
            "yellow": int(((h_vals >= 15) & (h_vals <= 35)).sum()),
            "green": int(((h_vals >= 36) & (h_vals <= 85)).sum()),
            "blue": int(((h_vals >= 90) & (h_vals <= 135)).sum()),
        }
        best_color, best_cnt = max(bins.items(), key=lambda kv: kv[1])
        if best_cnt >= 0.30 * len(h_vals):
            return best_color
    v_med = float(np.median(V))
    if v_med < 65:
        return "black"
    if v_med > 190:
        return "white"
    return "silver"


def color_histogram(bgr: np.ndarray | None, bbox_xyxy: list[float] | tuple[float, ...]) -> np.ndarray | None:
    """Compact 24-bin HSV appearance descriptor for within-session Re-ID."""
    if bgr is None or bgr.size == 0 or len(bbox_xyxy) < 4:
        return None
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy[:4]]
    x1, y1 = max(0, min(w - 1, x1)), max(0, min(h - 1, y1))
    x2, y2 = max(x1 + 1, min(w, x2)), max(y1 + 1, min(h, y2))
    patch = bgr[y1:y2, x1:x2]
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [16], [0, 180]).flatten()
    s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten()
    vec = np.concatenate([h_hist, s_hist]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else None


@dataclass
class DynamicTrack:
    track_id: int
    class_name: str
    first_frame: int
    last_frame: int
    first_ts: float
    last_ts: float
    positions: list[list[float]] = field(default_factory=list)
    timestamps: list[float] = field(default_factory=list)
    frames: list[int] = field(default_factory=list)
    color_votes: dict[str, int] = field(default_factory=dict)
    hist_ema: np.ndarray | None = None
    best_conf: float = 0.0
    best_frame: int = 0
    best_box: list[float] = field(default_factory=list)

    def predicted_xy(self, ts: float) -> tuple[float, float]:
        if len(self.positions) < 2:
            return float(self.positions[-1][0]), float(self.positions[-1][1])
        # Use recent velocity over up to last 5 observations
        k = max(0, len(self.positions) - 5)
        dt_vel = max(1e-3, self.timestamps[-1] - self.timestamps[k])
        vx = (self.positions[-1][0] - self.positions[k][0]) / dt_vel
        vy = (self.positions[-1][1] - self.positions[k][1]) / dt_vel
        max_v = MAX_SPEED_MPS.get(self.class_name, 5.0)
        speed = math.hypot(vx, vy)
        if speed > max_v:
            scale = max_v / speed
            vx, vy = vx * scale, vy * scale
        dt = max(0.0, min(3.0, ts - self.last_ts))
        return float(self.positions[-1][0] + vx * dt), float(self.positions[-1][1] + vy * dt)

    @property
    def color(self) -> str:
        valid = {k: v for k, v in self.color_votes.items() if k != "unknown"}
        if not valid:
            return "unknown"
        return max(valid.items(), key=lambda kv: kv[1])[0]

    @property
    def displacement_m(self) -> float:
        if len(self.positions) < 2:
            return 0.0
        return round(
            math.hypot(self.positions[-1][0] - self.positions[0][0], self.positions[-1][1] - self.positions[0][1]),
            2,
        )

    @property
    def path_length_m(self) -> float:
        total = 0.0
        for a, b in zip(self.positions, self.positions[1:]):
            total += math.hypot(b[0] - a[0], b[1] - a[1])
        return round(total, 2)

    def add_observation(
        self,
        frame_idx: int,
        ts: float,
        pos_xyz: list[float],
        conf: float,
        box: list[float],
        color: str = "unknown",
        hist: np.ndarray | None = None,
    ) -> None:
        self.last_frame = frame_idx
        self.last_ts = ts
        self.frames.append(frame_idx)
        self.timestamps.append(ts)
        self.positions.append([round(float(v), 3) for v in pos_xyz[:3]])
        if color:
            self.color_votes[color] = self.color_votes.get(color, 0) + 1
        if hist is not None:
            if self.hist_ema is None:
                self.hist_ema = hist.copy()
            else:
                merged = 0.75 * self.hist_ema + 0.25 * hist
                norm = float(np.linalg.norm(merged))
                if norm > 1e-6:
                    self.hist_ema = merged / norm
        if conf >= self.best_conf:
            self.best_conf = float(conf)
            self.best_frame = frame_idx
            self.best_box = [round(float(v), 1) for v in box[:4]]

    def to_record(self, session_id: str) -> dict:
        # Subsample trajectory to at most ~40 evenly spaced XY points for compact storage
        pts = self.positions
        if len(pts) > 40:
            step = max(1, len(pts) // 40)
            traj = [[p[0], p[1]] for p in pts[::step]]
            if traj[-1] != [pts[-1][0], pts[-1][1]]:
                traj.append([pts[-1][0], pts[-1][1]])
        else:
            traj = [[p[0], p[1]] for p in pts]
        return {
            "track_id": self.track_id,
            "session_id": session_id,
            "class_name": self.class_name,
            "color": self.color,
            "num_obs": len(self.frames),
            "frame_start": self.first_frame,
            "frame_end": self.last_frame,
            "start_s": self.first_ts,
            "end_s": self.last_ts,
            "position_start": self.positions[0],
            "position_end": self.positions[-1],
            "displacement_m": self.displacement_m,
            "path_length_m": self.path_length_m,
            "trajectory_xy": traj,
            "best_frame": self.best_frame,
            "best_box": self.best_box,
            "best_conf": round(self.best_conf, 3),
        }


class DynamicObjectTracker:
    """Within-session MOT tracker for movable objects with Hungarian 1-to-1 matching."""

    def __init__(self, session_id: str, max_gap_s: float = 4.0, base_gate_m: float = 2.6):
        self.session_id = session_id
        self.max_gap_s = max_gap_s
        self.base_gate_m = base_gate_m
        self.active: dict[int, DynamicTrack] = {}
        self.settled: list[DynamicTrack] = []
        self._next_id = 1

    def update(self, frame_idx: int, ts: float, detections: list[dict], bgr: np.ndarray | None = None) -> list[int]:
        """Update with detections of shape {'class_name', 'position_m', 'conf', 'bbox_xyxy', 'color'?}."""
        dets = [d for d in detections if d.get("class_name") in DYNAMIC_CLASSES and d.get("position_m") is not None]
        if not dets:
            return []

        active_list = [tr for tr in self.active.values() if (ts - tr.last_ts) <= self.max_gap_s]
        det_colors = [
            d.get("color") or estimate_dominant_color(bgr, d.get("bbox_xyxy") or [])
            for d in dets
        ]
        det_hists = [
            d.get("hist") if d.get("hist") is not None else color_histogram(bgr, d.get("bbox_xyxy") or [])
            for d in dets
        ]

        matched_det_to_track: dict[int, DynamicTrack] = {}
        if active_list:
            INF = 1e6
            cost = np.full((len(active_list), len(dets)), INF, dtype=np.float64)
            for ti, tr in enumerate(active_list):
                px, py = tr.predicted_xy(ts)
                dt = max(0.0, ts - tr.last_ts)
                max_v = MAX_SPEED_MPS.get(tr.class_name, 5.0)
                gate = self.base_gate_m + min(max_v * dt, 10.0)
                for di, det in enumerate(dets):
                    if det["class_name"] != tr.class_name:
                        continue
                    pos = det["position_m"]
                    dist = math.hypot(float(pos[0]) - px, float(pos[1]) - py)
                    if dist > gate:
                        continue
                    # Appearance penalty/bonus
                    app_pen = 0.0
                    c_tr, c_det = tr.color, det_colors[di]
                    if c_tr != "unknown" and c_det != "unknown" and c_tr != c_det:
                        app_pen += 2.0
                    if tr.hist_ema is not None and det_hists[di] is not None:
                        sim = float(np.dot(tr.hist_ema, det_hists[di]))
                        app_pen += max(0.0, (0.65 - sim) * 3.0)
                    cost[ti, di] = dist + app_pen
            row_ind, col_ind = linear_sum_assignment(cost)
            for ti, di in zip(row_ind, col_ind):
                if cost[ti, di] < INF * 0.5:
                    matched_det_to_track[di] = active_list[ti]

        updated_ids = []
        for di, det in enumerate(dets):
            tr = matched_det_to_track.get(di)
            if tr is None:
                tr = DynamicTrack(
                    track_id=self._next_id,
                    class_name=det["class_name"],
                    first_frame=frame_idx,
                    last_frame=frame_idx,
                    first_ts=ts,
                    last_ts=ts,
                )
                self._next_id += 1
                self.active[tr.track_id] = tr
            tr.add_observation(
                frame_idx=frame_idx,
                ts=ts,
                pos_xyz=det["position_m"],
                conf=float(det.get("conf", 0.5)),
                box=det.get("bbox_xyxy") or [0, 0, 0, 0],
                color=det_colors[di],
                hist=det_hists[di],
            )
            updated_ids.append(tr.track_id)
        return updated_ids

    def pop_settled(self, current_ts: float, settle_gap_s: float = 3.0, min_obs: int = 3) -> list[dict]:
        """Settle tracks that have left the view for > settle_gap_s (supports 2-4s realtime emission)."""
        done_ids = [tid for tid, tr in self.active.items() if (current_ts - tr.last_ts) >= settle_gap_s]
        emitted = []
        for tid in done_ids:
            tr = self.active.pop(tid)
            if len(tr.frames) >= min_obs:
                self.settled.append(tr)
                emitted.append(tr.to_record(self.session_id))
        return emitted

    def flush_all(self, min_obs: int = 3) -> list[dict]:
        emitted = []
        for tid in sorted(list(self.active.keys())):
            tr = self.active.pop(tid)
            if len(tr.frames) >= min_obs:
                self.settled.append(tr)
                emitted.append(tr.to_record(self.session_id))
        return emitted


def _event_span(ev: dict) -> tuple[float, float]:
    t0 = float(ev.get("timestamp") or ev.get("start_s") or ev.get("event_time_s") or 0.0)
    t1 = float(ev.get("timestamp_end") or ev.get("end_s") or t0)
    if t1 <= t0 and ev.get("frame_start") is not None and ev.get("frame_end") is not None:
        df = max(0, int(ev["frame_end"]) - int(ev["frame_start"]))
        t1 = t0 + df * 0.1
    return (min(t0, t1), max(t0, t1))


def _event_pos(ev: dict) -> list[float] | None:
    p = ev.get("position") or ev.get("position_m")
    if isinstance(p, (list, tuple)) and len(p) >= 2:
        return [float(p[0]), float(p[1])]
    return None


def _event_entities(ev: dict) -> set[str]:
    ids = set()
    for key in ("entity_id", "related_entity_id", "native_node_id"):
        if ev.get(key):
            ids.add(str(ev[key]))
    for obj in ev.get("nearby_objects") or []:
        if isinstance(obj, dict) and obj.get("entity_id"):
            ids.add(str(obj["entity_id"]))
    return ids


def _looks_like_cart_event(ev: dict) -> bool:
    text = f"{ev.get('summary_zh', '')} {ev.get('label', '')} {ev.get('activity_tag', '')}"
    return any(w in text for w in ("手推车", "推车", "推着一辆蓝色的车", "推着蓝色的"))


def deduplicate_session_events(
    events: Iterable[dict],
    *,
    time_gap_s: float = 3.5,
    dist_m: float = 10.0,
) -> list[dict]:
    """Merge temporally overlapping or immediately adjacent duplicate events within the same session.

    Handles both:
    - Cross-branch overlap (e.g. dynamic-motion cart episode overlapping human-activity cart episode).
    - Consecutive slices of the same continuous interaction (e.g. pushing a cart for 150s).
    """
    ordered = sorted(events, key=lambda e: (_event_span(e)[0], int(e.get("frame_start") or e.get("frame") or 0)))
    merged: list[dict] = []
    for ev in ordered:
        t0, t1 = _event_span(ev)
        pos = _event_pos(ev)
        ents = _event_entities(ev)
        et = ev.get("event_type") or ""
        is_cart = _looks_like_cart_event(ev)

        target = None
        for cur in reversed(merged):
            ct0, ct1 = _event_span(cur)
            if t0 - ct1 > (35.0 if (is_cart and _looks_like_cart_event(cur)) else time_gap_s):
                if t0 - ct1 > max(35.0, time_gap_s):
                    break
                continue
            cet = cur.get("event_type") or ""
            # Never merge cross-session state changes with activities
            if et == "object_state_change" or cet == "object_state_change":
                continue
            # Allow a construction_zone to absorb overlapping/nearby human_activity (construction workers)
            zone_human_pair = (
                (et == "human_activity" and cet == "construction_zone")
                or (et == "construction_zone" and cet == "human_activity")
            )
            if zone_human_pair:
                cpos = _event_pos(cur)
                if pos is not None and cpos is not None and math.hypot(pos[0] - cpos[0], pos[1] - cpos[1]) <= 8.0 and (t0 <= ct1 + 5.0):
                    # Ensure surviving target keeps construction_zone type and footprint
                    if et == "construction_zone" and cet == "human_activity":
                        cur["event_type"] = "construction_zone"
                        for k in ("footprint_xy", "area_m2", "best_bbox_xyxy", "sightings"):
                            if ev.get(k) is not None:
                                cur[k] = ev[k]
                    target = cur
                    break
                continue
            if et == "construction_zone" or cet == "construction_zone":
                continue
            same_type = (et == cet) or (
                {et, cet} <= {"human_object_interaction", "dynamic_object_motion", "human_activity"}
                and (is_cart and _looks_like_cart_event(cur))
            )
            if not same_type:
                continue
            cpos = cur.get("position_end") or _event_pos(cur)
            cents = _event_entities(cur)
            shared_entity = bool(ents and cents and (ents & cents))
            eff_dist = 32.0 if (is_cart and _looks_like_cart_event(cur)) else dist_m
            close_in_space = (
                pos is not None
                and cpos is not None
                and math.hypot(pos[0] - cpos[0], pos[1] - cpos[1]) <= eff_dist
            )
            overlapping = t0 <= ct1
            if shared_entity or (is_cart and _looks_like_cart_event(cur) and (overlapping or close_in_space)) or (overlapping and close_in_space):
                target = cur
                break

        if target is None:
            copy = dict(ev)
            copy.setdefault("merged_event_ids", [copy.get("id")] if copy.get("id") else [])
            merged.append(copy)
            continue

        # Merge ev into target, preserving the wider span, richer description, and all evidence frames
        ct0, ct1 = _event_span(target)
        new_t0, new_t1 = min(ct0, t0), max(ct1, t1)
        if "timestamp" in target or "timestamp" in ev:
            target["timestamp"] = new_t0
            target["timestamp_end"] = new_t1
        if "start_s" in target or "start_s" in ev:
            target["start_s"] = new_t0
            target["end_s"] = new_t1
        target["duration_s"] = round(max(0.1, new_t1 - new_t0), 1)
        fs = [int(x) for x in (target.get("frame_start"), ev.get("frame_start")) if x is not None]
        fe = [int(x) for x in (target.get("frame_end"), ev.get("frame_end")) if x is not None]
        if fs:
            target["frame_start"] = min(fs)
        if fe:
            target["frame_end"] = max(fe)
        target["frame_count"] = int(target.get("frame_count") or 0) + int(ev.get("frame_count") or 0)
        if ev.get("position_end"):
            target["position_end"] = ev["position_end"]
        elif ev.get("position"):
            target["position_end"] = ev["position"]
        if target.get("position") and target.get("position_end"):
            target["displacement_m"] = round(
                math.hypot(
                    float(target["position_end"][0]) - float(target["position"][0]),
                    float(target["position_end"][1]) - float(target["position"][1]),
                ),
                2,
            )
        if et == "human_object_interaction":
            target["event_type"] = "human_object_interaction"
        if len(str(ev.get("summary_zh") or "")) > len(str(target.get("summary_zh") or "")):
            target["summary_zh"] = ev["summary_zh"]
        ev_frames = sorted(set((target.get("evidence_frames") or []) + (ev.get("evidence_frames") or [])))
        if ev_frames:
            target["evidence_frames"] = ev_frames[:12]
        if ev.get("id"):
            target.setdefault("merged_event_ids", []).append(ev["id"])
    return merged


def detect_person_anchored_blue_carts(
    bgr: np.ndarray,
    person_boxes: list[list[float]],
) -> list[list[float]]:
    """Detect ground-level vivid-blue handcarts anchored to nearby persons' lower bodies.

    Filters out tall streetlight poles (aspect ratio / sky band) and muted blue worker
    shirts (upper torso exclusion + high-saturation cobalt threshold). Returns merged
    [x1, y1, x2, y2, area] boxes.
    """
    if bgr is None or bgr.size == 0 or not person_boxes:
        return []
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = (
        (hsv[:, :, 0] >= 95)
        & (hsv[:, :, 0] <= 116)
        & (hsv[:, :, 1] >= 145)
        & (hsv[:, :, 2] >= 85)
    ).astype(np.uint8) * 255
    mask[: int(h * 0.24), :] = 0
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    raw = []
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if area < 65 or bw < 8 or bh < 6:
            continue
        ar = bh / max(1, bw)
        if ar > 1.7 or ar < 0.18:
            continue
        cx, cy = x + bw * 0.5, y + bh * 0.5
        near_person = False
        for px1, py1, px2, py2 in person_boxes:
            pw, ph = px2 - px1, py2 - py1
            if (px1 <= cx <= px2) and (cy < py1 + ph * 0.50):
                continue
            if (px1 - max(35.0, pw * 1.4) <= cx <= px2 + max(35.0, pw * 1.4)) and (
                py1 + ph * 0.42 <= cy <= py2 + max(28.0, ph * 0.38)
            ):
                near_person = True
                break
        if near_person:
            raw.append([float(x), float(y), float(x + bw), float(y + bh), float(area)])

    merged: list[list[float]] = []
    for b in sorted(raw, key=lambda r: -r[4]):
        placed = False
        for m in merged:
            gx = max(0.0, max(b[0] - m[2], m[0] - b[2]))
            gy = max(0.0, max(b[1] - m[3], m[1] - b[3]))
            if gx <= 12.0 and gy <= 10.0 and (max(b[2], m[2]) - min(b[0], m[0])) <= 1.8 * max(b[2] - b[0], m[2] - m[0]):
                m[0] = min(m[0], b[0])
                m[1] = min(m[1], b[1])
                m[2] = max(m[2], b[2])
                m[3] = max(m[3], b[3])
                m[4] += b[4]
                placed = True
                break
        if not placed:
            merged.append(b)
    return merged


def project_dynamic_box_3d(
    box_xyxy: list[float],
    depth_img: np.ndarray | None,
    K_inv: np.ndarray,
    pose: np.ndarray,
    *,
    cam_height_m: float = 1.35,
    max_depth_m: float = 12.0,
    max_ray_range_m: float = 32.0,
) -> list[float] | None:
    """Estimate 3D master coordinates for a dynamic ground object using RGB-D + ground-plane fallback."""
    if pose is None or not np.isfinite(pose).all() or len(box_xyxy) < 4:
        return None
    x1, y1, x2, y2 = [float(v) for v in box_xyxy[:4]]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    R = pose[:3, :3].astype(np.float64)
    cam = pose[:3, 3].astype(np.float64)
    ground_z = float(cam[2] - cam_height_m)

    if depth_img is not None and depth_img.size > 0:
        h, w = depth_img.shape[:2]
        ix1 = max(0, int(x1 + 0.15 * (x2 - x1)))
        iy1 = max(0, int(y1 + 0.15 * (y2 - y1)))
        ix2 = min(w, int(x2 - 0.15 * (x2 - x1)))
        iy2 = min(h, int(y2 - 0.15 * (y2 - y1)))
        patch = depth_img[iy1:iy2, ix1:ix2]
        if patch.size > 0:
            d = patch.astype(np.float64) / (1000.0 if patch.dtype == np.uint16 else 1.0)
            valid = d[(d >= 1.2) & (d <= max_depth_m)]
            if len(valid) >= max(8, 0.20 * patch.size):
                z_cam = float(np.median(valid))
                p_w = R @ ((K_inv @ np.array([cx, cy, 1.0])) * z_cam) + cam
                if abs(p_w[2] - ground_z) <= 1.2:
                    return [float(p_w[0]), float(p_w[1]), float(p_w[2])]

    d_w = R @ (K_inv @ np.array([cx, y2, 1.0]))
    if d_w[2] >= -0.02:
        return None
    t = (ground_z - cam[2]) / d_w[2]
    if t <= 0:
        return None
    p_w = cam + t * d_w
    horiz = math.hypot(p_w[0] - cam[0], p_w[1] - cam[1])
    if horiz < 1.5 or horiz > max_ray_range_m:
        return None
    return [float(p_w[0]), float(p_w[1]), float(ground_z)]
