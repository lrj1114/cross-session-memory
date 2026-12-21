"""Online vehicle passages. Keep image detections independent of the static depth mask.

An observation is a sighting from the robot, not a claimed GPS fix on the vehicle.
The motion test uses calibrated rays, compensating for both camera rotation and
translation. Estimated range is only a nuisance parameter in that test.
"""

from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from activity.common import normalized_event, rgb_path, workspace_path

VEHICLE_EVENTS = {"dynamic_object_motion", "vehicle_sighting"}
LABEL = {
    "bus": "大巴",
    "car": "机动车",
    "truck": "货车",
    "motorcycle": "摩托车",
    "bicycle": "自行车",
}
HEIGHT = {"bus": 3.2, "car": 1.65, "truck": 2.7, "motorcycle": 1.35, "bicycle": 1.4}


def _wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def _overlap(a, b):
    x, y, r, d = a
    u, v, s, t = b
    inter = max(0, min(r, s) - max(x, u)) * max(0, min(d, t) - max(y, v))
    return inter / max(1, min((r - x) * (d - y), (s - u) * (t - v)))


def vehicle_boxes(rows):
    """Class-agnostic suppression of competing bus/truck/car labels on one box."""
    boxes = []
    for row in sorted(rows, key=lambda r: -r["confidence"]):
        cls, box = row["class_name"], row["bbox_xyxy"]
        x, y, r, d = box
        if (
            cls not in LABEL
            or not all(math.isfinite(v) for v in box)
            or r - x < 10
            or d - y < 12
            or row["confidence"] < (0.1 if cls == "bus" else 0.18)
        ):
            continue
        if any(_overlap(box, b["bbox_xyxy"]) > 0.72 for b in boxes):
            continue
        boxes.append(row)
    return boxes


@dataclass
class Observation:
    frame: int
    ts: float
    box: dict
    observer: list | None
    angle: float | None
    scale: float
    clipped: bool

    @property
    def cls(self):
        return self.box["class_name"]

    @property
    def score(self):
        return self.box["confidence"]

    @property
    def xyxy(self):
        return self.box["bbox_xyxy"]

    @property
    def center(self):
        x, y, r, d = self.xyxy
        return ((x + r) / 2, (y + d) / 2)


@dataclass
class Track:
    key: int
    obs: list[Observation] = field(default_factory=list)

    def cost(self, new, focal):
        old = self.obs[-1]
        dt = new.ts - old.ts
        bus = new.cls == "bus"
        # Crossing a line of cars must not turn the bus into a parked car.
        if bus != (old.cls == "bus"):
            return None
        if dt > (1.65 if bus else 0.85):
            return None
        if new.cls != old.cls and {new.cls, old.cls} - {"car", "bus", "truck"}:
            return None
        ratio = abs(math.log(old.scale / new.scale))
        if ratio > (0.95 if bus else 0.58) + min(0.5, dt):
            return None
        if not bus and not (old.clipped or new.clipped):
            widths = [o.xyxy[2] - o.xyxy[0] for o in (old, new)]
            if max(widths) > min(widths) * (1.75 + dt):
                return None
        if old.angle is None or new.angle is None:
            diff = math.dist(old.center, new.center) / focal
            gate = 0.11 + old.scale * 0.45
        else:
            diff = abs(_wrap(new.angle - old.angle))
            gate = (
                0.023
                + min(0.17, old.scale * (0.64 if bus else 0.32))
                + dt * (0.32 if bus else 0.15)
            )
            if (
                not bus
                and dt <= 0.33
                and diff > max(0.03 + dt * 0.04, old.scale)
                and not _overlap(old.xyxy, new.xyxy)
                and math.dist(old.center, new.center) > old.xyxy[2] - old.xyxy[0]
            ):
                return None
            # Nearby pixels can bridge a global pose relock. Limit this fallback
            # to adjacent frames and substantially overlapping boxes.
            if dt <= 0.25 and _overlap(old.xyxy, new.xyxy) > 0.48:
                diff = min(diff, math.dist(old.center, new.center) / focal)
        if diff > gate:
            return None
        return diff / gate + 0.58 * ratio + 0.24 * dt + 0.26 * (old.cls != new.cls)


def _motion(obs, cls):
    """Find sustained motion relative to the ground, not just image drift.

    Medians across small groups suppress jitter. For a stationary vehicle, camera
    translation perpendicular to the old ray cancels the change of bearing times
    range. Require the residual to survive plausible range error, and several
    independent steps in the same direction. Ignore truncated boxes for scale.
    """
    pts = [o for o in obs if o.angle is not None and not o.clipped and o.score >= 0.2]
    if len(pts) < 8:
        return None
    windows = []
    # Non-overlapping temporal bins independent of video frame rate.
    bins = defaultdict(list)
    for o in pts:
        bins[int((o.ts - pts[0].ts) / 0.4)].append(o)
    for part in bins.values():
        mid = part[len(part) // 2]
        angle = mid.angle + float(np.median([_wrap(o.angle - mid.angle) for o in part]))
        windows.append(
            (mid, angle, HEIGHT[cls] / float(np.median([o.scale for o in part])))
        )
    found = []
    for j, (end, b, dist) in enumerate(windows):
        for span in (5, 9, 14):
            i = j - span
            if i < 0:
                continue
            start, a, first_range = windows[i]
            dt = end.ts - start.ts
            if dt > span * 0.8 or dt < 1.5 or dist > 95:
                continue
            delta = _wrap(b - a)
            direction = 1 if delta >= 0 else -1
            steps = [
                _wrap(windows[n + 1][1] - windows[n][1]) * direction
                for n in range(i, j)
            ]
            dx, dy = (end.observer[k] - start.observer[k] for k in (0, 1))
            cam_shift = math.hypot(dx, dy)
            if cam_shift > 3.5 * dt:
                continue
            lateral = (dy * math.cos(a) - dx * math.sin(a)) * direction
            travel = abs(math.sin(delta)) * min(dist, first_range)
            if (
                abs(delta) > math.radians(6)
                and sum(s > 0.003 for s in steps) >= span * 0.6
                and max(steps) < abs(delta) * 0.56
                and sum(map(abs, steps)) < abs(delta) * 1.55
                and travel + min(0, lateral) - 0.3 * cam_shift > max(3.5, 1.0 * dt)
                and travel / dt < 25
                and max(dist, first_range) < min(dist, first_range) * 1.67
            ):
                found.append((start, end))
                break
            # Head-on motion can have nearly constant bearing. Use coherent
            # scale changes only if they greatly exceed the robot's own travel.
            scales = [windows[n][2] for n in range(i, j + 1)]
            sign = 1 if dist > first_range else -1
            dr = [(v - u) * sign for u, v in itertools.pairwise(scales)]
            if (
                span >= 9
                and max(scales) < 70
                and abs(delta) < 0.14
                and sum(
                    (w.xyxy[2] - w.xyxy[0]) > 1.06 * (w.xyxy[3] - w.xyxy[1])
                    for w, _, _ in windows[i : j + 1]
                )
                >= span * 0.67
                and abs(dist - first_range)
                > max(9, cam_shift * 2 + 4, 0.4 * min(scales))
                and sum(x > 0.15 for x in dr) >= span * 0.78
                and max(dr) < abs(dist - first_range) * 0.4
            ):
                found.append((start, end))
                break
            # When stopped, a map relock can introduce a sudden yaw jump.
            # Require sustained crossing in both pixels and corrected bearings.
            pixels = [w.center[0] for w, _, _ in windows[i : j + 1]]
            px_shift = pixels[0] - pixels[-1]
            if (
                cam_shift < 0.25
                and abs(delta) > 0.155
                and px_shift * direction > 125
                and sum((u - v) * direction > 4 for u, v in itertools.pairwise(pixels))
                >= span * 0.8
                and abs(delta)
                < 1.8 * abs(px_shift) * start.scale / (start.xyxy[3] - start.xyxy[1])
            ):
                found.append((start, end))
                break
    if not found or (len(found) < 3 and cls == "bus"):
        return None
    # The same passage can include a stop or disappear behind trees.
    # Retain gaps rather than charging the entire time to movement.
    intervals = []
    for start, end in sorted((a.ts, b.ts) for a, b in found):
        if intervals and start <= intervals[-1][1]:
            intervals[-1][1] = max(end, intervals[-1][1])
        else:
            intervals.append([start, end])
    return intervals


def _relative_flow(prev, cur, box):
    """Direction of strong horizontal motion relative to the surrounding background."""
    import cv2

    x, y, r, b = map(round, box)
    h = b - y
    pad = int(h * 1.4)
    mask = np.zeros_like(prev)
    mask[max(y - pad, 0) : b + pad, max(x - pad, 0) : r + pad] = 255
    pts = cv2.goodFeaturesToTrack(prev, 500, 0.004, 5, mask=mask)
    if pts is None:
        return 0
    pts = pts[:, 0, :]
    nxt, ok, err = cv2.calcOpticalFlowPyrLK(prev, cur, pts, None)
    rev, valid, _ = cv2.calcOpticalFlowPyrLK(cur, prev, nxt, None)
    keep = (
        (ok[:, 0] == 1)
        & (valid[:, 0] == 1)
        & (err[:, 0] < 20)
        & (np.linalg.norm(pts - rev, axis=1) < 1.5)
    )
    pts, nxt = pts[keep], nxt[keep]
    u, v = pts.T
    inside = (u > x) & (u < r) & (v > y) & (v < b)
    outside = (
        (u < x - 0.2 * h) | (u > r + 0.2 * h) | (v < y - 0.2 * h) | (v > b + 0.2 * h)
    )
    if outside.sum() < 10 or inside.sum() < 8:
        return 0
    affine, _ = cv2.estimateAffinePartial2D(
        pts[outside], nxt[outside], ransacReprojThreshold=2.5
    )
    if affine is None:
        return 0
    dx = (nxt[:, 0] - (pts @ affine[0, :2] + affine[0, 2])) / h
    if np.median(abs(dx[outside])) > 0.035:
        return 0
    direction = int(np.sign(np.median(dx[inside])))
    if abs(np.median(dx[inside])) > 0.08 and (dx[inside] * direction > 0.08).sum() >= 8:
        return direction
    return 0


def _edge_motion(obs, dataset):
    """For short clipped tracks, verify three consecutive steps using already received RGB."""
    if (
        len(obs) < 4
        or obs[-1].ts - obs[0].ts >= 4
        or sum(o.clipped for o in obs) < len(obs) / 2
        or sum(o.score > 0.6 and o.clipped for o in obs) < 2
    ):
        return None
    import cv2

    streak = direction = 0
    for i, (a, b) in enumerate(itertools.pairwise(obs)):
        if (
            b.frame != a.frame + 1
            or b.ts - a.ts > 0.25
            or a.score < 0.4
            or a.xyxy[3] - a.xyxy[1] < 45
        ):
            streak = 0
            continue
        paths = [rgb_path(dataset, o.frame) for o in (a, b)]
        if not all(path.is_file() for path in paths):
            return None
        images = [cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) for path in paths]
        if any(im is None for im in images):
            return None
        step = _relative_flow(*images, a.xyxy)
        streak = (streak + 1 if direction == step else 1) if step else 0
        direction = step
        if streak == 3:
            return [[obs[i - 2].ts, b.ts]]
    return None


def _classify(track, dataset=None):
    votes = Counter()
    for o in track.obs:
        votes[o.cls] += o.score**2
    cls = max(votes, key=votes.get)
    obs = track.obs
    good = [o for o in obs if o.score >= (0.45 if cls == "bus" else 0.32)]
    if (
        len(good) < 3
        or not any(o.observer for o in obs)
        or max(o.score for o in good) < (0.72 if cls == "bus" else 0.5)
    ):
        return None
    if cls == "bus" and not any(o.score > 0.72 and not o.clipped for o in good):
        return None
    motion = _motion(obs, cls)
    if not motion and cls in {"car", "truck"} and dataset:
        motion = _edge_motion(obs, dataset)
        if motion:
            return cls, obs, motion
    if not motion and cls != "bus":
        return None
    if motion and cls != "bus":
        # Avoid attributing minutes of unrelated approach to a late moving
        # target when its tiny box previously overlapped a parked vehicle.
        obs = [o for o in obs if motion[0][0] - 1 <= o.ts <= motion[-1][1] + 1]
    return cls, obs, motion


def _same_pass(a, b):
    """Can a broken bus track be bridged through occlusion or a partial box?

    Require a moving section, consistent direction and plausible angular size.
    Never absorb a second bus with simultaneous, distinct observations.
    """
    left, right = a[2], b[2]
    gap = right[0].ts - left[-1].ts
    if not (a[3] or b[3]) or gap < 0 or gap > 3.2:
        return False
    if gap == 0 and min(left[-1].score, right[0].score) > 0.35:
        return False
    x, y = left[-1], right[0]
    if x.angle is None or y.angle is None or not 0.32 < x.scale / y.scale < 3.1:
        return False
    turn = _wrap(y.angle - x.angle)
    if abs(turn) > 0.23 + gap * 0.17:
        return False
    directions = []
    for block in (left, right):
        angles = [o.angle for o in block if o.angle is not None and o.score >= 0.25]
        if len(angles) < 3:
            return False
        directions.append(_wrap(angles[-1] - angles[0]))
    sign = 1 if max(directions, key=abs) >= 0 else -1
    return (
        min(v * sign for v in [turn, *directions]) > -0.06
        and max(map(abs, directions)) > 0.12
    )


def _episodes(tracks):
    """Join compatible broken passages first. Group only overlapping sightings."""
    buses = []
    for item in sorted(tracks, key=lambda row: row[2][0].frame):
        key, cls, obs, motion = item
        if cls != "bus":
            yield item
            continue
        candidates = [i for i, old in enumerate(buses) if _same_pass(old, item)]
        if len(candidates) != 1:
            buses.append(item)
            continue
        i = candidates[0]
        old_key, _, old, previous = buses[i]
        if old[-1].frame == obs[0].frame:
            if old[-1].score >= obs[0].score:
                obs = obs[1:]
            else:
                old = old[:-1]
        intervals = (previous or []) + (motion or [])
        buses[i] = old_key, cls, old + obs, intervals
    sightings = []
    for key, cls, obs, motion in buses:
        if motion:
            yield key, cls, obs, motion
        elif sightings and obs[0].ts <= sightings[-1][2] + 1.65:
            sightings[-1][1].extend(obs)
            sightings[-1][2] = max(sightings[-1][2], obs[-1].ts)
        else:
            sightings.append([key, list(obs), obs[-1].ts])
    for key, obs, _ in sightings:
        yield key, "bus", obs, None


def _extend_bus(obs, weak):
    """A partial bus sometimes switches to truck. Only extend an established bus at its ends."""
    result = list(obs)
    for side in (-1, 1):
        anchor = obs[0 if side < 0 else -1]
        edge = anchor
        for i in range(1, 13):
            options = [
                o
                for o in weak.get(anchor.frame + side * i, ())
                if o.angle is not None
                and edge.angle is not None
                and abs(o.ts - edge.ts) < 0.4
                and abs(_wrap(o.angle - edge.angle))
                < 0.025 + abs(o.ts - edge.ts) * 0.08
                and abs(math.log(o.scale / edge.scale)) < 0.35
            ]
            if len(options) == 1:
                edge = options[0]
                result.append(edge)
    return sorted(result, key=lambda o: o.frame)


def _event(sid, dataset, key, cls, obs, motion):
    by_frame = defaultdict(list)
    for o in sorted(obs, key=lambda x: x.frame):
        by_frame[o.frame].append(o)
    first, last = min(by_frame), max(by_frame)

    # Count only non-overlapping, confident detections observed together.
    def visible(frame):
        return [o for o in by_frame[frame] if o.score >= 0.55 and not o.clipped]

    def quality(frame):
        candidates = by_frame[frame]
        return (
            len(visible(frame)),
            max(o.score + min(0.25, o.scale) - 0.4 * o.clipped for o in candidates),
        )

    best = max((f for f, group in by_frame.items() if group[0].observer), key=quality)
    frames = list(by_frame)
    samples = {first, best, last}
    if motion:
        endpoints = {t for interval in motion for t in interval}
        samples.update(o.frame for o in obs if o.ts in endpoints)
    for section in np.array_split(frames, min(4, len(frames))):
        samples.add(int(max(section, key=quality)))
    views = []
    for f in sorted(samples, key=lambda x: (x != best, x)):
        group = visible(f) or [max(by_frame[f], key=lambda o: o.score)]
        views.append(
            {
                "frame": f,
                "timestamp": group[0].ts,
                "position": group[0].observer,
                "position_source": "camera_observer",
                "boxes": [o.box for o in group],
                "evidence_path": workspace_path(rgb_path(dataset, f)),
            }
        )
    peak = len(visible(best)) or 1
    path = [
        {"frame": f, "timestamp": items[0].ts, "position": items[0].observer}
        for f, items in by_frame.items()
        if items[0].observer
    ]
    start, end = by_frame[first][0].ts, by_frame[last][0].ts
    tag = LABEL[cls] + ("行驶经过" if motion else "可见")
    text = (
        f"多帧观测到{LABEL[cls]}行驶，已补偿相机自身运动。"
        if motion
        else f"同一画面可见{peak}辆大巴，未确认行驶，不计入通行次数。"
    )
    text += " 地图标记为机器人观测点，观测起止之间可能有遮挡。"
    event_id = f"vehicle:{key:06d}"
    paths = [v["evidence_path"] for v in views]
    meta = {
        "id": event_id,
        "frame": best,
        "frame_start": first,
        "frame_end": last,
        "timestamp": start,
        "timestamp_end": end,
        "duration_s": round(end - start, 3),
        "boxes": views[0]["boxes"],
        "position": views[0]["position"],
        "position_source": "camera_observer",
        "frame_count": len(frames),
        "vehicle_type": cls,
        "activity_tag": tag,
        "max_visible": peak,
        "observation_path": path,
        "evidence_paths": paths,
        "evidence_views": views,
        "evidence_frames": [v["frame"] for v in views],
        "max_conf": max(o.score for o in obs),
    }
    if motion:
        meta.update(
            motion_start_s=motion[0][0],
            motion_end_s=motion[-1][1],
            motion_segments=motion,
        )
    return normalized_event(
        sid,
        event_id,
        "dynamic_object_motion" if motion else "vehicle_sighting",
        meta["position"],
        text,
        paths,
        meta["max_conf"],
        meta,
    )


class VehiclePassages:
    """Short-gap, one-to-one angular tracking; publish revisions during the visit."""

    def __init__(self, session_id, dataset, k, width, height):
        self.sid, self.dataset = session_id, Path(dataset)
        self.inv = np.linalg.inv(k)
        self.focal = float(k[1, 1])
        self.width, self.height = width, height
        self.active = []
        self.closed = []
        self.weak_trucks = defaultdict(list)
        self.serial = 0

    def observe(self, frame, ts, pose, boxes):
        pending = []
        for tr in self.active:
            if ts - tr.obs[-1].ts > 1.65:
                candidate = _classify(tr, self.dataset)
                if candidate:
                    self.closed.append((tr.key, *candidate))
            else:
                pending.append(tr)
        self.active = pending
        if not boxes:
            return
        current = []
        for box in boxes:
            x, y, r, b = box["bbox_xyxy"]
            clipped = min(x, y, self.width - r, self.height - b) < 3
            vec = self.inv @ [(x + r) * 0.5, (y + b) * 0.5, 1.0]
            angle = observer = None
            if pose is not None:
                ray = pose[:3, :3] @ vec
                angle = math.atan2(ray[1], ray[0])
                observer = pose[:3, 3].round(3).tolist()
            current.append(
                Observation(
                    frame,
                    ts,
                    box,
                    observer,
                    angle,
                    (b - y) / (self.focal * math.hypot(1.0, vec[0])),
                    clipped,
                )
            )
            if box["class_name"] == "truck" and box["confidence"] <= 0.6:
                self.weak_trucks[frame].append(current[-1])
        costs = np.full((len(pending), len(current)), 1e4)
        for i, tr in enumerate(pending):
            for j, o in enumerate(current):
                c = tr.cost(o, self.focal)
                if c is not None:
                    costs[i, j] = c
        assigned = set()
        for i, j in zip(*linear_sum_assignment(costs)):
            if costs[i, j] < 1.45:
                pending[i].obs.append(current[j])
                assigned.add(j)
        for j, o in enumerate(current):
            if j not in assigned:
                self.serial += 1
                self.active.append(Track(self.serial, [o]))

    def events(self, *, final=False):
        tracks = list(self.closed)
        for tr in self.active:
            candidate = _classify(tr, self.dataset if final else None)
            if candidate:
                tracks.append((tr.key, *candidate))
        result = []
        for key, cls, obs, motion in _episodes(tracks):
            if cls == "bus" and motion:
                obs = _extend_bus(obs, self.weak_trucks)
            result.append(_event(self.sid, self.dataset, key, cls, obs, motion))
        return sorted(result, key=lambda e: e["event_time_s"])
