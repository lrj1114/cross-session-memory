"""Measure ground-cover support separately in each native RGB-D recording.

A native node's history stores frame numbers, not a box for every frame.
Only boxes measured on that exact image may supply evidence. Never copy a
reference rectangle into the other views, or sample a later recording.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.distance import pdist
from workspace_paths import HERE


class Camera:
    def __init__(self, root, transform):
        self.root = root
        camera = json.loads((root / "camera_info.json").read_bytes())
        self.k = np.array(camera["intrinsics"])
        self.inv = np.linalg.inv(self.k)
        self.w, self.h = camera["width"], camera["height"]
        self.poses = np.array(transform) @ np.loadtxt(root / "pose/poses.txt").reshape(-1, 4, 4)

    def measure(self, frame, box, depth=None):
        """Depth-supported ground footprint. Reject vertical and nonplanar targets."""
        x, y, r, b = box
        if not (0 <= x < r <= self.w and 0 <= y < b <= self.h and 0 <= frame < len(self.poses)):
            return None
        if depth is None:
            path = self.root / f"depth/{frame:06d}.npy"
            if not path.exists():
                return None
            depth = np.load(path, mmap_mode="r")
        step = max(1, int(math.sqrt((r - x) * (b - y) / 1200)))
        u, v = np.mgrid[x:r:step, y:b:step].reshape(2, -1)
        z = depth[v, u]
        valid = (z > 0.35) & (z < 16)
        if valid.sum() < max(32, 0.4 * len(z)):
            return None
        cam = self.poses[frame]

        def rays(uv):
            return np.c_[uv, np.ones(len(uv))] @ self.inv.T @ cam[:3, :3].T

        heights = (rays(np.c_[u[valid], v[valid]])[:, 2] * z[valid]) + cam[2, 3]
        level = float(np.median(heights))
        mad = float(np.median(np.abs(heights - level)))
        if mad > 0.055 or not 0.6 < cam[2, 3] - level < 2.5:
            return None
        vec = rays([[x, y], [r, y], [r, b], [x, b], [(x + r) / 2, (y + b) / 2]])
        if not np.all(vec[:, 2] < -0.05):
            return None
        pts = cam[:3, 3] + vec * ((level - cam[2, 3]) / vec[:, 2:])
        return dict(
            frame=frame,
            box=box,
            center=pts[-1].round(5).tolist(),
            corners=pts[:4].round(5).tolist(),
            mad=round(mad, 4),
            clipped=min(x, y, self.w - r, self.h - b) <= 3,
        )

    def project(self, frame, xyz):
        cam = self.poses[frame]
        uvw = ((np.array(xyz) - cam[:3, 3]) @ cam[:3, :3]) @ self.k.T
        if np.any(uvw[..., 2] <= 0.2):
            return None
        return uvw[..., :2] / uvw[..., 2:]


def ground_rows(db, sid):
    rows = []
    for row in db.execute(
        """SELECT o.* FROM entity_observations o JOIN entities e USING(entity_id)
        WHERE o.session_id=? AND e.class_name='drain_grate' AND o.observation_kind='seen'
        AND o.status_after!='archived' AND NOT EXISTS (
        SELECT 1 FROM entity_observations h WHERE h.session_id=o.session_id
        AND h.entity_id=o.entity_id AND h.status_after='archived') ORDER BY o.rowid""",
        (sid,),
    ):
        obj = dict(row)
        info = json.loads(row["evidence_json"])
        if info.get("reviewed_same_entity") and row["native_dsg_id"] != info.get(
            "review_preferred_native_id"
        ):
            continue
        if not row["bbox_2d"] or not row["source_frame_path"]:
            continue
        obj["frame"] = int(Path(row["source_frame_path"]).stem)
        obj["box"] = json.loads(row["bbox_2d"])
        obj["frames"] = sorted(set(info.get("frames_sampled", [])) | {obj["frame"]})
        rows.append(obj)
    return rows


def detections(camera, rows, device, weights=HERE / "models/yolo11n_park_p1.pt"):
    """Look for intact covers in the native visibility intervals, independent of old IDs."""
    from ultralytics import YOLO

    model = YOLO(str(weights))
    frames = sorted({f for o in rows for f in o["frames"] if 0 <= f < len(camera.poses)})
    result = []
    for start in range(0, len(frames), 16):
        files = {i: camera.root / f"rgb/{i:06d}.png" for i in frames[start : start + 16]}
        batch = {i: cv2.imread(str(p)) for i, p in files.items() if p.is_file()}
        batch = {i: b for i, b in batch.items() if b is not None}
        if not batch:
            continue
        preds = model.predict(list(batch.values()), conf=0.20, imgsz=640, verbose=False, device=device)
        for f, pred in zip(batch, preds, strict=True):
            for x, y, r, b, score, category in pred.boxes.data.cpu().tolist():
                if pred.names[int(category)] != "drain_grate":
                    continue
                obs = camera.measure(f, list(map(round, (x, y, r, b))))
                if obs:
                    result.append(dict(obs, score=round(score, 4)))
    return result


def uv_fraction(camera, measurement, pt):
    xy = camera.project(measurement["frame"], pt)
    if xy is None:
        return np.full(2, np.inf)
    x, y, r, b = measurement["box"]
    return (xy - [x, y]) / [r - x, b - y]


def _span(measurement):
    a, b, d, e = np.array(measurement["corners"])[:, :2]
    return np.array([np.linalg.norm(a - b), np.linalg.norm((a + b - d - e) / 2)])


def _support(camera, anchors, candidates):
    frames = {}
    for v in candidates:
        frame = v["frame"]
        if (
            v["clipped"]
            or v["score"] < 0.4
            or max(math.dist(v["center"], q["center"]) for q in anchors) > 0.82
        ):
            continue
        if any(abs(v["center"][2] - q["center"][2]) > 0.12 for q in anchors):
            continue
        if any(np.max(abs(uv_fraction(camera, v, q["center"]) - 0.5)) > 0.45 for q in anchors):
            continue
        width, depth = _span(v)
        if not 0.35 < width < 2.15 or not 0.35 < depth < 2.35 or width * depth > 3.1:
            continue
        x, y, r, b = v["box"]
        area = (r - x) * (b - y)
        # Prefer larger complete, non-truncated observations over small parts
        # when both are available in one frame.
        quality = v["score"] ** 2 * min(width * depth, 1.8) ** 0.7 * area**0.25
        if frame not in frames or quality > frames[frame]["quality"]:
            frames[frame] = dict(v, quality=round(quality, 4))
    return sorted(frames.values(), key=lambda q: -q["quality"])


def _visual(camera, v):
    from category_review import _rectify, _round_cover
    from ground_fusion import _slot_spacing

    f = v["frame"]
    image = cv2.imread(str(camera.root / f"rgb/{f:06d}.png"))
    if image is None:
        return None
    pose = camera.poses[f]
    level = v["center"][2] - pose[2, 3]
    rays = pose[:3, :3] @ camera.inv
    center = np.array(v["center"][:2]) - pose[:2, 3]
    for deg in range(0, 180, 10):
        direction = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
        slots = _slot_spacing(image, rays, center, direction * 0.30, level)
        if slots:
            return dict(kind="continuous_slots", angle_deg=deg, **slots)
    flat = _rectify(image, v["box"], level, pose, camera.k)
    if flat is not None and _round_cover(flat):
        return dict(kind="round_cover")
    return None


def intersects(left, right):
    a, b = [np.float32(q["corners"])[:, :2].copy() for q in (left, right)]
    return cv2.intersectConvexConvex(a, b)[0] / max(min(cv2.contourArea(a), cv2.contourArea(b)), 1.0e-6)


def overlaps(camera, left, right):
    """A bounded, reciprocal gate. Proximity alone cannot propose a link."""
    offsets = [
        np.max(abs(uv_fraction(camera, q, t["center"]) - 0.5)) for q, t in ((left, right), (right, left))
    ]
    return (
        math.dist(left["center"], right["center"]) <= 0.8
        and abs(left["center"][2] - right["center"][2]) <= 0.10
        and max(offsets) <= 0.56
        and min(offsets) <= 0.38
        and intersects(left, right) >= 0.65
    )


def evidence(camera, anchors, candidates, visual=_visual):
    """All anchors must have independent support in the very same enclosures."""
    from itertools import combinations

    pairs = list(combinations(anchors, 2))
    if not pairs or any(not overlaps(camera, *p) for p in pairs):
        return None
    valid = _support(camera, anchors, candidates)
    if len(valid) < 4:
        return None
    origins = np.array([camera.poses[v["frame"], :3, 3] for v in valid])
    # The highest quality view can lie between the two most distant poses.
    baseline = float(pdist(origins).max())
    if baseline < 0.35:
        return None
    # Do not turn two separately seen drain covers into one via a loose
    # third-party crop. All support must agree on one small physical object.
    point = np.median([q["center"] for q in valid], axis=0)
    if np.median([math.dist(point, v["center"]) for v in valid]) > 0.36:
        return None
    looks = defaultdict(list)
    for v in valid[:24]:
        proof = visual(camera, v)
        if proof:
            looks[proof["kind"]].append(dict(v, visual=proof))
    if len(looks["round_cover"]) >= 2 and len(looks["continuous_slots"]) >= 2:
        return None
    distance = max(math.dist(a["center"], b["center"]) for a, b in pairs)
    coverage = min(intersects(*p) for p in pairs)
    if len(looks["continuous_slots"]) >= 2:
        kind = "continuous_slots"
    elif distance <= 0.35 and len(looks["round_cover"]) >= 2:
        kind = "round_cover"
    elif (
        distance <= 0.35
        and coverage >= 0.8
        and len(valid) >= 8
        and (
            looks["continuous_slots"]
            or (
                coverage >= 0.9
                and all(
                    np.max(abs(uv_fraction(camera, a, b["center"]) - 0.5)) < 0.2
                    for a in anchors
                    for b in anchors
                )
            )
        )
    ):
        kind = "same_footprint"
    else:
        return None
    # A close-up of one panel can show clearer slots than the whole.
    # Require the representative to span a full-length view whenever available.
    if kind == "round_cover":
        good = looks[kind]
    else:
        good = [v for v in valid if max(_span(v)) >= 1.50] or valid
    best = good[0]
    return dict(
        reason=kind,
        frame=best["frame"],
        box=best["box"],
        position_m=np.median([q["center"] for q in good], axis=0).round(5).tolist(),
        support_frames=[v["frame"] for v in valid],
        visual_frames=[v["frame"] for vv in looks.values() for v in vv],
        coverage=round(coverage, 4),
        max_distance=round(distance, 4),
        baseline_m=round(baseline, 4),
    )


def review(camera, rows, candidates):
    """Form complete-link clusters and check all members together to avoid chaining."""
    from itertools import combinations

    refs = {r["obs_id"]: camera.measure(r["frame"], r["box"]) for r in rows}
    eligible = {
        r["entity_id"]: r
        for r in rows
        if refs[r["obs_id"]] and json.loads(r["evidence_json"]).get("decision") != "fixed_supplement"
    }
    links = defaultdict(set)
    for a, b in combinations(sorted(eligible), 2):
        if overlaps(camera, refs[eligible[a]["obs_id"]], refs[eligible[b]["obs_id"]]):
            links[a].add(b)
            links[b].add(a)
    seen = set()
    result = dict(
        rows=len(rows),
        measured=sum(q is not None for q in refs.values()),
        detections=len(candidates),
        merges=[],
        pending=[],
        invalid=[i for i, p in refs.items() if not p],
    )
    for key in sorted(links):
        if key in seen:
            continue
        cluster = {key}
        stack = [key]
        while stack:
            for n in links[stack.pop()] - cluster:
                cluster.add(n)
                stack.append(n)
        seen.update(cluster)
        ids = sorted(cluster)
        group = [eligible[n] for n in ids]
        anchors = [refs[q["obs_id"]] for q in group]
        proof = evidence(camera, anchors, candidates)
        if not proof:
            result["pending"].append(ids)
            continue
        primary = max(group, key=lambda r: (len(r["frames"]), -r["frame"]))
        result["merges"].append(
            dict(
                primary=primary["entity_id"],
                members=ids,
                target="drain_grate",
                observations=[r["obs_id"] for r in group],
                **proof,
            )
        )
    return result
