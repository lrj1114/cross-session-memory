"""Resolve ground-object parts against complete, same-recording instances.

A detector can alternate between one end and the whole grate. Two disjoint
partial boxes are a veto until a separate measured enclosure covers the part.
Confirm that enclosure against RGB and depth before retaining the smaller
track as non-voting source evidence. No historical associations are used.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from category_review import _height, _rectify, _round_cover
from instance_fusion import _area, _overlap
from scipy.signal import find_peaks


def _shape(row):
    name = row["class_name"]
    if name in {"manhole", "manhole_cover"}:
        return "cover"
    if name == "drain_grate":
        return (row.get("category_review") or {}).get("shape", "grate")
    return None


def _nested(parent, child):
    """One vote per frame, including measured unions and earlier alternates."""
    full = defaultdict(list)
    for key in ("instance_views", "observations", "duplicate_observations"):
        for o in parent.get(key, []):
            if o.get("review_action") not in {"hold", "part"}:
                full[o["frame_idx"]].append(o)
    small = {o["frame_idx"]: o for o in child["observations"]}
    pairs = {}
    for f in sorted(full.keys() & small.keys()):
        q = small[f]
        area = _area(q["box"])
        if not area or q.get("truncated") or q.get("review_action") in {"hold", "part"}:
            continue
        contained = []
        for p in full[f]:
            ratio = area / max(1, _area(p["box"]))
            cover = _overlap(p["box"], q["box"]) / area
            if 0.17 <= ratio <= 0.72 and cover >= 0.90:
                contained.append(p)
        if contained:
            # Prefer the actual enclosure over an oversized context crop.
            pairs[f] = (min(contained, key=lambda o: _area(o["box"])), q)
        elif any(not p.get("truncated") and not _overlap(p["box"], q["box"]) for p in full[f]):
            return {}
    return pairs if len(pairs) >= max(3, 0.70 * len(small)) else {}


def _point(o, rays, height):
    x, y, r, b = o["box"]
    ray = rays @ [(x + r) / 2, (y + b) / 2, 1.0]
    if ray[2] >= -0.025:
        return None
    return ray[:2] * height / ray[2]


def _slot_spacing(image, rays, center, offset, level):
    """Resample a 26 cm strip along the part-to-parent axis at 1 cm pitch.

    Both sides of the enclosure must contain periodic slots of comparable
    pitch. A band of uninterrupted pavement between them vetoes continuity.
    """
    unit = offset / np.linalg.norm(offset)
    axis = np.array([unit, [-unit[1], unit[0]]])
    longitudinal, transverse = np.mgrid[-70:71, -13:13]
    xy = np.stack((longitudinal, transverse), axis=-1) * 0.01 @ axis + center
    ground = np.dstack((xy, np.full(xy.shape[:2], level)))
    uv = ground @ np.linalg.inv(rays).T
    if np.min(uv[:, :, 2]) <= 0:
        return None
    strip = cv2.remap(image, (uv[:, :, :2] / uv[:, :, 2:]).astype(np.float32), None, cv2.INTER_LINEAR)
    profile = np.median(cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY), axis=1)
    peaks = find_peaks(-profile, distance=3, prominence=6)[0] - 70
    left, right = peaks[peaks < 0], peaks[peaks >= 0]
    if min(len(left), len(right)) < 6:
        return None
    pitch = [np.diff(side) for side in (left, right)]
    if any(not 3 <= np.median(d) <= 8 or np.median(abs(d - np.median(d))) > 1.5 for d in pitch):
        return None
    if abs(np.median(pitch[0]) - np.median(pitch[1])) > 1.5:
        return None
    part_cm = np.linalg.norm(offset) * 100
    if np.min(abs(right - part_cm)) > 8:
        return None
    central = np.diff(peaks)[(peaks[:-1] < max(25, part_cm)) & (peaks[1:] > -25)]
    gap = max(central)
    if gap > 13:
        return None
    return {
        "slot_pitch_m": round(float(np.median(np.diff(peaks))) * 0.01, 4),
        "max_gap_m": round(float(gap) * 0.01, 4),
    }


def _frame_evidence(f, p, q, shape, dataset, pose, k):
    depth_path = dataset / "depth" / f"{f:06d}.npy"
    image_path = dataset / "rgb" / f"{f:06d}.png"
    if not depth_path.is_file() or not image_path.is_file():
        return None
    depth = np.load(depth_path, mmap_mode="r")
    boxes = [[round(v) for v in o["box"]] for o in (p, q)]
    for x, y, r, b in boxes:
        if not (0 <= x < r <= depth.shape[1] and 0 <= y < b <= depth.shape[0]):
            return None
    hp, sp = _height(depth, boxes[0], pose, k)
    hq, sq = _height(depth, boxes[1], pose, k)
    if hp is None or hq is None or max(hp, hq) > -0.45 or abs(hp - hq) > 0.1 or max(sp, sq) > 0.22:
        return None
    rays = pose[:3, :3] @ np.linalg.inv(k)
    a, b = _point(p, rays, hp), _point(q, rays, hp)
    if a is None or b is None:
        return None
    distance = float(np.linalg.norm(b - a))
    if distance > (0.25 if shape == "cover" else 0.65):
        return None
    image = cv2.imread(str(image_path))
    if image is None or image.shape[:2] != depth.shape[:2]:
        return None
    view = {
        "frame_idx": f,
        "parent_box": p["box"],
        "part_box": q["box"],
        "height_gap_m": round(abs(hp - hq), 4),
        "center_distance_m": round(distance, 4),
    }
    if shape == "cover":
        flat = _rectify(image, p["box"], hp, pose, k)
        if flat is not None and _round_cover(flat):
            view["visual"] = "round_cover"
    elif distance >= 0.10:
        slots = _slot_spacing(image, rays, a, b - a, hp)
        if slots:
            view.update(visual="continuous_slots", **slots)
    return view


def ground_part_evidence(parent, child, *, dataset, poses, camera_k):
    """Return JSON-safe evidence or None. Each row needs class_name and
    observations with integer frame_idx and xyxy box in the RGB-D image.
    Poses transform camera coordinates into a map with Z up.
    """
    shape = _shape(parent)
    if (
        shape not in {"cover", "grate"}
        or shape != _shape(child)
        or dataset is None
        or not poses
        or camera_k is None
    ):
        return None
    pairs = _nested(parent, child)
    if not pairs:
        return None
    # Bound image work for long visits and sample across the full time span.
    frames = sorted(pairs)
    sample = np.linspace(0, len(frames) - 1, min(16, len(frames)), dtype=int)
    views = []
    for index in sample:
        f = frames[index]
        if f not in poses:
            continue
        view = _frame_evidence(f, *pairs[f], shape, Path(dataset), np.asarray(poses[f]), np.asarray(camera_k))
        if view:
            views.append(view)
    visual = [v["frame_idx"] for v in views if "visual" in v]
    if len(views) < max(3, 0.7 * len(sample)) or len(visual) < max(2, 0.25 * len(sample)):
        return None
    return {
        "reason": "ground_part",
        "shape": shape,
        "frames": frames,
        "visual_frames": visual,
        "views": views,
    }


def fuse_ground_parts(tracks, *, dataset, poses, camera_k):
    """Attach unique supported parts without changing the primary track."""
    audit = {"merges": [], "conflicts": []}
    if dataset is None or not poses or camera_k is None:
        return tracks, audit
    rows = {
        t["track_id"]: t
        for t in tracks
        if _shape(t)
        and t.get("observations")
        and t.get("motion_state", "static") == "static"
        and not any(
            t.get(key)
            for key in (
                "part_of_class",
                "row_instance",
                "group_entity_id",
                "group_observation",
                "structure_family",
            )
        )
    }
    candidates = defaultdict(dict)
    for i, child in rows.items():
        for j, parent in rows.items():
            if i == j or len(parent["observations"]) < len(child["observations"]) * 0.7:
                continue
            proof = ground_part_evidence(parent, child, dataset=dataset, poses=poses, camera_k=camera_k)
            if proof:
                candidates[i][j] = proof
    updated = {}
    consumed = set()
    for i, targets in sorted(candidates.items()):
        if len(targets) != 1 or next(iter(targets)) in candidates:
            audit["conflicts"].append(
                {"track_id": i, "reason": "ambiguous_ground_part", "targets": sorted(targets)}
            )
            continue
        j, proof = next(iter(targets.items()))
        parent = updated.get(j, rows[j])
        child = rows[i]
        updated[j] = dict(
            parent,
            parts=[*parent.get("parts", []), child],
            part_track_ids=sorted({*parent.get("part_track_ids", []), i}),
            fragment_track_ids=sorted(
                {*parent.get("fragment_track_ids", [j]), *child.get("fragment_track_ids", [i])}
            ),
        )
        audit["merges"].append(
            {"track_id": j, "context_id": i, "evidence": dict(proof, pair=[j, i], context_id=i)}
        )
        consumed.add(i)
    return [updated.get(t["track_id"], t) for t in tracks if t["track_id"] not in consumed], audit
