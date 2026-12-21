"""Count independently observed traffic cones in a settled RGB-D window.

Detector IDs may switch between an entire row and one of its members. A
physical member needs its own repeated, reprojectable footprint. History
is consulted only after reconstruction and never supplies a missing cone.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
from row_instances import (
    STRIPES,
    _attach,
    _camera_box,
    _components,
    _cones,
    _contrast_score,
    _disjoint,
    _distinct_footprints,
    _Member,
    _trace,
    _track,
    _View,
    striped_cone_supported,
)
from scipy.optimize import linear_sum_assignment
from scipy.spatial import ConvexHull, cKDTree


def _footprint(frame, box, conf, source, green, depth, pose, k):
    """Intersect the bottom edge ray with measured ground just below the base.

    Dark rubber often has missing stereo depth, or depth from a tree several
    metres behind it. Reject discontinuous ground patches and implausible
    physical heights. Center the footprint behind the near edge of the base.
    """
    x, y, u, v = box
    h = v - y
    if h < 24 or not 0.36 * h <= u - x <= 0.97 * h:
        return None
    fx, fy, ox, oy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    rot, origin = pose[:3, :3], pose[:3, 3]
    step = max(1, h // 18)
    yp, xp = np.mgrid[v : min(v + int(0.38 * h), depth.shape[0]) : step, x:u:step]
    d = depth[yp, xp]
    if d.dtype == np.uint16:
        d = d.astype(float) / 1000
    valid = (d > 0.35) & (d < 22)
    if valid.sum() < 12:
        return None
    z_ray = (xp - ox) / fx * rot[2, 0] + (yp - oy) / fy * rot[2, 1] + rot[2, 2]
    heights = (d * z_ray)[valid]
    floor = np.median(heights)
    if not -2.05 < floor < -0.90 or np.median(abs(heights - floor)) > 0.08:
        return None
    ray = rot @ np.array([((x + u) / 2 - ox) / fx, (v - oy) / fy, 1.0])
    if ray[2] >= -0.05:
        return None
    scale = floor / ray[2] + 0.22 / max(0.1, np.linalg.norm(ray[:2]))
    if not 1.1 < scale < 14 or not 0.56 < h * scale / fy < 1.01:
        return None
    xyz = origin + ray * scale
    xyz[2] = origin[2] + floor + 0.34
    sharp = float(cv2.Laplacian(green[y:v, x:u], cv2.CV_32F).var())
    quality = 0.3 * conf + 0.55 * min(1, h / 200) + 0.15 * min(1, sharp / 1100)
    method = "rgb_stripes" if source is None else "contrast_detector"
    return _View(frame, STRIPES, box, float(conf), xyz, float(scale), float(quality), sharp, method, source)


def _read_views(dataset, frame, proposals, pose, k):
    rgb = dataset / "rgb" / f"{frame:06d}.png"
    depth_file = dataset / "depth" / f"{frame:06d}.npy"
    if not rgb.is_file() or not depth_file.is_file():
        return [], set()
    img = cv2.imread(str(rgb))
    if img is None:
        return [], set()
    depth = np.load(depth_file, allow_pickle=False, mmap_mode="r")
    h, w = img.shape[:2]
    if depth.shape != (h, w):
        return [], set()
    b, g, r = cv2.split(img)
    views, unsupported = [], set()
    for box, (conf, tid) in proposals.items():
        if not _camera_box(box, w, h):
            continue
        contrast = _contrast_score(g, box)
        if conf >= 0.31 and contrast >= 0.27:
            if not striped_cone_supported(g, box, contrast=contrast):
                unsupported.add(tid)
                continue
            view = _footprint(frame, box, conf, tid, g, depth, pose, k)
            if view:
                views.append(view)
        else:
            # Orange panels in a construction zone can trigger the cone
            # detector. Without repeated bands or a dark base, leave these
            # for review rather than declaring a new cone or a different class.
            x, y, u, v = box
            hsv = cv2.cvtColor(img[y:v, x:u], cv2.COLOR_BGR2HSV)
            orange = cv2.inRange(hsv, (5, 80, 62), (35, 255, 255))
            edge = max(1, (u - x) // 6)
            if (
                np.mean(orange > 0) > 0.38
                and min(np.mean(orange[:, :edge] > 0), np.mean(orange[:, -edge:] > 0)) > 0.35
                and np.mean(hsv[-max(1, (v - y) // 5) :, :, 2] < 60) < 0.36
            ):
                unsupported.add(tid)
    # A detector sometimes covers several members. Recover individual
    # stripe patterns within this window without interpolating between boxes.
    for _, raw, conf in _cones(b, g, r):
        box = _camera_box(raw, w, h)
        if not box or any(not _disjoint(box, v.box, 0.38) for v in views):
            continue
        if not striped_cone_supported(g, box):
            continue
        view = _footprint(frame, box, conf, None, g, depth, pose, k)
        if view:
            views.append(view)
    return views, unsupported


def _members(views, poses, k):
    # A local density mode avoids chaining between neighbours via distant
    # observations. Close modes must be simultaneously visible as two boxes.
    seed = [v for v in views if v.depth <= 7.5]
    if not seed:
        return []
    xyz = np.asarray([v.xyz for v in seed])
    near = cKDTree(xyz).query_ball_point(xyz, 0.45)
    weights = np.asarray([max(2.5, v.depth) ** -2 for v in seed])
    result = []
    for i in sorted(range(len(seed)), key=lambda i: -weights[near[i]].sum()):
        local = [seed[j] for j in near[i]]
        if len({v.frame for v in local}) < 4:
            continue
        local.sort(key=lambda v: v.depth)
        center = np.median([v.xyz for v in local[: max(5, len(local) // 2)]], axis=0)
        if all(_distinct_footprints(center, other.xyz, seed, local) for other in result):
            result.append(_Member(STRIPES, center))
    # Joint one-to-one image assignment also requires five independent frames.
    _attach(result, views, poses, k)
    return result


def _ordered(group):
    points = np.asarray([m.xyz[:2] for m in group])
    offsets = points - points.mean(axis=0)
    _, values, axes = np.linalg.svd(offsets, full_matrices=False)
    if values[1] <= 0.18 * values[0] and max(abs(offsets @ axes[1])) < 0.62:
        axis = axes[0]
        if axis[np.argmax(abs(axis))] < 0:
            axis = -axis
        return "line", [group[i] for i in np.argsort(offsets @ axis)]
    if len(group) == 4 and values[1] > 0.25 * values[0]:
        hull = ConvexHull(points)
        if len(hull.vertices) == 4:
            return "quadrilateral", [group[i] for i in hull.vertices]
    return None, []


def _match_history(ordered, layout, anchors):
    """Reserve unambiguous members one-to-one without changing their positions."""
    if not anchors:
        return {}
    groups, entities = anchors
    ids = sorted(
        {
            eid
            for members in groups.values()
            for eid in members
            if eid in entities
            and entities[eid].get("class_name") == "traffic_cone"
            and entities[eid].get("entity_kind", "object") == "object"
            and np.shape(entities[eid].get("pos")) == (3,)
            and np.all(np.isfinite(entities[eid]["pos"]))
        }
    )
    if not ids:
        return {}
    old = np.asarray([entities[eid]["pos"] for eid in ids])
    new = np.asarray([m.xyz for m in ordered])
    delta = old[None, :, :] - new[:, None, :]
    distance = np.linalg.norm(delta[:, :, :2], axis=2)
    distance[abs(delta[:, :, 2]) > 0.58] = np.inf
    nearest = distance.argmin(axis=1)
    shifts = [
        delta[i, j, :2]
        for i, j in enumerate(nearest)
        if distance[i, j] < 1.0 and distance[:, j].argmin() == i
    ]
    shift = np.median(shifts, axis=0) if len(shifts) >= 3 else np.zeros(2)
    cost = np.linalg.norm(delta[:, :, :2] - shift, axis=2)
    cost[distance > 1.45] = np.inf
    # No obligation to use every previous slot or explain every new member.
    cost = np.column_stack((cost, np.full((len(new), len(new)), 0.89)))
    row, col = linear_sum_assignment(cost)
    matches = [(i, j) for i, j in zip(row, col, strict=True) if j < len(ids)]
    if layout == "line":
        along = old[:, :2] @ (new[-1, :2] - new[0, :2])
        if any(a >= b for a, b in pairwise(along[j] for _, j in matches)):
            return {}
    return {ordered[i].tid: ids[j] for i, j in matches if np.min(np.delete(cost[i], j)) - cost[i, j] > 0.07}


def _assign_sources(members, rows, poses, k, track_ids, occupied):
    """Retain detector IDs where possible. A wide proposal can support a split."""
    votes = [Counter(v.source for v in m.views.values() if v.source is not None) for m in members]
    for i, m in enumerate(members):
        m.tid = i
        # Prefer a track which actually supplied a close detector box over
        # several fragments that only covered this member in a wider crop.
        for v in m.views.values():
            if v.source is not None and v.depth <= 7.5:
                votes[i][v.source] += 3
    for row in rows:
        trace = _trace(row, members, poses, k)
        if trace:
            for i in trace["replaced_by"]:
                votes[i][row["track_id"]] += 1 if i in trace["overview"] else 2
    # A detector may report a broad overview only once, even though multiple
    # individual stripe patterns have persisted for many independent images.
    for i, m in enumerate(members):
        if votes[i] or len(m.views) < 6:
            continue
        for row in rows:
            for o in row.get("observations", []):
                v = m.views.get(o["frame_idx"])
                if not v:
                    continue
                x, _, u, _ = o["box"]
                a, _, c, _ = v.box
                if u - x > 1.5 * (c - a) and not _disjoint(v.box, o["box"], 0.55):
                    votes[i][row["track_id"]] = 1
                    break
    sources = [row["track_id"] for row in rows]
    score = np.asarray([[v[s] for s in sources] for v in votes])
    assigned = {}
    if len(members):
        ii, jj = linear_sum_assignment(score, maximize=True)
        assigned = {i: sources[j] for i, j in zip(ii, jj, strict=True) if score[i, j] > 0}
    result = []
    for i, m in enumerate(members):
        if i in assigned:
            m.tid = assigned[i]
        elif track_ids is not None and votes[i]:
            m.tid = next(track_ids)
            while m.tid in occupied:
                m.tid = next(track_ids)
            occupied.add(m.tid)
        else:
            continue
        result.append((m, sorted(votes[i])))
    return result


def refine_cone_instances(
    tracks, *, dataset, poses, camera_k, track_ids=None, current_frame=None, anchors=None
):
    """Return settled track dictionaries and an audit for this window only."""
    audit = {"groups": [], "layouts": [], "deferred": []}
    tracks = list(tracks)
    occupied = {t["track_id"] for t in tracks}
    if current_frame is not None:
        # A track still receiving observations belongs in a later settlement
        # window. Its aggregate center and best frame may also be newer.
        tracks = [
            t
            for t in tracks
            if t["class_name"] != "traffic_cone"
            or (
                t.get("last_frame", -1) <= current_frame
                and t.get("best_frame", -1) <= current_frame
                and all(o["frame_idx"] <= current_frame for o in t.get("observations", []))
            )
        ]
    rows = sorted((t for t in tracks if t["class_name"] == "traffic_cone"), key=lambda t: t["track_id"])
    if not rows or dataset is None or not poses or camera_k is None:
        return list(tracks), audit
    k = np.asarray(camera_k, dtype=float)
    proposals = defaultdict(dict)
    chosen = set()
    for row in rows:
        good = []
        frames = []
        for o in row.get("observations", []):
            frame = o["frame_idx"]
            if frame not in poses or (current_frame is not None and frame > current_frame):
                continue
            frames.append(frame)
            box = tuple(map(round, o["box"]))
            value = (o.get("conf", 0.0), row["track_id"])
            proposals[frame][box] = max(value, proposals[frame].get(box, (-1, 0)))
            if not o.get("truncated") and box[2] - box[0] <= box[3] - box[1]:
                good.append((value[0] * (box[3] - box[1]), frame))
        # Sample per source, so unrelated objects in a different area cannot
        # change the sampling phase or the identity of a nearby cone.
        chosen.update(sorted(set(frames))[::3])
        chosen.update(f for _, f in sorted(good, reverse=True)[:3])
    if not proposals:
        return list(tracks), audit
    views, doubts = [], Counter()
    sampled = Counter(tid for f in chosen for tid in {t for _, t in proposals[f].values()})

    def read(f):
        return _read_views(Path(dataset), f, proposals[f], poses[f], k)

    with ThreadPoolExecutor(max_workers=3) as pool:
        for found, weak in pool.map(read, sorted(chosen)):
            views.extend(found)
            doubts.update(weak)
    members = _members(views, poses, k)
    assigned = _assign_sources(members, rows, poses, k, track_ids, occupied)
    members = [m for m, _ in assigned]
    anchor_ids = {}
    for group in _components(members):
        layout, ordered = _ordered(group)
        if ordered:
            ids = [m.tid for m in ordered]
            audit["groups"].append(ids)
            audit["layouts"].append({"track_ids": ids, "layout": layout})
            anchor_ids.update(_match_history(ordered, layout, anchors))
    out, used = [], set()
    reserved = Counter(anchor_ids.values())
    for m, sources in assigned:
        row = _track(m, sources, m.xyz.round(4).tolist())
        row["cone_instance"] = {"source_track_ids": sources, "method": "stripe_ground_reprojection"}
        if m.tid in anchor_ids and reserved[anchor_ids[m.tid]] == 1:
            row["anchor_entity_id"] = anchor_ids[m.tid]
        out.append(row)
        used.update(sources)
    for row in tracks:
        tid = row["track_id"]
        if tid in used:
            continue
        # A few partial views do not invalidate a long, independently
        # detected track. Hold a fallback only with repeated majority dissent.
        if doubts[tid] >= 3 and 2 * doubts[tid] > sampled[tid]:
            audit["deferred"].append({"track_id": tid, "reason": "unverified_cone_shape"})
        else:
            out.append(row)
    audit.update(sampled_frames=len(chosen), measured_cones=len(assigned))
    return sorted(out, key=lambda t: t["track_id"]), audit
