"""Recover repeated A-frame parking boards from local, already available RGB-D views.

An earlier group gives search windows and identities only. Physical positions,
boxes, and the number of accepted boards all come from current observations.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations, count
from math import dist
from pathlib import Path

import cv2
import numpy as np

from row_instances import (
    PARKING,
    _camera_box,
    _disjoint,
    _measure,
    _Member,
    _project,
    _track,
)


def _duplicate(a, b):
    """A wider duplicate must repeatedly enclose the same silhouette."""
    common = a.keys() & b.keys()
    same = 0
    for f in common:
        x, y = a[f]["box"], b[f]["box"]
        if _disjoint(x, y):
            return False
        if not _disjoint(x, y, 0.78):
            same += 1
    return same >= 3 and same >= 0.7 * len(common)


def _observations(tracks, anchors, poses, k, current_frame):
    """Choose one proposal per member and frame before opening images."""
    candidates = defaultdict(dict)
    for tid, t in tracks.items():
        for o in t.get("observations", []):
            f = o["frame_idx"]
            if (
                f not in poses
                or current_frame is not None
                and f > current_frame
                or o.get("truncated")
                or o.get("occlusion", 0) > 0.2
                or o.get("motion_ratio", 0) > 0.25
                or o.get("review_action") in {"hold", "part"}
            ):
                continue
            x, y, u, v = o["box"]
            h = v - y
            if h < 35 or not 0.37 * h <= u - x <= 0.96 * h:
                continue
            scores = []
            for eid, xyz in anchors.items():
                uv = _project(xyz, poses[f], k)
                if uv is None:
                    continue
                cx, cy, depth = uv
                expected = 0.69 * k[1, 1] / depth
                dx, dy = abs(cx - (x + u) / 2), abs(cy - (y + v) / 2)
                if (
                    0.75 * expected <= h <= 1.4 * expected
                    and dx < 0.6 * h
                    and dy < 0.55 * h
                ):
                    scores.append(((dx + 0.5 * dy + abs(h - expected)) / expected, eid))
            scores.sort()
            if not scores or len(scores) > 1 and scores[1][0] - scores[0][0] < 0.2:
                continue
            err, eid = scores[0]
            if eid not in candidates[f] or err < candidates[f][eid][0]:
                candidates[f][eid] = err, tid, o
    return candidates


def _sample(proposals):
    # Bound disk reads even when a stationary camera sees an entire row for minutes.
    slots = defaultdict(list)
    for f, seen in proposals.items():
        for eid, (err, _, o) in seen.items():
            height = o["box"][3] - o["box"][1]
            slots[eid].append((f, height, err))
    chosen = set()
    for frames in slots.values():
        simultaneous = sorted(
            frames, key=lambda p: (-len(proposals[p[0]]), p[2], -p[1])
        )
        close = sorted(frames, key=lambda p: -p[1] / (1 + p[2]))
        chosen.update(f for f, _, _ in simultaneous[:7] + close[:4])
    return sorted(chosen)


def _silhouette(green, projection, k):
    """Search for the two slanted legs with an opening between them.

    Only used when the detector misses a member of a co-visible row. Clipping
    highlights keeps bright pavement across the shade boundary from dominating.
    """
    cx, cy, z = projection
    expected = 0.69 * k[1, 1] / z
    if not 44 <= expected <= 190:
        return
    left, top = max(0, round(cx - 1.65 * expected)), max(0, round(cy - 1.05 * expected))
    right, bottom = round(cx + 1.65 * expected), round(cy + 1.05 * expected)
    if right <= left or bottom <= top:
        return
    roi = np.minimum(green[top:bottom, left:right], 80).astype(np.float32)
    best = None
    for scale in (0.9, 1.0, 1.1):
        h = round(expected * scale)
        w = round(0.79 * h)
        if h > roi.shape[0] or w > roi.shape[1]:
            continue
        y, x = np.mgrid[:h, :w]
        t, side = y / h, abs(x / w - 0.5)
        legs = ((side < 0.17 + 0.34 * t) & (side > 0.32 * t - 0.065)).astype(np.float32)
        score, _, (x, y), _ = cv2.minMaxLoc(
            cv2.matchTemplate(roi, legs, cv2.TM_CCOEFF_NORMED)
        )
        # A clear dark board contrasts with the space between and outside the legs.
        if -score >= 0.54 and (best is None or -score > best[0]):
            pad = round(0.055 * h)
            best = (
                -score,
                (left + x - pad, top + y - pad, left + x + w + pad, top + y + h + pad),
            )
    return best


def _read_views(proposals, anchors, poses, k, dataset):
    observations = defaultdict(dict)
    for f in _sample(proposals):
        path = dataset / "depth" / f"{f:06d}.npy"
        if not path.is_file():
            continue
        rgb = cv2.imread(str(dataset / "rgb" / f"{f:06d}.png"))
        if rgb is None:
            continue
        depth = np.load(path, mmap_mode="r")
        if depth.shape != rgb.shape[:2]:
            continue
        green = rgb[:, :, 1]
        seen = {}

        def add(eid, raw, conf, source, method):
            box = _camera_box(raw, rgb.shape[1], rgb.shape[0])
            if not box or any(not _disjoint(box, v.box) for v in seen.values()):
                return
            x, y, u, v = box
            patch = rgb[y:v, x:u]
            # Muted panels in sun or shade. Reject colored cones and featureless wall patches.
            if np.mean(np.ptp(patch, axis=2) < 55) < 0.8 or patch[:, :, 1].std() < 10:
                return
            view = _measure(
                f, PARKING, box, conf, green, depth, poses[f], k, method, source
            )
            if view is not None and dist(view.xyz, anchors[eid]) <= 1.25:
                seen[eid] = view

        for eid, (_, tid, o) in sorted(proposals[f].items(), key=lambda p: p[1][0]):
            add(eid, o["box"], o.get("conf", 0.0), tid, "parking_rgbd")
        if len(seen) >= 2:
            for eid in sorted(anchors.keys() - seen.keys()):
                projection = _project(anchors[eid], poses[f], k)
                hit = _silhouette(green, projection, k) if projection else None
                if hit:
                    add(eid, hit[1], hit[0], None, "parking_silhouette")
        for eid, view in seen.items():
            observations[eid][f] = view
    return observations


def _consensus(observations):
    members = {}
    for eid, views in observations.items():
        values = list(views.values())
        if len(values) < 3:
            continue
        xyz = np.array([v.xyz for v in values])
        distances = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2)
        close = distances <= 0.55
        support = close[close.sum(axis=1).argmax()]
        if support.sum() < 3:
            continue
        measured = {v.frame: v for use, v in zip(support, values) if use}
        members[eid] = _Member(PARKING, np.median(xyz[support], axis=0), measured)
    # A real row needs distinct simultaneous measurements, including each extra member.
    linked = set()
    for (a, m), (b, n) in combinations(members.items(), 2):
        if (
            0.65 < dist(m.xyz, n.xyz) < 3.5
            and len(m.views.keys() & n.views.keys()) >= 2
        ):
            linked.update((a, b))
    return {k: members[k] for k in sorted(linked)}


def refine_parking_instances(
    tracks,
    *,
    dataset,
    poses,
    camera_k,
    track_ids=None,
    current_frame=None,
    anchors=None,
):
    """Fuse repeated board boxes and recover missed boards supported by multiple frames."""
    audit = {"groups": [], "absorbed": [], "recovered": []}
    if not anchors or not dataset or not poses or camera_k is None:
        return list(tracks), audit
    groups, entities = anchors
    rows = {t["track_id"]: t for t in tracks}
    allocated = set(rows)
    ids = track_ids if track_ids is not None else count(max(rows, default=0) + 1)
    used = set()
    for gid, children in groups.items():
        parent = entities.get(gid, {})
        name = (parent.get("desc_zh") or "").replace(" ", "")
        if parent.get("class_name") != "temporary_sign" or not (
            any(entities.get(e, {}).get("subtype") == PARKING for e in children)
            or "停车" in name
            or "A字" in name
        ):
            continue
        points = {e: np.asarray(entities[e]["pos"]) for e in children if e in entities}
        nearby = {
            tid: t
            for tid, t in rows.items()
            if tid not in used
            and t["class_name"] in {"sign", "temporary_sign"}
            and any(dist(t["position_m"], p) <= 1.55 for p in points.values())
        }
        if len(nearby) < 2:
            continue
        proposals = _observations(nearby, points, poses, camera_k, current_frame)
        members = _consensus(
            _read_views(proposals, points, poses, camera_k, Path(dataset))
        )
        if len(members) < 2:
            continue
        # Keep a normal track ID when deduplicating a normal and a split track.
        boxes = {
            tid: {
                o["frame_idx"]: o
                for o in t.get("observations", [])
                if current_frame is None or o["frame_idx"] <= current_frame
            }
            for tid, t in nearby.items()
        }
        origins = {
            eid: {v.source for v in m.views.values() if v.source is not None}
            for eid, m in members.items()
        }
        assigned = set().union(*origins.values())
        if len(assigned) != sum(map(len, origins.values())):
            continue
        # Detector IDs can switch across close boards. A simultaneous pair of
        # distinct boxes rules out absorbing the IDs into a single member.
        if any(
            _disjoint(boxes[a][f]["box"], boxes[b][f]["box"])
            for tids in origins.values()
            for a, b in combinations(tids, 2)
            for f in boxes[a].keys() & boxes[b].keys()
        ):
            continue
        for tid in sorted(nearby.keys() - assigned):
            slots = [
                eid
                for eid, tids in origins.items()
                if tids and all(_duplicate(boxes[tid], boxes[i]) for i in tids)
            ]
            if len(slots) == 1:
                origins[slots[0]].add(tid)
        result = []
        for eid, m in members.items():
            tids = origins[eid]
            if tids:
                tid = min(
                    tids,
                    key=lambda i: (
                        i not in nearby[i].get("merged_track_ids", [i]),
                        -len(boxes[i]),
                        i,
                    ),
                )
            else:
                tid = next(ids)
                while tid in allocated:
                    tid = next(ids)
                allocated.add(tid)
                audit["recovered"].append(tid)
            m.tid = tid
            sources = {i for t in tids for i in nearby[t].get("merged_track_ids", [t])}
            row = _track(m, sources, m.xyz.round(4).tolist())
            row.update(
                anchor_entity_id=eid,
                detector_class="temporary_sign",
                instance_type=PARKING,
            )
            row["row_instance"]["input_track_ids"] = sorted(tids)
            for i in sorted(tids - {tid}):
                del rows[i]
                audit["absorbed"].append(i)
            rows[tid] = row
            used.add(tid)
            result.append(tid)
        audit["groups"].append(result)
    return list(rows.values()), audit
