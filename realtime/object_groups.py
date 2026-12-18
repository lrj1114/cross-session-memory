"""Preserve co-visible physical members and their shared group observation."""

from collections import defaultdict
from hashlib import sha256
from itertools import combinations
from math import dist

import numpy as np

GROUP_CLASSES = {"barrier", "temporary_sign", "traffic_cone"}
MIN_WITNESSES = 3
MIN_NEW_MEMBERS = 3


def group_class(cls):
    return "temporary_sign" if cls == "sign" else cls


def known_groups(db, entities):
    members = defaultdict(list)
    for member, group in db.execute("""
        SELECT DISTINCT src_id,dst_id FROM (
            SELECT g.src_id, g.dst_id, dense_rank() OVER (PARTITION BY g.src_id ORDER BY s.seq_no DESC) AS recent
            FROM graph_edges g JOIN sessions s USING(session_id) WHERE g.edge_type='IN_GROUP'
        ) WHERE recent=1
    """):
        if member not in entities or group not in entities:
            continue
        child, parent = entities[member], entities[group]
        if (parent["entity_kind"] == "group" and parent["class_name"] in GROUP_CLASSES
                and child["entity_kind"] == "object" and group_class(child["class_name"]) == parent["class_name"]):
            members[group].append(member)
    return {group: sorted(ids) for group, ids in members.items() if len(ids) >= 2}


def nearby_groups(track, groups, entities):
    cls = group_class(track.cls)
    pos = track.center
    return [gid for gid, members in groups.items()
            if entities[gid]["class_name"] == cls
            and any(dist(pos[:2], entities[eid]["pos"][:2]) <= 1.5
                    and abs(pos[2] - entities[eid]["pos"][2]) <= 0.75 for eid in members)]


def group_overview(track, candidates, groups, entities, poses, camera_k):
    """Project known independent members into a candidate's real source frames."""
    # Cone and barrier silhouettes can contain several projected centers
    # along the same viewing ray. Their group overview uses separate boxes.
    if group_class(track.cls) != "temporary_sign" or track.best_truncated or not track.observations:
        return None
    results = []
    for gid in candidates:
        ids = groups[gid]
        points = np.asarray([entities[eid]["pos"] for eid in ids])
        evidence = {}
        for obs in track.observations:
            frame = obs["frame_idx"]
            if (frame not in poses or obs.get("truncated") or group_class(obs["class_name"]) != group_class(track.cls)
                    or obs.get("occlusion", 0) > 0.18 or obs.get("motion_ratio", 0) > 0.25):
                continue
            pose = poses[frame]
            ray = (points - pose[:3, 3]) @ pose[:3, :3]
            x, y, r, b = obs["box"]
            w, h = r - x, b - y
            scale = np.maximum(ray[:, 2], 0.1)
            uv = (ray @ camera_k.T)[:, :2] / scale[:, None]
            visible = ((ray[:, 2] > 0.45) & (uv[:, 0] >= x + .05 * w) & (uv[:, 0] <= r - .05 * w)
                       & (uv[:, 1] >= y + .05 * h) & (uv[:, 1] <= b - .05 * h))
            # An overview must span visibly distinct positions. A compact
            # projection or a box at an unrelated depth supplies no support.
            if (visible.sum() < 2 or np.linalg.norm(np.ptp(uv[visible], axis=0)) < max(12, .42 * w)
                    or np.min(np.abs(ray[visible, 2] - obs["depth_m"])) > 1.0):
                continue
            evidence[frame] = [eid for eid, seen in zip(ids, visible) if seen]
        best = evidence.get(track.best_frame)
        if best and len(evidence) >= MIN_WITNESSES:
            results.append({"group_entity_id": gid, "covered_member_ids": best,
                            "supported_frames": sorted(evidence), "overview_frame": track.best_frame,
                            "overview_box": track.best_box})
    # A box consistent with two different sites cannot adjudicate either.
    return results[0] if len(results) == 1 else None


def _frame_boxes(track, *, independent=False):
    boxes = {}
    for obs in track.observations:
        if (obs.get("truncated") or obs.get("occlusion", 0) > .18 or obs.get("motion_ratio", 0) > .25
                or group_class(obs["class_name"]) != group_class(track.cls)):
            continue
        box = obs["box"]
        if independent:
            point = obs.get("position_m")
            if (obs["class_name"] != track.cls or obs.get("conf", 0) < .45
                    or min(box[2] - box[0], box[3] - box[1]) < 14 or point is None
                    or dist(point[:2], track.center[:2]) > .65 or abs(point[2] - track.center[2]) > .60):
                continue
        boxes[obs["frame_idx"]] = box
    return boxes


def _distinct(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return overlap <= .15 * min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def compact_groups(tracks):
    """Complete linkage on independent objects with simultaneous positive evidence."""
    pairs = {}
    boxes = {eid: _frame_boxes(track, independent=True) for eid, track in tracks.items()}
    for a, b in combinations(sorted(tracks), 2):
        x, y = tracks[a], tracks[b]
        if group_class(x.cls) != group_class(y.cls) or abs(x.center[2] - y.center[2]) > .75:
            continue
        distance = dist(x.center[:2], y.center[:2])
        if not .45 <= distance <= 4.5:
            continue
        frames = {f for f in boxes[a].keys() & boxes[b].keys() if _distinct(boxes[a][f], boxes[b][f])}
        if len(frames) >= MIN_WITNESSES:
            pairs[a, b] = distance, frames

    clusters = {eid: (eid,) for eid in tracks}
    for a, b in sorted(pairs, key=lambda pair: (pairs[pair][0], pair)):
        left, right = clusters[a], clusters[b]
        if left == right:
            continue
        links = [pairs.get(tuple(sorted((u, v)))) for u in left for v in right]
        if not all(links):
            continue
        merged = tuple(sorted(left + right))
        witnesses = set.intersection(*(pairs[u, v][1] for u, v in combinations(merged, 2)))
        if len(witnesses) >= MIN_WITNESSES:
            clusters.update(dict.fromkeys(merged, merged))
    result = {}
    for members in sorted(set(clusters.values())):
        # A pair of clutter boxes can survive even the co-visibility check.
        # Inherit reviewed pairs, but require a third independent identity to
        # create a new group automatically.
        if len(members) < MIN_NEW_MEMBERS:
            continue
        cls = group_class(tracks[members[0]].cls)
        key = sha256("\0".join(members).encode()).hexdigest()[:20]
        result[f"group:online:{cls}:{key}"] = list(members)
    return result


def member_overview(tracks, *, independent=False):
    frames = defaultdict(dict)
    for eid, track in tracks.items():
        for f, box in _frame_boxes(track, independent=independent).items():
            frames[f][eid] = box
    if not frames:
        return None, None, []
    frame = min(frames, key=lambda f: (-len(frames[f]), f))
    if len(frames[frame]) < 2:
        return None, None, []
    boxes = frames[frame]
    bounding = [fn(box[i] for box in boxes.values()) for i, fn in enumerate((min, min, max, max))]
    return frame, bounding, [{"entity_id": eid, "bbox": box} for eid, box in sorted(boxes.items())]
