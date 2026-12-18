"""Revisit known fire cabinets using only earlier observations and localized RGB-D.

A door label can identify a partly hidden cabinet, but its depth (often the
occluder's depth) and size must not replace the geometry of the fixed asset.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict

import cv2
import numpy as np

from instance_fusion import _area, _overlap, _rebuild
from workspace_paths import PROJECT


def _project(point, pose, k, size):
    x, y, z = pose[:3, :3].T @ (point - pose[:3, 3])
    if not 1.75 <= z <= 10:
        return None
    u, v = k[0, 0] * x / z + k[0, 2], k[1, 1] * y / z + k[1, 2]
    a, b = k[0, 0] * size[0] / (2 * z), k[1, 1] * size[1] / (2 * z)
    return [round(u - a), round(v - b), round(u + a), round(v + b)], float(z)


def _depth_stats(depth, box, z):
    x, y, r, b = box
    patch = depth[y:b, x:r]
    valid = np.isfinite(patch) & (patch > 0.3) & (patch < 30)
    if not patch.size or valid.mean() < 0.65:
        return None
    # Allow for the offset between the front face and the mapped centre.
    near = patch < z - max(0.60, 0.10 * z)
    return {
        "valid_ratio": round(float(valid.mean()), 3),
        "near_occ": round(float(near[valid].mean()), 3),
    }


def _paint(image):
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    return ((h < 11) | (h >= 164)) & (s > 85) & (v > 65), (s < 70) & (v > 50)


def _history(updater, eid):
    # Prefer the last usable unobstructed reference. Never use a box estimated
    # by projection as a new template, even if it is the most recent sighting.
    fallback = None  # A less clear view may link a label, never establish a new obstruction.
    rows = updater.con.execute(
        """
        SELECT o.*, s.seq_no FROM entity_observations o JOIN sessions s USING(session_id)
        WHERE o.entity_id=? AND o.observation_kind='seen' AND s.seq_no<?
        AND source_frame_path IS NOT NULL AND bbox_2d IS NOT NULL ORDER BY s.seq_no DESC, o.rowid DESC
    """,
        (eid, updater.session_seq),
    )
    for row in rows:
        path = PROJECT / row["source_frame_path"]
        evidence = json.loads(row["evidence_json"])
        if (evidence.get("asset_evidence") or {}).get("projected") or not path.stem.isdecimal():
            continue
        f = int(path.stem)
        depth_path = path.parent.parent / "depth" / f"{f:06d}.npy"
        box = json.loads(row["bbox_2d"])
        if not box or not depth_path.is_file() or not path.is_file():
            continue
        img = cv2.imread(str(path))
        x, y, r, b = box
        if img is None or min(x, y) < 0 or b > img.shape[0] or r > img.shape[1] or min(r - x, b - y) < 16:
            continue
        red, metal = _paint(img[y:b, x:r])
        if not 0.018 <= red.mean() < 0.33 or metal.mean() < 0.35:
            continue
        pos = np.asarray(json.loads(row["position_m"]), dtype=float)
        dep = np.load(depth_path, mmap_mode="r")
        if row["seq_no"] == 1 and f < len(updater.p1_poses):
            pose = updater.p1_poses[f]
            z = float((pos - pose[:3, 3]) @ pose[:3, 2])
            k = updater.phase1_k
        elif "camera_k" in evidence and "camera_pose" in evidence:
            pose = np.asarray(evidence["camera_pose"])
            z = float((pos - pose[:3, 3]) @ pose[:3, 2])
            k = np.asarray(evidence["camera_k"])
        else:
            continue
        stats = _depth_stats(dep, box, z)
        if not stats:
            continue
        size = [(r - x) * z / k[0, 0], (b - y) * z / k[1, 1]]
        if not 0.75 <= size[1] <= 1.85 or not 0.27 <= size[0] / size[1] < 1.2:
            continue
        projection = _project(pos, pose, k, size)
        if not projection or _overlap(box, projection[0]) < 0.55 * _area(box):
            continue
        reference = dict(
            session_id=row["session_id"],
            frame_idx=f,
            rgb_path=str(path),
            box=box,
            position_m=pos.tolist(),
            size_m=size,
            **stats,
        )
        if stats["near_occ"] <= 0.15:
            return reference
        if fallback is None:
            fallback = reference
    return fallback


def _marker(image, depth, box, z):
    """Find a printed red label on a neutral enclosure near the projected door."""
    x, y, r, b = box
    red, metal = _paint(image[y:b, x:r])
    if metal.mean() < 0.18:
        return None
    mask = cv2.morphologyEx(red.astype("uint8"), cv2.MORPH_CLOSE, np.ones((4, 3), np.uint8))
    parts = cv2.connectedComponentsWithStats(mask)[2][1:]
    for a, c, w, h, area in sorted(parts.tolist(), key=lambda p: -p[-1]):
        if not (0.21 <= h / (b - y) <= 0.59 and 0.09 <= w / (r - x) <= 0.68 and 0.18 <= w / h < 0.96):
            continue
        if not 0.16 <= (a + w / 2) / (r - x) <= 0.84 or not 0.21 <= (c + h / 2) / (b - y) <= 0.69:
            continue
        if area < 0.25 * w * h or metal[c : c + h, a : a + w].mean() < 0.025:
            continue
        label = [x + a, y + c, x + a + w, y + c + h]
        plane = depth[y + c : y + c + h, x + a : x + a + w][red[c : c + h, a : a + w]]
        if plane.size >= 20 and (np.abs(plane - z) < max(1.0, 0.18 * z)).mean() >= 0.40:
            return label
    return None


def _blocking_pair(views, poses, history):
    if history["near_occ"] > 0.15:
        return []
    candidates = [v for v in views if v["near_occ"] >= 0.32]
    if len(candidates) < 3 or len(candidates) < len(views) * 0.5:
        return []
    # Prefer recognizable views over fully occluded distant ones.
    candidates.sort(key=lambda v: (not v.get("marker"), v["depth_m"]))
    for i, a in enumerate(candidates):
        for b in candidates[i + 1 :]:
            f, g = a["frame_idx"], b["frame_idx"]
            if abs(f - g) >= 4 and math.dist(poses[f][:3, 3], poses[g][:3, 3]) >= 0.45:
                return sorted([a, b], key=lambda v: v["frame_idx"])
    return []


def _scan(updater, history, by_frame, keyframes):
    views, hits = [], defaultdict(list)
    pos = np.array(history["position_m"])
    for f, pose in sorted(updater.query_poses.items()):
        if f % 3 and f not in keyframes and f not in by_frame:
            continue
        result = _project(pos, pose, updater.k, history["size_m"])
        if not result:
            continue
        box, z = result
        if (
            f % 3
            and f not in keyframes
            and not any(_overlap(box, obs["box"]) > 0 for _, _, obs in by_frame[f])
        ):
            continue
        x, y, r, b = box
        if x < 3 or y < 3 or r > updater.w - 3 or b > updater.h - 3:
            continue
        path = updater.query_dataset / "rgb" / f"{f:06d}.png"
        dpath = updater.query_dataset / "depth" / f"{f:06d}.npy"
        if not dpath.is_file() or not path.is_file():
            continue
        depth = np.load(dpath, mmap_mode="r")
        stats = _depth_stats(depth, box, z)
        if not stats:
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue
        label = _marker(img, depth, box, z)
        view = dict(
            frame_idx=f,
            box=box,
            depth_m=round(z, 3),
            marker=label,
            rgb_path=str(path),
            **stats,
        )
        views.append(view)
        for tid, cls, obs in by_frame.get(f, []):
            det = obs["box"]
            if abs(obs["depth_m"] - z) > max(1.35, 0.2 * z) or obs.get("truncated"):
                continue
            cover = _overlap(box, det) / max(1, _area(det))
            ratio = _area(det) / _area(box)
            if cover >= 0.52 and 0.40 <= ratio <= 1.65 and cls == "fire_cabinet":
                hits[tid].append((view, "whole"))
            elif (
                cls == "sign"
                and label
                and cover >= 0.65
                and 0.35 <= ratio <= 1.4
                and abs(obs["depth_m"] - z) < 0.5
                and _overlap(label, det) >= 0.80 * _area(label)
            ):
                hits[tid].append((view, "enclosure"))
            elif (
                label
                and cover >= 0.76
                and 0.02 < ratio < 0.35
                and _overlap(label, det) >= 0.48 * max(_area(label), _area(det))
            ):
                hits[tid].append((view, "panel"))
    return views, hits


def _upper_view(updater, ref, obs):
    """Check a partial door, allowing only its lower portion to be hidden.

    The visible red strip is shorter and wider than a complete label. Measure
    depth on the strip itself, never at the (possibly occluded) box centre.
    This test is only used to attach evidence to an independently seen cabinet.
    """
    f = obs["frame_idx"]
    pose = updater.query_poses.get(f)
    if pose is None:
        return None
    projection = _project(np.array(ref["position_m"]), pose, updater.k, ref["size_m"])
    if not projection:
        return None
    box, z = projection
    x, y, r, b = box
    width, height = r - x, b - y
    det = obs["box"]
    if _area(det) == 0 or _area(box) == 0 or _overlap(det, box) < 0.45 * _area(det):
        return None
    left, t, right, bottom = det
    if not (0 <= left < right <= updater.w and 0 <= t < bottom <= updater.h):
        return None
    if bottom > y + 0.73 * height or not 0.045 < _area(det) / _area(box) < 0.85:
        return None
    rgb = updater.query_dataset / "rgb" / f"{f:06d}.png"
    depth_path = updater.query_dataset / "depth" / f"{f:06d}.npy"
    if not rgb.is_file() or not depth_path.is_file():
        return None
    image = cv2.imread(str(rgb))
    if image is None:
        return None
    red, metal = _paint(image[t:bottom, left:right])
    if metal.mean() < 0.35:
        return None
    mask = cv2.morphologyEx(red.astype("uint8"), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    components = cv2.connectedComponentsWithStats(mask)[2][1:].tolist()
    if not components:
        return None
    a, c, w, h, area = max(components, key=lambda part: part[-1])
    u, v = left + a, t + c
    if not (0.13 <= w / width <= 0.58 and 0.06 <= h / height < 0.24 and area >= max(20, 0.28 * w * h)):
        return None
    if not (0.0 <= (u + w / 2 - x) / width <= 1.0 and 0.22 <= (v + h / 2 - y) / height <= 0.57):
        return None
    depth = np.load(depth_path, mmap_mode="r")
    plane = depth[v : v + h, u : u + w][red[c : c + h, a : a + w]]
    valid = plane[np.isfinite(plane) & (plane > 0.3) & (plane < 30)]
    if valid.size < max(12, 0.35 * plane.size):
        return None
    measured = float(np.median(valid))
    if abs(measured - z) > min(1.8, 0.24 * z) or not 0.11 <= w * measured / updater.k[0, 0] <= 0.55:
        return None
    below = _depth_stats(depth, [u, v + h, u + w, min(b, updater.h)], z)
    # A depth hole below the label supplies no blocking vote. The measured
    # strip above it can still corroborate the 3D location.
    centre = np.array([u + w / 2, v + h / 2, 1])
    point = pose[:3, :3] @ np.linalg.solve(updater.k, centre) * measured + pose[:3, 3]
    return dict(
        frame_idx=f,
        box=det,
        marker=[u, v, u + w, v + h],
        expected_box=box,
        marker_position=point.round(4).tolist(),
        lower_foreground=below and below["near_occ"],
    )


def _upper_support(updater, ref, row, whole):
    if math.dist(row["position_m"], ref["position_m"]) > 2.1:
        return []
    # Never swallow a separately visible sign, even if a few frames of the
    # sign track cross the cabinet. Only the supported segment may attach.
    by_frame = {v["frame_idx"]: v["box"] for v in whole["observations"]}
    views = []
    for obs in row["observations"]:
        f, det = obs["frame_idx"], obs["box"]
        if f in by_frame and _overlap(by_frame[f], det) < 0.5 * _area(det):
            return []
        view = _upper_view(updater, ref, obs)
        if view is not None:
            views.append(view)
    if len(views) < 3:
        return []
    # Camera pose drift can translate the entire early sequence, so compare
    # local consistency in map space as well as proximity to the prior.
    median = np.median([v["marker_position"] for v in views], axis=0)
    views = [v for v in views if math.dist(v["marker_position"], median) <= 0.55]
    blocked = [v for v in views if (v["lower_foreground"] or 0) >= 0.35]
    if (
        len(views) < max(3, len(row["observations"]) * 0.4)
        or len(blocked) < 2
        or math.dist(median, ref["position_m"]) > 2.1
    ):
        return []
    start, end = min(v["frame_idx"] for v in views), max(v["frame_idx"] for v in views)
    if (
        end - start < 3
        or math.dist(updater.query_poses[start][:3, 3], updater.query_poses[end][:3, 3]) < 0.20
    ):
        return []
    return sorted(views, key=lambda v: (v["frame_idx"] != row["best_frame"], -(v["lower_foreground"] or 0)))


def _panel_segment(row, support, record):
    """Only count views that show this cabinet, not an earlier vehicle on the same track."""
    frames = {v["frame_idx"] for v in support}
    selected = [o for o in row["observations"] if o["frame_idx"] in frames]
    held = [o for o in row["observations"] if o["frame_idx"] not in frames]
    if held:
        record.setdefault("held", []).append({"track_id": row["track_id"], "observations": held})
    if len(selected) == len(row["observations"]):
        return row
    return _rebuild(row, selected)


def _same_cabinet(a, b):
    """A shared projected asset alone cannot merge adjacent cabinets."""
    first = {o["frame_idx"]: o for o in a["observations"]}
    shared = []
    for o in b["observations"]:
        prev = first.get(o["frame_idx"])
        if prev is None:
            continue
        small = min(_area(prev["box"]), _area(o["box"]))
        if _overlap(prev["box"], o["box"]) < 0.85 * small or abs(prev["depth_m"] - o["depth_m"]) > 0.55:
            return False
        shared.append(o["frame_idx"])
    return bool(shared)


def _extend_whole(primary, other):
    """Keep the better supported track's geometry and best view."""
    main = {o["frame_idx"]: o for o in primary["observations"]}
    alternates = [
        *primary.get("duplicate_observations", []),
        *other.get("duplicate_observations", []),
    ]
    for obs in other["observations"]:
        if obs["frame_idx"] in main:
            alternates.append(obs)
        else:
            main[obs["frame_idx"]] = obs
    out = _rebuild(primary, main.values())
    out.update(
        {
            k: primary[k]
            for k in (
                "best_frame",
                "best_box",
                "best_score",
                "best_truncated",
                "position_m",
                "dimensions_m",
            )
        }
    )
    for key in ("merged_track_ids", "part_track_ids"):
        out[key] = sorted(set(primary.get(key, []) + other.get(key, [])))
    out["parts"] = primary.get("parts", []) + other.get("parts", [])
    out["duplicate_observations"] = alternates
    return out


def review_cabinets(tracks, updater):
    """Reassociate fragment observations, then independently test visibility."""
    rows = {t["track_id"]: t for t in tracks}
    by_frame, keyframes = defaultdict(list), set()
    for t in tracks:
        if t["class_name"] not in {"fire_cabinet", "sign", "electrical_box"} or t.get("row_instance"):
            continue
        keyframes.add(t["best_frame"])
        for obs in t.get("observations", []):
            by_frame[obs["frame_idx"]].append((t["track_id"], t["class_name"], obs))

    audit, candidates, claims = {}, [], defaultdict(list)
    for eid, ent in updater.entities.items():
        if (ent["class_name"], ent["entity_kind"], ent["mobility"]) != (
            "fire_cabinet",
            "object",
            "immovable",
        ):
            continue
        ref = _history(updater, eid)
        if not ref:
            audit[eid] = {"status": "no_usable_reference"}
            continue
        views, hits = _scan(updater, ref, by_frame, keyframes)
        # A detector firing on many consecutive frames must not skew the
        # proportion of blocked views. Assess visibility on a fixed cadence.
        blocked = _blocking_pair([v for v in views if v["frame_idx"] % 3 == 0], updater.query_poses, ref)
        audit[eid] = {
            "reference": ref,
            "views": views,
            "blocked_views": blocked,
            "hits": {i: [[v["frame_idx"], kind] for v, kind in data] for i, data in hits.items()},
        }
        for tid, data in hits.items():
            t = rows[tid]
            whole = [v for v, kind in data if kind == "whole"]
            panels = [v for v, kind in data if kind == "panel"]
            enclosures = [v for v, kind in data if kind == "enclosure"]
            if len(whole) >= 2 and math.dist(t["position_m"], ref["position_m"]) < 1.6:
                claims[tid].append((eid, "whole", whole))
            elif len(enclosures) >= 3:
                claims[tid].append((eid, "enclosure", enclosures))
            elif len(panels) >= 3 or (
                panels
                and t["best_frame"] in {v["frame_idx"] for v in panels}
                and sum(bool(v["marker"]) for v in views) >= 3
            ):
                claims[tid].append((eid, "panel", panels))
    # Require an unambiguous whole in this session. Partial views cannot
    # create, move, or confirm an occlusion of the historical asset.
    whole_by_entity = defaultdict(list)
    for tid, options in claims.items():
        if len(options) != 1:
            continue
        eid, kind, support = options[0]
        if kind == "whole":
            whole_by_entity[eid].append((rows[tid], support))
    anchors = {}
    for eid, candidates_for_slot in whole_by_entity.items():
        if len(candidates_for_slot) == 1:
            anchor, support = candidates_for_slot[0]
            if sum(bool(v["marker"]) for v in support) >= 2:
                anchors[eid] = anchor
    for tid, row in rows.items():
        if tid in claims or row["class_name"] != "sign" or row.get("row_instance"):
            continue
        for eid, anchor in anchors.items():
            support = _upper_support(updater, audit[eid]["reference"], row, anchor)
            if support:
                claims[tid].append((eid, "upper", support))
    attached = defaultdict(list)
    for tid, options in claims.items():
        if len(options) == 1:
            eid, kind, support = options[0]
            attached[eid].append((kind, tid, support))
    for eid, record in audit.items():
        if "reference" not in record:
            continue
        ref, blocked = record["reference"], record["blocked_views"]
        parts = attached[eid]
        tid = None
        if parts:
            rank = {"whole": 0, "enclosure": 1, "panel": 2, "upper": 3}
            parts.sort(key=lambda item: (rank[item[0]], -len(item[2]), item[1]))
            kind, tid, support = parts[0]
            t = dict(rows[tid])
            if kind != "whole":
                t = _panel_segment(t, support, record)
            attached_ids, repeats = [], []
            upper_views = []
            for child_kind, child, child_views in parts[1:]:
                if child_kind == "whole":
                    if (
                        len(child_views) >= 3
                        and sum(bool(v["marker"]) for v in child_views) >= 2
                        and _same_cabinet(t, rows[child])
                    ):
                        t = _extend_whole(t, rows.pop(child))
                        repeats.append(child)
                    continue
                other = _panel_segment(rows.pop(child), child_views, record)
                attached_ids.append(child)
                if child_kind == "upper":
                    record.setdefault("upper_fragments", {})[child] = child_views
                    upper_views.extend(
                        dict(track_id=child, frame_idx=v["frame_idx"], box=v["box"]) for v in child_views
                    )
                t["part_track_ids"] = sorted(
                    set(t.get("part_track_ids", []) + [child] + other.get("part_track_ids", []))
                )
                t["parts"] = [
                    *t.get("parts", []),
                    *other.get("parts", []),
                    {
                        "track_id": child,
                        "reason": "cabinet_upper_partial" if child_kind == "upper" else "cabinet_label",
                        "observations": other["observations"] + other.get("duplicate_observations", []),
                    },
                ]
            record.update(
                track_id=tid,
                kind=kind,
                panel_tracks=attached_ids,
                duplicate_tracks=repeats,
            )
            marker_views = [v for v in record["views"] if v["marker"]]
            if kind != "whole":
                chosen = max(
                    support,
                    key=lambda v: (
                        _area(v["marker"]) * (1.25 if v["frame_idx"] == rows[tid]["best_frame"] else 1),
                        -v["near_occ"],
                    ),
                )
                w, h = ref["size_m"]
                t.update(
                    class_name="fire_cabinet",
                    mobility="immovable",
                    instance_type=None,
                    class_correction="cabinet_label",
                    position_m=ref["position_m"],
                    best_box=chosen["box"],
                    best_frame=chosen["frame_idx"],
                    best_truncated=False,
                    dimensions_m=[round(w, 3), round(w, 3), round(h, 3)],
                    instance_views=support,
                    sources=sorted(set(t["sources"]) | {"historical_rgbd_projection"}),
                )
            if marker_views:
                t["appearance"] = {"description": "银色金属灭火器箱，箱门有红色标识"}
                t["asset_evidence"] = {
                    "entity_id": eid,
                    "projected": kind != "whole",
                    "frames": [v["frame_idx"] for v in marker_views],
                    "occlusion_candidate": bool(blocked),
                    "upper_views": upper_views,
                }
            rows[tid] = t
        if blocked:
            candidates.append(
                {
                    "change_type": "occluded",
                    "priority": 0,
                    "entity_id": eid,
                    "track_id": tid,
                    "class_name": "fire_cabinet",
                    "position_m": ref["position_m"],
                    "first_frame": blocked[0]["frame_idx"],
                    "detected_frame": blocked[1]["frame_idx"],
                    "history_views": [ref],
                    "query_views": blocked,
                }
            )
    return list(rows.values()), candidates, audit
