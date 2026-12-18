"""Fuse recorded RGB-D tracks in one session, without consulting the memory ledger.

Map coordinates propose neighbors. Shared detections can both establish and
veto identity. For disjoint fragments require two-way 3D reprojection. A
contained part is attached to its parent without voting on its geometry.
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from itertools import count

import numpy as np
from scipy.spatial import cKDTree

SIGNS = {"sign", "temporary_sign"}
VEHICLES = {"car", "bus"}
COMPACT = SIGNS | {"drain_grate", "traffic_cone", "trash_can", "fire_cabinet", "electrical_box"}


def _area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _overlap(a, b):
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return x * y


def _compatible(a, b):
    return a == b or (a in SIGNS and b in SIGNS)


def _nearby(rows):
    if not rows:
        return
    ids = sorted(rows)
    points = np.asarray([rows[i]["position_m"] for i in ids])
    for i, j in sorted(cKDTree(points).query_pairs(4.5)):
        yield ids[i], ids[j], math.dist(points[i], points[j])


def _evidence(row):
    return {o["frame_idx"]: o for o in row.get("observations", [])}


def _quality(obs):
    # Do not undo the semantic review when merging or splitting a track.
    # Unreviewed frames are preferable to a known rejected crop.
    priority = {"accept": 1, "correct": 1, "hold": -1, "part": -1}
    return priority.get(obs.get("review_action"), 0), obs["quality"], -obs["source_track_id"]


def _relations(a, b, vehicle=False):
    """Track both positive and negative witnesses. Never extrapolate a best box."""
    same, separate = [], []
    for f in sorted(a.keys() & b.keys()):
        x, y = a[f], b[f]
        r, s = x["box"], y["box"]
        i = _overlap(r, s)
        dr, ds = _area(r), _area(s)
        gap = abs(x["depth_m"] - y["depth_m"])
        # When both samples come from contained crops clipped at the image
        # boundary, their interior depth estimates can select different
        # layers. Abstain on this depth sample instead of claiming identity.
        clipped = x.get("truncated") and y.get("truncated") and i >= 0.9 * min(dr, ds)
        if i < 0.1 * min(dr, ds) or gap > (1.5 if (vehicle or clipped) else 0.75):
            separate.append(f)
        elif (
            gap <= (0.75 if vehicle else 0.36)
            and i >= 0.8 * min(dr, ds)
            and i >= (0.5 if vehicle else 0.3) * (dr + ds - i)
        ):
            same.append(f)
    return same, separate


def _rebuild(row, observations):
    """Recompute support from distinct frames, keeping the accepted semantic class."""
    obs = sorted(observations, key=lambda o: o["frame_idx"])
    best = max(obs, key=_quality)
    votes = Counter()
    for o in obs:
        votes[o["class_name"]] += o["conf"] * (0.6 if o.get("truncated") else 1)
    out = dict(
        row,
        observations=obs,
        frames=[o["frame_idx"] for o in obs],
        num_obs=len(obs),
        first_frame=obs[0]["frame_idx"],
        last_frame=obs[-1]["frame_idx"],
        best_frame=best["frame_idx"],
        best_box=best["box"],
        best_truncated=best.get("truncated", False),
        best_score=best["quality"],
        class_votes={k: round(v, 5) for k, v in votes.items()},
        sources=sorted({o["source"] for o in obs}),
        max_conf=max(o["conf"] for o in obs),
        mean_conf=round(sum(o["conf"] for o in obs) / len(obs), 5),
        matched_entity_id=None,
    )
    for field in ("position_m", "dimensions_m"):
        if all(field in o for o in obs):
            out[field] = np.median([o[field] for o in obs], axis=0).round(4).tolist()
    return out


def _partition(views, same, separate):
    # A switch must have two stable spatial modes AND a second, co-visible
    # track that can tell them apart. Depth noise alone cannot open a node.
    def center(frames):
        return np.median([views[f]["position_m"] for f in frames], axis=0)

    a, b = center(same), center(separate)
    separation = math.dist(a, b)
    if separation < 0.8:
        return None
    # Account for greater depth error along the viewing direction. In map
    # coordinates that direction need not coincide with a coordinate axis.
    residuals = [views[f]["position_m"] - a for f in same] + [views[f]["position_m"] - b for f in separate]
    precision = np.linalg.inv(np.cov(np.asarray(residuals).T) + np.eye(3) * 0.15**2)
    groups = [[], []]
    for f, obs in views.items():
        p = obs["position_m"]
        u, v = a - p, b - p
        groups[int(v @ precision @ v < u @ precision @ u)].append(f)
    for frames, witnesses in zip(groups, (same, separate)):
        if len(frames) < 3 or len(set(frames).intersection(witnesses)) < 0.8 * len(witnesses):
            return None
        mid = center(frames)
        if np.median([math.dist(views[f]["position_m"], mid) for f in frames]) > min(0.5, 0.3 * separation):
            return None
    # Never let the spatial estimate contradict the co-visible witnesses
    # used to justify this split. Only use it to assign non-witness frames.
    positive, negative = set(same), set(separate)
    return [sorted((set(groups[0]) - negative) | positive), sorted((set(groups[1]) - positive) | negative)]


def _split_switches(rows, audit, track_ids):
    evidence = {i: _evidence(t) for i, t in rows.items()}
    splits = {}
    for i, j, d in _nearby(rows):
        if (
            d > 2
            or rows[i]["class_name"] not in COMPACT
            or not _compatible(rows[i]["class_name"], rows[j]["class_name"])
        ):
            continue
        if rows[i].get("part_of_class") or rows[j].get("part_of_class"):
            continue
        same, separate = _relations(evidence[i], evidence[j])
        if min(len(same), len(separate)) < 3:
            continue
        # Edge-only evidence does not reliably identify two physical modes.
        if not any(
            not evidence[i][f].get("truncated") and not evidence[j][f].get("truncated")
            for f in same + separate
        ):
            continue
        for tid in (i, j):
            parts = _partition(evidence[tid], same, separate)
            if parts and tid not in splits:
                splits[tid] = (parts, i, j, same, separate)

    for tid, (groups, i, j, same, separate) in splits.items():
        next_id = next(track_ids)
        src = rows[tid]
        if src["best_frame"] in groups[1]:
            groups.reverse()
        for key, frames in zip((tid, next_id), groups):
            segment = _rebuild(src, [evidence[tid][f] for f in frames])
            segment.update(track_id=key, split_from=tid)
            rows[key] = segment
        audit["splits"].append(
            {
                "track_id": tid,
                "new_track_id": next_id,
                "pair": [i, j],
                "overlapping_frames": same,
                "separate_frames": separate,
            }
        )


def _part_support(child, parent, c, p):
    if any(o.get("possible_fire_label") for o in c.values()):
        return None  # Let the fixed-asset pass check for a cabinet behind the vehicle.
    hint = child.get("part_of_class")
    cls = parent["class_name"]
    if parent.get("part_of_class"):
        return None
    if hint:
        if not (_compatible(hint, cls) or (hint in VEHICLES and cls in VEHICLES)):
            return None
    elif cls not in VEHICLES or child["class_name"] not in VEHICLES | SIGNS:
        return None
    shared = c.keys() & p.keys()
    if len(shared) < 3:
        return None
    hits = []
    for f in sorted(shared):
        x, y = c[f]["box"], p[f]["box"]
        if (
            _area(x) <= (0.45 if hint else 0.20) * _area(y)
            and _overlap(x, y) >= 0.90 * _area(x)
            and abs(c[f]["depth_m"] - p[f]["depth_m"]) <= (1.05 if cls in VEHICLES else 0.40)
        ):
            hits.append(f)
    if len(hits) < max(3, 0.75 * len(shared), 0.3 * len(c)):
        return None
    # Without a semantic hint, require a majority of the child's own
    # observations, including its strongest view, to agree on this parent.
    if not hint and (2 * len(hits) <= len(c) or child["best_frame"] not in hits):
        return None
    return {
        "track_id": child["track_id"],
        "parent_id": parent["track_id"],
        "supported_frames": hits,
        "common_frames": len(shared),
        "reason": "contained_depth_consistent",
    }


def _other_views(point, views, poses, k, vehicle):
    """Test a world point against up to 12 measured boxes and their depths."""
    hits = []
    samples = sorted(views)[:: max(1, math.ceil(len(views) / 12))]
    for f in samples:
        if f not in poses:
            continue
        pose = poses[f]
        local = pose[:3, :3].T @ (point - pose[:3, 3])
        z = local[2]
        if z <= 0 or abs(z - views[f]["depth_m"]) > (0.85 if vehicle else 0.4):
            continue
        u, v = (k @ local)[:2] / z
        x1, y1, x2, y2 = views[f]["box"]
        if x1 <= u <= x2 and y1 <= v <= y2:
            hits.append(f)
    if len(hits) < max(3, 0.75 * len(samples)):
        return []
    return hits


def _duplicate(a, b, d, x, y, poses, k, audit):
    cls = a["class_name"]
    pair = [a["track_id"], b["track_id"]]
    if not _compatible(cls, b["class_name"]) or not x or not y:
        return None
    vehicle = cls in VEHICLES
    if d > (3.5 if vehicle else 2):
        return None
    common = len(x.keys() & y.keys())
    if common:
        same, separate = _relations(x, y, vehicle)
        if separate:
            audit["conflicts"].append(
                {
                    "pair": pair,
                    "reason": "separate_in_common_frame",
                    "common_frames": common,
                    "separate_frames": separate,
                    "overlapping_frames": same,
                }
            )
            return None
        # Track-wide medians may drift between visits. Compare the two map
        # estimates in the same views under sustained overlap.
        sustained = (
            len(same) >= max(6, 0.9 * common)
            and np.median([math.dist(x[f]["position_m"], y[f]["position_m"]) for f in same]) <= 0.2
        )
        if len(same) >= max(2, 0.75 * common) and (
            d <= (1.5 if vehicle else 0.65) or (sustained and d <= 1.0)
        ):
            return {
                "pair": pair,
                "reason": "same_frame_overlap",
                "supported_frames": same,
                "common_frames": common,
            }
        return None
    if not poses or k is None or d > (1.35 if vehicle else 0.5):
        return None
    # A new semantic label alone is insufficient to join disjoint fragments.
    if cls != b["class_name"]:
        return None
    sizes = [np.linalg.norm(t["dimensions_m"]) for t in (a, b)]
    if max(sizes) > 2.2 * min(sizes):
        return None
    f1 = _other_views(np.asarray(a["position_m"]), y, poses, k, vehicle)
    if not f1:
        return None
    f2 = _other_views(np.asarray(b["position_m"]), x, poses, k, vehicle)
    if not f2:
        return None
    if max(math.dist(poses[u][:3, 3], poses[v][:3, 3]) for u in f1 for v in f2) < 0.25:
        return None
    return {"pair": pair, "reason": "reciprocal_reprojection", "supported_frames": sorted(f1 + f2)}


def _group(rows, evidence, poses, k, audit):
    adjacent = defaultdict(dict)
    nominations = defaultdict(list)
    for i, j, d in _nearby(rows):
        for c, p in ((i, j), (j, i)):
            result = _part_support(rows[c], rows[p], evidence[c], evidence[p])
            if result is not None:
                nominations[c].append(result)
        if not rows[i].get("part_of_class") and not rows[j].get("part_of_class"):
            dup = _duplicate(rows[i], rows[j], d, evidence[i], evidence[j], poses, k, audit)
            if dup is not None:
                adjacent[i][j] = adjacent[j][i] = dup

    # Do not form parent cycles. Require an unambiguous whole, even when
    # two overlapping cars could both contain the same foreground fragment.
    assigned = {}
    for tid, choices in nominations.items():
        valid = [x for x in choices if x["parent_id"] not in nominations]
        valid.sort(key=lambda x: (-len(x["supported_frames"]), x["parent_id"]))
        if not valid:
            continue
        if len(valid) > 1 and len(valid[1]["supported_frames"]) >= 0.8 * len(valid[0]["supported_frames"]):
            audit["conflicts"].append({"track_id": tid, "reason": "ambiguous_parent", "choices": valid})
            continue
        assigned[tid] = valid[0]

    # All cross-pairs must independently pass. An A-B-C bridge cannot override
    # disjoint A and C in a shared frame.
    groups = {}
    owner = {}
    for tid in sorted(rows, key=lambda i: (-rows[i]["num_obs"], i)):
        if tid in assigned:
            continue
        if rows[tid].get("part_of_class"):
            audit["unresolved_parts"].append(rows[tid])
            continue
        compatible = {owner[j] for j in adjacent[tid] if j in owner}
        choices = [g for g in compatible if groups[g].issubset(adjacent[tid])]
        if choices:
            g = min(choices, key=lambda x: (math.dist(rows[x]["position_m"], rows[tid]["position_m"]), x))
            audit["merges"].append(
                {"track_id": tid, "parent_id": g, "evidence": [adjacent[tid][j] for j in sorted(groups[g])]}
            )
        else:
            g = tid
            groups[g] = set()
        groups[g].add(tid)
        owner[tid] = g

    parts = defaultdict(list)
    for tid, info in assigned.items():
        g = owner[info["parent_id"]]
        parts[g].append(rows[tid])
        audit["parts"].append(dict(info, instance_id=g))
    return groups, parts


def _combine(primary, members, parts):
    result = dict(primary)
    if len(members) > 1:
        frames = defaultdict(list)
        for t in members:
            for o in t["observations"]:
                frames[o["frame_idx"]].append(o)
        selected = []
        alternate = []
        for f in sorted(frames):
            options = sorted(frames[f], key=_quality, reverse=True)
            selected.append(options[0])
            alternate.extend(options[1:])
        result = _rebuild(primary, selected)
        result["duplicate_observations"] = alternate
        if not all("dimensions_m" in o for o in selected):
            result["dimensions_m"] = (
                np.average(
                    [t["dimensions_m"] for t in members], axis=0, weights=[t["num_obs"] for t in members]
                )
                .round(4)
                .tolist()
            )
    result["merged_track_ids"] = sorted({i for t in members for i in t["merged_track_ids"]})
    result["part_track_ids"] = sorted({i for t in parts for i in t["merged_track_ids"]})
    result["parts"] = sorted(parts, key=lambda t: t["track_id"])
    return result


def _source_key(row, obs):
    return obs.get("source_track_id", row["track_id"]), obs["frame_idx"]


def _refined_views(evidence, poses):
    """Validate the independent evidence separately from immutable detector observations."""
    views = sorted(evidence, key=lambda view: view["frame_idx"])
    frames = [view["frame_idx"] for view in views]
    if len(frames) < 3 or len(frames) != len(set(frames)):
        raise ValueError("Furniture instance requires three distinct evidence frames")
    for view in views:
        frame = view["frame_idx"]
        if frame < 0 or (poses is not None and frame not in poses):
            raise ValueError(f"Invalid furniture evidence frame: {frame}")
        box, point, size = view["box"], view["position_m"], view["dimensions_m"]
        if (len(box) != 4 or len(point) != 3 or len(size) != 3 or _area(box) <= 0
                or any(not math.isfinite(x) for x in (*box, *point, *size)) or min(size) <= 0
                or not math.isfinite(view["depth_m"]) or view["depth_m"] <= 0
                or not 0 <= view["conf"] <= 1 or not math.isfinite(view["quality"]) or not view["source"]):
            raise ValueError(f"Invalid furniture evidence geometry in frame {frame}")
    return views


def _apply_furniture_resolution(merged, resolution, audit, poses, track_ids):
    """Conserve each raw observation while applying a separately derived assignment."""
    existing = {t["track_id"]: t for t in merged}
    consumed = resolution["consumed_track_ids"]
    selected = set(consumed)
    if len(selected) != len(consumed) or not selected <= existing.keys():
        raise ValueError("Unknown or duplicate furniture source instance")

    remaining = {}
    for tid in sorted(selected):
        row = existing[tid]
        if not row.get("observations"):
            raise ValueError(f"Furniture source instance has no auditable observations: {tid}")
        for contribution in [row, *row.get("parts", [])]:
            if contribution is not row and contribution.get("parts"):
                raise ValueError(f"Nested parts cannot be reassigned for furniture source {tid}")
            for obs in [*contribution.get("observations", []), *contribution.get("duplicate_observations", [])]:
                key = _source_key(contribution, obs)
                if key in remaining:
                    raise ValueError(f"Duplicate furniture source observation: {key}")
                remaining[key] = obs

    def take(key):
        key = tuple(key)
        if key not in remaining:
            raise ValueError(f"Unknown or repeated furniture observation: {key}")
        return remaining.pop(key)

    output = [t for t in merged if t["track_id"] not in selected]
    used_ids = {t["track_id"] for t in output}
    instances = sorted(resolution["instances"], key=lambda item: (
        item["template_track_id"], item["instance_type"], sorted(map(tuple, item["main_keys"]))))
    for item in instances:
        template_id = item["template_track_id"]
        if template_id not in selected or not item["instance_type"]:
            raise ValueError(f"Furniture reconstruction uses invalid template: {template_id}")
        views = _refined_views(item["evidence"], poses)
        best = max(views, key=lambda view: view["quality"])
        by_frame = defaultdict(list)
        for key in item["main_keys"]:
            obs = take(key)
            by_frame[obs["frame_idx"]].append(obs)
        if not by_frame:
            raise ValueError(f"Furniture instance has no source observations: {template_id}")
        for options in by_frame.values():
            options.sort(key=_quality, reverse=True)
        main = [options[0] for options in by_frame.values()]
        alternate = sorted((o for options in by_frame.values() for o in options[1:]), key=lambda o: o["frame_idx"])
        parts = defaultdict(list)
        for key in item["part_keys"]:
            parts[key[0]].append(take(key))

        tid = template_id
        if tid in used_ids:
            tid = next(track_ids)
        used_ids.add(tid)
        instance = _rebuild(existing[template_id], main)
        instance.update(
            track_id=tid,
            class_name="furniture",
            mobility="movable",
            instance_type=item["instance_type"],
            instance_views=views,
            furniture_reconstructed=True,
            duplicate_observations=alternate,
            first_frame=min(instance["first_frame"], views[0]["frame_idx"]),
            last_frame=max(instance["last_frame"], views[-1]["frame_idx"]),
            best_frame=best["frame_idx"],
            best_box=best["box"],
            best_truncated=best.get("truncated", False),
            best_score=best["quality"],
            position_m=np.median([v["position_m"] for v in views], axis=0).round(4).tolist(),
            dimensions_m=np.median([v["dimensions_m"] for v in views], axis=0).round(4).tolist(),
            sources=sorted(set(instance["sources"]) | {v["source"] for v in views}),
            merged_track_ids=sorted({o["source_track_id"] for o in main + alternate}),
            part_track_ids=sorted(parts),
            parts=[{"track_id": s, "observations": sorted(os, key=lambda o: o["frame_idx"])}
                   for s, os in sorted(parts.items())],
        )
        if "furniture_review" in item:
            instance["furniture_review"] = item["furniture_review"]
        output.append(instance)
        audit["furniture_instances"].append({
            "track_id": tid, "template_track_id": template_id, "instance_type": instance["instance_type"],
            "source_track_ids": instance["merged_track_ids"], "part_track_ids": instance["part_track_ids"],
            "refined_frames": [v["frame_idx"] for v in views],
        })

    held = defaultdict(list)
    for entry in resolution["held"]:
        key, reason = entry["key"], entry["reason"]
        if not isinstance(reason, str) or not reason:
            raise ValueError(f"Furniture hold needs a reason: {key}")
        held[key[0], reason].append(take(key))
    if remaining:
        raise ValueError(f"Furniture decision is missing source observations, starting with {min(remaining)}")
    audit["held_furniture"].extend(
        {"track_id": tid, "reason": reason, "observations": sorted(obs, key=lambda o: o["frame_idx"])}
        for (tid, reason), obs in sorted(held.items())
    )
    return sorted(output, key=lambda row: row["track_id"])


def fuse_instances(raw: list[dict], *, poses=None, camera_k=None, furniture_resolver=None, track_ids=None) -> tuple[list[dict], dict]:
    """Deduplicate post-pass observations. Preserve raw track identity for review.

    poses maps frame indices to camera-to-map transforms. Without intrinsics
    and poses, only measured same-frame support can authorize a join.
    The optional furniture resolver partitions selected fused observations into
    reconstructed instances, their parts and held evidence.
    """
    start = time.perf_counter()
    audit = {key: [] for key in ("merges", "parts", "conflicts", "splits", "unresolved_parts", "held_motion")}
    rows = {}
    seen = set()
    embedded_parts = 0
    for src in raw:
        tid = src["track_id"]
        if tid in seen:
            raise ValueError(f"Duplicate track id {tid}")
        seen.add(tid)
        row = dict(src, merged_track_ids=src.get("merged_track_ids", [tid]))
        if src.get("observations"):
            obs = [dict(o, source_track_id=o.get("source_track_id", tid)) for o in src["observations"]]
            views = {v["frame"]: v for v in src.get("semantic_review", {}).get("views", [])}
            for o in obs:
                v = views.get(o["frame_idx"])
                if v and v["box"] == o["box"]:
                    o["review_action"] = v["action"]
            frames = [o["frame_idx"] for o in obs]
            if (
                len(set(frames)) != len(frames)
                or frames != src["frames"]
                or src["num_obs"] != len(obs)
                or src["best_frame"] not in frames
                or any(_area(o["box"]) <= 0 for o in obs)
            ):
                raise ValueError(f"Invalid observation support for track {tid}")
            row["observations"] = obs
            embedded_parts += sum(len(o.get("parts", [])) for o in obs)
        if src.get("motion_state", "static") not in {"static", "parked"}:
            audit["held_motion"].append(row)
        else:
            rows[tid] = row

    if track_ids is None:
        track_ids = count(max(seen, default=0) + 1)
    _split_switches(rows, audit, track_ids)
    evidence = {i: _evidence(t) for i, t in rows.items()}
    groups, parts = _group(rows, evidence, poses, camera_k, audit)
    merged = [_combine(rows[g], [rows[i] for i in sorted(groups[g])], parts[g]) for g in sorted(groups)]
    if furniture_resolver is not None:
        audit.update(furniture_instances=[], held_furniture=[])
        decision = furniture_resolver(merged)
        if decision is not None:
            merged = _apply_furniture_resolution(merged, decision, audit, poses, track_ids)
    audit["summary"] = {
        "input_tracks": len(raw),
        "instances": len(merged),
        "embedded_part_observations": embedded_parts,
        **{key: len(val) for key, val in audit.items()},
        "elapsed_s": round(time.perf_counter() - start, 5),
    }
    return merged, audit
