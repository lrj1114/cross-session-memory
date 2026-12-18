"""Post-pass reconstruction of fixed facilities from the measured detector boxes.

All decisions are within a recording. Geometry proposes a physical instance,
not a historical entity. The latter is assigned downstream by the updater.
"""

from __future__ import annotations

import math
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from instance_fusion import _area, _overlap, _rebuild, _source_key

BOXES = {"trash_can", "fire_cabinet", "electrical_box"}
FACADES = {"building", "railing"}
TARGETS = BOXES | FACADES | {"lamp_post", "bench"}


def _size(o, k):
    x, y, r, b = o["box"]
    return (r - x) * o["depth_m"] / k[0, 0], (b - y) * o["depth_m"] / k[1, 1]


def _cover(a, b):
    return _overlap(a, b) / max(1.0, min(_area(a), _area(b)))


def _xy(t):
    return t["position_m"][:2]


def _shape(o, k, kind):
    w, h = _size(o, k)
    ratio = w / max(h, 1e-6)
    if kind == "lamp_post":
        return 0.05 <= ratio <= 0.54 and 1.65 <= h <= 6.5 and w <= 2.4
    if kind == "bench":
        return 0.52 <= ratio <= 4.0 and 0.7 <= w <= 3.7 and 0.42 <= h <= 1.8
    if kind == "cabinet":
        return 0.34 <= ratio <= 1.95 and 0.3 <= w <= 1.9 and 0.55 <= h <= 1.65
    if kind == "vent":
        return ratio >= 1.55 and 0.20 <= h <= 2 and w >= 0.65
    return True


def _views(t, k, kind):
    return {o["frame_idx"]: o for o in t["observations"] if _shape(o, k, kind)}


def _source_views(row):
    return [*row["observations"], *row.get("duplicate_observations", [])]


def _pixel_center(o):
    x, y, r, b = o["box"]
    return np.array([(x + r) / 2, (y + b) / 2, 1.0])


def _bridge(a, b, poses, k, *, gap=4):
    """Confirm short track gaps by projecting one measured centre in both directions."""
    if not poses:
        return []
    hits = []
    inv = np.linalg.inv(k)
    for f in a:
        for g in range(f - gap, f + gap + 1):
            if g == f or g not in b or f not in poses or g not in poses:
                continue
            for i, j, src, dst in ((f, g, a[f], b[g]), (g, f, b[g], a[f])):
                pi, pj = poses[i], poses[j]
                world = pi[:3, :3] @ (inv @ _pixel_center(src) * src["depth_m"]) + pi[:3, 3]
                local = pj[:3, :3].T @ (world - pj[:3, 3])
                if local[2] <= 0 or abs(local[2] - dst["depth_m"]) > 1.8:
                    break
                u, v = (k @ local)[:2] / local[2]
                x, y, r, s = dst["box"]
                if abs(u - (r + x) / 2) > (r - x) * 0.36 or abs(v - (s + y) / 2) > (s - y) * 0.37:
                    break
            else:
                hits.append([f, g])
    return hits


def _pair(x, y, family, poses, k):
    common = sorted(x.keys() & y.keys())
    support, veto = [], []
    for f in common:
        a, b = x[f], y[f]
        overlap = _cover(a["box"], b["box"])
        dz = abs(a["depth_m"] - b["depth_m"])
        # An oblique view of a bench may return a front leg for one
        # detector and the far end of the seat for the other.
        limit = {"lamp_post": 3.6, "bench": 1.65}.get(family, 1.45)
        if overlap >= 0.63 and dz <= limit:
            support.append(f)
        elif overlap < 0.12 and not (a.get("truncated") or b.get("truncated")):
            veto.append(f)
    if veto:
        return {"veto": veto}
    if len(support) >= max(2, 0.7 * len(common)):
        return {"shared": support}
    if len(common) <= 1 or (len(support) and len(common) <= 3):
        linked = _bridge(x, y, poses, k, gap=8 if family in ("bench", "lamp_post") else 4)
        if len(linked) >= 3 and len({v[0] for v in linked}) >= 2 and len({v[1] for v in linked}) >= 2:
            return {"projected": linked[:8]}
    return {}


def _projected_groups(rows, family, views, poses, k, audit):
    """Prefer direct witnesses and forbid conflicts across a proposed group."""
    members = {i: {i} for i in rows}
    witness, conflicts = {}, set()
    for i, j in combinations(sorted(rows), 2):
        if math.dist(_xy(rows[i]), _xy(rows[j])) > ({"lamp_post": 5.2, "cabinet": 1.7}.get(family, 4.0)):
            continue
        result = _pair(views[i], views[j], family, poses, k)
        if result.get("veto"):
            conflicts.add((i, j))
            audit["conflicts"].append({"pair": [i, j], "frames": result["veto"]})
        elif result and (family != "cabinet" or len(result.get("projected", [])) >= 5):
            witness[i, j] = result
    for (i, j), proof in sorted(witness.items(), key=lambda item: -len(next(iter(item[1].values())))):
        left, right = members[i], members[j]
        if left is right:
            continue
        if any(
            tuple(sorted((a, b))) in conflicts
            or math.dist(_xy(rows[a]), _xy(rows[b])) > (1.8 if family == "cabinet" else 5.7)
            for a in left
            for b in right
        ):
            continue
        group = left | right
        for v in group:
            members[v] = group
        audit["links"].append({"pair": [i, j], "kind": family, **proof})
    return [sorted(group) for i, group in members.items() if i == min(group)]


def _slatted(o, dataset):
    """Repeated parallel light/dark edges across a horizontal panel."""
    if dataset is None:
        return False
    path = Path(dataset) / "rgb" / f"{o['frame_idx']:06d}.png"
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE) if path.is_file() else None
    if image is None:
        return False
    x, y, r, b = o["box"]
    patch = image[y:b, x:r]
    if min(patch.shape) < 8:
        return False
    gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1)
    counts = []
    for fraction in np.linspace(0.2, 0.8, 7):
        c = int(fraction * patch.shape[1])
        xgrad = gx[:, c - 1 : c + 2].mean(1)
        ygrad = gy[:, c - 1 : c + 2].mean(1)
        signs = np.sign(ygrad[(abs(ygrad) > 18) & (abs(ygrad) > 1.5 * abs(xgrad))])
        counts.append(np.sum(signs[:-1] != signs[1:]))
    return np.median(counts) >= 5


def _facade_groups(rows, k, audit, dataset):
    """Recover a contiguous façade band, without joining independent street railings."""
    strips = {i: _views(t, k, "vent") for i, t in rows.items()}
    bases = {
        i
        for i, t in rows.items()
        if t["class_name"] == "building" and len(strips[i]) >= max(4, 0.30 * t["num_obs"])
    }
    # Tall crops also contain upper-storey windows. Fit the line using
    # the low panels only, not a track's median over different storeys.
    centres = {i: np.median([o["position_m"] for o in strips[i].values()], axis=0) for i in bases}
    graph = defaultdict(set)
    for i, j in combinations(sorted(bases), 2):
        a, b = centres[i], centres[j]
        if math.dist(a[:2], b[:2]) > 5.5 or abs(a[2] - b[2]) > 0.6:
            continue
        shared = strips[i].keys() & strips[j].keys()
        if len(shared) >= 2:
            graph[i].add(j)
            graph[j].add(i)
    used = set()
    for seed in sorted(bases):
        if seed in used:
            continue
        group, stack = set(), [seed]
        while stack:
            tid = stack.pop()
            if tid not in group:
                group.add(tid)
                stack.extend(graph[tid])
        if len(group) < 4:
            continue
        points = np.array([centres[i][:2] for i in sorted(group)])
        origin = points.mean(axis=0)
        _, _, axes = np.linalg.svd(points - origin, full_matrices=False)
        along, side = ((points - origin) @ axes.T).T
        if np.ptp(along) < 5 or np.max(np.abs(side)) > 1.3 or np.max(np.diff(sorted(along))) > 5.5:
            continue
        mean_z = float(np.median([centres[i][2] for i in group]))
        frames = defaultdict(list)
        for i in sorted(group):
            for f, o in strips[i].items():
                frames[f].append(o["box"])
        # Require evidence on multiple frames of this same wall. A nearby
        # object outside the observed band must remain independent.
        for i, t in rows.items():
            if i in group or i in used or i in bases:
                continue
            u, v = (np.asarray(_xy(t)) - origin) @ axes.T
            if not min(along) - 2 <= u <= max(along) + 2 or abs(v) > 3.5:
                continue
            hits = []
            for o in t["observations"]:
                f = o["frame_idx"]
                if f not in frames:
                    continue
                w, h = _size(o, k)
                x, y, r, b = o["box"]
                if f in strips[i] and abs(v) < 1.15:
                    if any(_cover(o["box"], box) > 0.58 for box in frames[f]):
                        hits.append(f)
                elif (
                    h > 2.7
                    and w > 3.5
                    and any(
                        max(0, min(r, X) - max(x, x0)) > 0.7 * (X - x0)
                        and y < y0
                        and b >= y0 - 0.25 * (b - y)
                        for x0, y0, X, Y in frames[f]
                    )
                ):
                    hits.append(f)
            if (
                len(hits) < 2
                and len(strips[i]) >= 5
                and abs(v) < 0.8
                and min(along) < u < max(along)
                and abs(t["position_m"][2] - mean_z) < 0.3
                and math.dist(points[np.argmin(abs(along - u))], _xy(t)) < 3.2
            ):
                candidates = sorted(strips[i].values(), key=lambda o: -o["quality"])[:7]
                slats = [o["frame_idx"] for o in candidates if _slatted(o, dataset)]
                if len(slats) >= 4:
                    hits = slats
                    audit["links"].append({"track_id": i, "kind": "coplanar_slats", "frames": slats})
                    group.add(i)
                    continue
            if len(hits) >= max(2, 0.14 * t["num_obs"]):
                group.add(i)
                audit["links"].append({"track_id": i, "kind": "facade_overlap", "shared": hits})
        used.update(group)
        members = [i for i in group if rows[i]["class_name"] == "building"]
        parent = max(
            members,
            key=lambda i: (
                sum(_size(o, k)[1] > 2.7 for o in rows[i]["observations"]),
                rows[i]["num_obs"],
                -i,
            ),
        )
        geometry = {
            "anchor_xy": origin.round(4).tolist(),
            "axis": axes[0].round(5).tolist(),
            "extent_m": round(float(np.ptp(along)), 3),
            "max_residual_m": round(float(max(abs(side))), 3),
        }
        audit["facades"].append({"parent_id": parent, "segments": sorted(group), "geometry": geometry})
        yield parent, sorted(group), geometry


def _round_marker(image, box):
    """Look for a compact circular marking on a metal panel, excluding large red labels."""
    x, y, r, b = box
    crop = image[y:b, x:r]
    if min(crop.shape[:2]) < 20:
        return False
    patch = cv2.resize(crop, (100, 100))
    h, s, v = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    red = ((h < 10) | (h > 170)) & (s >= 100) & (v >= 40)
    if red.mean() > 0.035 or np.mean(s < 75) < 0.45:
        return False
    _, _, stats, centres = cv2.connectedComponentsWithStats(red.astype(np.uint8))
    return any(
        20 <= area <= 200 and 0.4 <= w / h <= 1.65 and 38 <= u <= 77 and 37 <= v <= 75
        for (_, _, w, h, area), (u, v) in zip(stats[1:], centres[1:])
    )


def _looks_like_bin(views, dataset):
    if dataset is None:
        return []
    votes = []
    candidates = []
    for o in sorted(views.values(), key=lambda o: -o["quality"]):
        if o.get("truncated") or o["quality"] < 0.6 or any(abs(f - o["frame_idx"]) < 2 for f in candidates):
            continue
        candidates.append(o["frame_idx"])
        path = Path(dataset) / "rgb" / f"{o['frame_idx']:06d}.png"
        if path.exists():
            image = cv2.imread(str(path))
            if image is not None and _round_marker(image, o["box"]):
                votes.append(o["frame_idx"])
        if len(candidates) >= 5:
            break
    return votes


def _container_groups(rows, k, dataset, audit):
    """A complete object is required. Parts may be disjoint from each other."""
    views = {i: _views(t, k, "cabinet") for i, t in rows.items()}
    options = defaultdict(list)
    for i, t in rows.items():
        for j, parent in rows.items():
            if i == j or math.dist(_xy(t), _xy(parent)) > 1.6:
                continue
            hits, veto = [], []
            for o in t["observations"]:
                f = o["frame_idx"]
                if f not in views[j]:
                    continue
                target = views[j][f]
                a, b = o["box"], target["box"]
                ratio = _area(a) / _area(b)
                cover = _overlap(a, b) / _area(a)
                if ratio <= 1.12 and cover >= 0.75 and abs(o["depth_m"] - target["depth_m"]) <= 0.8:
                    hits.append(f)
                elif (
                    f in views[i]
                    and _cover(a, b) < 0.10
                    and not (o.get("truncated") or target.get("truncated"))
                ):
                    veto.append(f)
            # A single pair of narrow panels may sit side by side on the
            # same cabinet. Do not let this override multiple complete views.
            if len(veto) == 1 and len(hits) >= 8 and math.dist(_xy(t), _xy(parent)) < 0.30:
                f = veto[0]
                if min(_size(views[i][f], k)[0], _size(views[j][f], k)[0]) < 0.40:
                    veto.clear()
            if len(veto) == 1 and len(hits) >= 12 and math.dist(_xy(t), _xy(parent)) < 0.60:
                # The seam between two sides of a cabinet can produce a
                # tiny intersection. Never override completely disjoint boxes.
                f = veto[0]
                left, right = views[i][f], views[j][f]
                if (
                    _cover(left["box"], right["box"]) > 0
                    and min(_size(left, k)[0], _size(right, k)[0]) < 0.46
                    and abs(left["depth_m"] - right["depth_m"]) <= 0.8
                    and len(hits) >= 0.7 * len(set(views[j]) & set(t["frames"]))
                ):
                    veto.clear()
            if len(hits) >= max(3, 0.15 * min(t["num_obs"], len(views[j]))) and not veto:
                options[j].append((i, hits))
    used = set()
    for j in sorted(options, key=lambda idx: (-sum(len(v) for i, v in options[idx]), idx)):
        if j in used:
            continue
        parent = rows[j]
        viable = [(i, v) for i, v in options[j] if i not in used]
        if not viable:
            continue
        children = [i for i, v in viable]
        compact = [f for f, o in views[j].items() if (_size(o, k)[0] / _size(o, k)[1]) >= 0.65]
        visual = _looks_like_bin({f: views[j][f] for f in compact}, dataset) if len(compact) >= 3 else []
        is_bin = len(visual) >= 3 and len(compact) >= 0.45 * len(views[j])
        # Do not infer equipment identity from a neighbouring label. Keep the
        # most complete detection's class unless multiple views support a bin.
        name = "trash_can" if is_bin else parent["class_name"]
        audit["containers"].append(
            {
                "parent_id": j,
                "class_name": name,
                "marker_frames": visual,
                "parts": [{"track_id": i, "shared": v} for i, v in viable],
            }
        )
        used.update([j, *children])
        yield j, [j, *children], name, views[j]


def _raw_observations(t):
    for o in _source_views(t):
        if "source_track_id" not in o:
            o = dict(o, source_track_id=t["track_id"])
        yield o


def _pack(views, reason):
    by_id = defaultdict(list)
    for o in views:
        by_id[o["source_track_id"]].append(o)
    return [
        {
            "track_id": i,
            "reason": reason,
            "observations": sorted(group, key=lambda o: o["frame_idx"]),
        }
        for i, group in sorted(by_id.items())
    ]


def _best(row, obs):
    row.update(
        best_box=obs["box"],
        best_frame=obs["frame_idx"],
        best_score=obs["quality"],
        best_truncated=obs.get("truncated", False),
    )


def _assemble(rows, parent, members, family, audit, k, *, name=None, geometry=None, whole=False):
    """Keep part and context pixels out of the representative box and centre."""
    primary = rows[parent]
    name = name or primary["class_name"]
    frames = defaultdict(list)
    children = []
    held = []
    sources = set()
    for i in members:
        t = rows[i]
        for o in _raw_observations(t):
            if not whole and i != parent and family in ("facade", "cabinet"):
                w, h = _size(o, k)
                if family == "cabinet" and (w > 2.2 or h > 1.8):
                    held.append(o)
                else:
                    children.append(o)
            elif family in ("bench", "lamp_post", "cabinet") and not _shape(o, k, family):
                held.append(o)
            else:
                frames[o["frame_idx"]].append(o)
                sources.add(o["source_track_id"])
    if not frames:
        raise ValueError(f"No measured geometry for {family} {parent}")

    def quality(o):
        w, h = _size(o, k)
        score = o["quality"]
        if family == "lamp_post":
            score += 0.22 * (not o.get("truncated")) + 0.12 * (w / h >= 0.2)
            if o["box"][1] < 0.055 * k[1, 2]:
                score -= 0.28
        elif family == "bench":
            score += 0.15 * (o["source"] == "yolo11n") + 0.12 * (w / h > 1)
        elif family == "facade":
            score += min(h, 5) * 0.10
        return float(score), -o["source_track_id"]

    selected, alternate = [], []
    for f in sorted(frames):
        priority = sorted(frames[f], key=quality, reverse=True)
        selected.append(priority[0])
        alternate.extend(priority[1:])
    output = _rebuild(primary, selected)
    _best(output, max(selected, key=quality))
    if family == "lamp_post":
        # Thin poles often return background depth through the empty space
        # under the arm. Use the nearest third of shaft observations.
        limit = np.quantile([o["depth_m"] for o in selected], 0.36)
        near = [o["position_m"] for o in selected if o["depth_m"] <= limit]
        if len(near) >= 3:
            output["position_m"] = np.median(near, axis=0).round(4).tolist()
    if geometry:
        output["position_m"] = [*geometry["anchor_xy"], output["position_m"][2]]
        output["facade_geometry"] = geometry
    parts = _pack(children, "facade_segment" if family == "facade" else "contained_panel")
    output.update(
        class_name=name,
        merged_track_ids=sorted(sources),
        part_track_ids=[t["track_id"] for t in parts],
        parts=parts,
        structure_family=family,
        duplicate_observations=alternate,
    )
    if name != primary["class_name"]:
        output.update(
            original_class_name=primary["class_name"],
            class_correction="structure_evidence",
            mobility="movable" if name == "trash_can" else "immovable",
        )
    if held:
        audit["unresolved_parts"].extend(_pack(held, "incompatible_structure_size"))
    audit["instances"].append(
        {
            "track_id": parent,
            "input_ids": sorted(members),
            "class_name": name,
            "family": family,
            "primary": len(selected),
            "secondary": len(alternate),
            "parts": len(children),
            "held": len(held),
        }
    )
    return output


def _reunite_containers(result, pool, done, poses, k, audit):
    """Link repeated whole-cabinet views after the doors and lids have been assigned."""
    if not poses:
        return
    for name in sorted(BOXES):
        rows = {
            t["track_id"]: t
            for t in result
            if t["class_name"] == name and t.get("structure_family") == "cabinet"
        }
        rows.update({i: t for i, t in pool.items() if i not in done and t["class_name"] == name})
        views = {i: _views(t, k, "cabinet") for i, t in rows.items()}
        rows = {i: t for i, t in rows.items() if len(views[i]) >= 6}
        for group in _projected_groups(rows, "cabinet", views, poses, k, audit):
            if len(group) < 2:
                continue
            # Prefer a complete cabinet over a detector that alternates
            # between the cabinet and large context crops.
            parent = max(group, key=lambda i: (len(views[i]) / rows[i]["num_obs"], len(views[i]), -i))
            previous = [item for item in audit["instances"] if item["track_id"] in group]
            parts = [p for i in group for p in rows[i].get("parts", [])]
            # A panel remains evidence only, even after joining two segments.
            merged = _assemble(rows, parent, group, "cabinet", audit, k, whole=True)
            merged["parts"] = _pack([o for p in parts for o in p["observations"]], "contained_panel")
            merged["part_track_ids"] = [p["track_id"] for p in merged["parts"]]
            info = audit["instances"][-1]
            info["parts"] = sum(len(p["observations"]) for p in parts)
            info["held"] += sum(r["held"] for r in previous)
            info["input_ids"] = sorted(set(group).union(*(r["input_ids"] for r in previous)))
            for item in previous:
                audit["instances"].remove(item)
            result[:] = [t for t in result if t["track_id"] not in group]
            result.append(merged)
            done.update(group)


def _verify_sources(before, after, held):
    def keys(rows):
        return Counter(
            _source_key(t, o) for row in rows for t in (row, *row.get("parts", [])) for o in _source_views(t)
        )

    if keys(before) != keys([*after, *held]):
        raise ValueError("Structure assignment changed source observation multiplicities")


def _conflicting_category(rows, tracks, k):
    """Isolate a short, weak fragment of a well observed different class.

    A nearby traffic cone can be mistaken for a bench at the edge of the
    image, and an armrest can generate a spurious cabinet detection. Keep
    these as uncertain observations rather than transferring the label.
    """
    witnesses = defaultdict(list)
    for t in tracks:
        if t["class_name"] not in {"traffic_cone", "bench"} or t["num_obs"] < 18:
            continue
        for o in t.get("observations", []):
            if t["class_name"] != "bench" or _shape(o, k, "bench"):
                witnesses[o["frame_idx"]].append((t, o))
    for i, t in rows.items():
        if t["num_obs"] > 8:
            continue
        if t["class_name"] == "bench":
            stronger, depth = "traffic_cone", 0.20
        elif t["class_name"] in BOXES and len(_views(t, k, "cabinet")) < 2:
            stronger, depth = "bench", 1.55
        else:
            continue
        hits = defaultdict(list)
        for o in t["observations"]:
            f = o["frame_idx"]
            for parent, other in witnesses[f]:
                if parent["class_name"] != stronger or parent["num_obs"] < t["num_obs"] * 4:
                    continue
                if abs(o["depth_m"] - other["depth_m"]) <= depth and _cover(o["box"], other["box"]) >= 0.83:
                    hits[parent["track_id"]].append(f)
        for parent, frames in hits.items():
            if len(frames) >= max(3, 0.75 * t["num_obs"]):
                yield i, parent, frames
                break


def fuse_structures(tracks: list[dict], *, raw_tracks=None, dataset=None, poses=None, camera_k=None):
    """Refine one pass immediately after instance fusion and before cross-session assignment.

    raw_tracks contains the detector tracks before instance and semantic review.
    It is used for source verification only, never to promote a rejected object.
    """
    start = time.perf_counter()
    audit = {
        key: []
        for key in (
            "links",
            "conflicts",
            "facades",
            "containers",
            "instances",
            "unresolved_parts",
        )
    }
    k = None if camera_k is None else np.asarray(camera_k, dtype=float)
    if k is not None and (k.shape != (3, 3) or not np.isfinite(k).all() or min(k[0, 0], k[1, 1]) <= 0):
        raise ValueError("Expected valid camera intrinsics")
    pool = {
        t["track_id"]: t
        for t in tracks
        if k is not None
        and t["class_name"] in TARGETS
        and t.get("observations")
        and not t.get("parts")
        and not t.get("furniture_reconstructed")
    }
    if len({t["track_id"] for t in tracks}) != len(tracks):
        raise ValueError("Duplicate input track id")
    if raw_tracks:
        known = {t["track_id"] for t in raw_tracks}
        if any(_source_key(t, o)[0] not in known for t in pool.values() for o in _source_views(t)):
            raise ValueError("Structure observation missing from input stream")
    result = [t for t in tracks if t["track_id"] not in pool]
    done = set()

    def subset(classes):
        return {i: t for i, t in sorted(pool.items()) if t["class_name"] in classes and i not in done}

    if pool:
        for i, parent, shared in _conflicting_category(pool, tracks, k):
            audit["conflicts"].append(
                {
                    "pair": [i, parent],
                    "frames": shared,
                    "reason": "conflicting_category",
                }
            )
            audit["unresolved_parts"].extend(_pack(_raw_observations(pool[i]), "conflicting_category"))
            done.add(i)

    for parent, group, geo in _facade_groups(subset(FACADES), k, audit, dataset):
        result.append(_assemble(pool, parent, group, "facade", audit, k, geometry=geo))
        done.update(group)

    for parent, group, name, _ in _container_groups(subset(BOXES), k, dataset, audit):
        result.append(_assemble(pool, parent, group, "cabinet", audit, k, name=name))
        done.update(group)

    if pool:
        _reunite_containers(result, pool, done, poses, k, audit)

    # A row composed of tree canopy, a large wall crop or a sliver of
    # pavement is not a plausible litter bin, even if its detector is sure.
    for i, t in subset({"fire_cabinet", "trash_can"}).items():
        plausible = _views(t, k, "cabinet")
        if len(plausible) >= max(3, 0.35 * t["num_obs"]):
            continue
        sizes = np.median([_size(o, k) for o in t["observations"]], axis=0)
        # Isolated side crops and labels cannot establish an extra item.
        # Keep them for review when a complete box already occupies the
        # vicinity. Do not attach them to that box without shared pixels.
        nearby = any(
            p["class_name"] == t["class_name"]
            and math.dist(_xy(p), _xy(t)) < 1.7
            and len(set(p["frames"]) & set(t["frames"])) >= 3
            for p in result
            if p.get("structure_family") == "cabinet"
        )
        if t["class_name"] == "trash_can" and sum(not o.get("truncated") for o in plausible.values()) < 2:
            nearby |= any(
                j != i
                and a["class_name"] == "trash_can"
                and math.dist(_xy(a), _xy(t)) < 1.7
                and len(_views(a, k, "cabinet")) >= 8
                and len(set(a["frames"]) & set(t["frames"])) >= 3
                for j, a in pool.items()
            )
        if nearby or sizes[1] > 2.1 or sizes[0] > 2.6:
            audit["unresolved_parts"].extend(_pack(_raw_observations(t), "incompatible_container_extent"))
            done.add(i)
    for family in ("bench", "lamp_post", "railing"):
        rows = subset({family})
        views = {i: _views(t, k, family) for i, t in rows.items()}
        for group in _projected_groups(rows, family, views, poses, k, audit):
            valid = sum(len(views[i]) for i in group)
            count = sum(len(rows[i]["observations"]) for i in group)
            near_anchor = any(
                len(views[j]) >= 4 and j not in group and math.dist(_xy(rows[i]), _xy(rows[j])) < 5.5
                for i in group
                for j in rows
            )
            clipped = family == "lamp_post" and all(
                o.get("truncated") and min(o["box"][0], 2 * k[0, 2] - o["box"][2]) <= 0.02 * k[0, 2]
                for i in group
                for o in views[i].values()
            )
            if (
                family in ("lamp_post", "bench")
                and near_anchor
                and (valid < 2 or valid < 0.30 * count or clipped)
            ):
                # A canopy-sized or severely clipped region has no supported
                # facility geometry. Keep the original boxes outside QA.
                for i in group:
                    audit["unresolved_parts"].extend(
                        _pack(_raw_observations(rows[i]), "insufficient_structure_shape")
                    )
                done.update(group)
                continue
            if len(group) == 1 or not valid:
                continue
            parent = max(group, key=lambda i: (len(views[i]), rows[i]["best_score"], -i))
            result.append(_assemble(pool, parent, group, family, audit, k))
            done.update(group)
    result.extend(t for i, t in pool.items() if i not in done)
    result.sort(key=lambda t: t["track_id"])
    _verify_sources(tracks, result, audit["unresolved_parts"])
    audit["summary"] = {
        "input_tracks": len(tracks),
        "instances": len(result),
        "resolved_groups": len(audit["instances"]),
        "held_observations": sum(len(t["observations"]) for t in audit["unresolved_parts"]),
        "elapsed_s": round(time.perf_counter() - start, 5),
    }
    return result, audit
