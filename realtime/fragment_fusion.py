"""Reconcile fragmented static objects after semantic and physical row review.

Use independent co-visible boxes as negative witnesses, and geometry specific
to each family for positive witnesses. A cluster needs a common anchor. Extra
context boxes can never form a bridge, select a crop or vote on position.
"""

from __future__ import annotations

import math
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from ground_fusion import fuse_ground_parts
from instance_fusion import _area, _nearby, _overlap, _quality, _rebuild

COVERS = {"drain_grate", "manhole_cover", "manhole"}
BIKES = {"bicycle", "motorcycle", "scooter"}
SIGNS = {"sign", "pillar"}
FAMILIES = COVERS | BIKES | SIGNS | {"tree"}


def _eligible(row):
    return (
        row["class_name"] in FAMILIES
        and row.get("observations")
        and row.get("motion_state", "static") in {"static", "parked"}
        and not any(
            row.get(key)
            for key in (
                "row_instance",
                "group_observation",
                "group_entity_id",
                "part_of_class",
                "furniture_review",
                "structure_family",
                "fragment_track_ids",
            )
        )
    )


def _appearance_check(dataset):
    """Cache small hue signatures, never decoded frames. Missing RGB abstains."""

    @lru_cache(maxsize=512)
    def signature(frame, box):
        if dataset is None:
            return None
        path = Path(dataset) / "rgb" / f"{frame:06d}.png"
        if not path.is_file():
            return None
        image = cv2.imread(str(path))
        if image is None:
            return None
        x, y, r, b = box
        crop = image[max(y, 0) : b, max(x, 0) : r]
        if crop.size == 0 or crop.shape[0] < 3:
            return None
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

        def histogram(part):
            mask = cv2.inRange(part, (0, 75, 40), (180, 255, 255))
            return cv2.calcHist([part], [0], mask, [18], [0, 180]).ravel() / mask.size

        bands = np.array([histogram(part) for part in np.array_split(hsv, 3)])
        # A hue near a bin boundary may alternate between its two neighbors.
        return histogram(hsv), bands + np.roll(bands, -1, axis=1)

    return signature


def _background_switch(a, b, p, q, signature):
    """Only disregard a colorless conflict against two chromatic references."""
    x, y = (signature(t["best_frame"], tuple(t["best_box"])) for t in (a, b))
    if x is None or y is None:
        return []
    common = np.minimum(x[0], y[0])
    # A partial crop can include a post. Permit adjacent hue bins only
    # when the two reference faces are independently co-located in RGB.
    partial = common.max() < 0.30
    if partial:
        r, s = a["best_box"], b["best_box"]
        if a["best_frame"] != b["best_frame"] or _overlap(r, s) < 0.7 * min(_area(r), _area(s)):
            return []
        common = np.minimum(x[1].mean(axis=0), y[1].mean(axis=0))
        if common.max() < 0.30:
            return []
    hue = common.argmax()
    result = []
    for row, obs in ((a, p), (b, q)):
        if partial:
            x, y, r, btm = row["best_box"]
            ratio = _panel_size(obs)[1] / ((r - x) / (btm - y))
            if 0.5 <= ratio <= 2:
                continue
        hist = signature(obs["frame_idx"], tuple(obs["box"]))
        if hist is not None and (hist[1][:, hue].mean() if partial else hist[0][hue]) < 0.03:
            result.append((row["track_id"], obs["frame_idx"]))
    return result


def _panel_size(obs):
    """Width times depth is proportional to physical width for a common camera."""
    x, y, r, b = obs["box"]
    return (r - x) * obs["depth_m"], (r - x) / (b - y)


def _matching_panels(a, b, signature):
    """Verify two distinctive, similarly sized faces even when nearby signs share a hue."""
    if a["class_name"] != "sign" or b["class_name"] != "sign":
        return None
    refs = []
    for row in (a, b):
        ref = next((o for o in row["observations"] if o["frame_idx"] == row["best_frame"]), None)
        if ref is None or ref.get("truncated") or ref["conf"] < 0.6:
            return None
        refs.append(ref)
    if any(min(u, v) < 0.75 * max(u, v) for u, v in zip(*map(_panel_size, refs))):
        return None
    x, y = (signature(o["frame_idx"], tuple(o["box"])) for o in refs)
    if x is None or y is None:
        return None
    common = np.minimum(x[1].mean(axis=0), y[1].mean(axis=0))
    hue = int(common.argmax())
    p, q = x[1][:, hue], y[1][:, hue]
    if common[hue] < 0.30 or min(np.ptp(p), np.ptp(q)) < 0.35 or np.abs(p - q).mean() > 0.15:
        return None
    return hue


def _panel_reprojection(a, b, x, y, conflicts, outliers, poses, k, signature):
    """Guard against a temporary switch to a smaller, similarly colored sign.

    Only a measured shape *and* size change may resolve a conflict. Clipped
    boxes are inconclusive. Require reciprocal matches after removing suspect
    views and verify the spatial color pattern on the matched views.
    """
    if not poses or k is None:
        return None
    hue = _matching_panels(a, b, signature)
    if hue is None:
        return None
    filtered, bad, oversized = [], set(outliers), []
    for row, obs in ((a, x), (b, y)):
        width, aspect = _panel_size(obs[row["best_frame"]])
        keep = {}
        for f, o in obs.items():
            w, ar = _panel_size(o)
            key = (row["track_id"], f)
            if key in bad:
                continue
            if w < 0.75 * width and w / ar > 1.5 * width / aspect:
                # A laterally clipped face should not appear taller. A
                # full-width box may legitimately include a post. Do not
                # waive a simultaneous separation on this cue alone.
                oversized.append(key)
                continue
            if o.get("truncated"):
                continue
            if (w < 0.60 * width and ar < 0.66 * aspect) or (w > 1.7 * width and ar > 1.5 * aspect):
                bad.add(key)
            elif 0.5 * width <= w <= 1.5 * width and 0.65 * aspect <= ar <= 1.5 * aspect:
                keep[f] = o
        filtered.append(keep)
    if set(conflicts) - {f for _, f in bad}:
        return None
    left, right = filtered
    forward, reverse = _projected_pairs(left, right, poses, k), _projected_pairs(right, left, poses, k)
    if min(len(forward), len(reverse)) < 3:
        return None
    for f, g in forward + [[j, i] for i, j in reverse]:
        p, q = (signature(i, tuple(obs[i]["box"])) for obs, i in ((left, f), (right, g)))
        if p is None or q is None or np.abs(p[1][:, hue] - q[1][:, hue]).mean() > 0.20:
            return None
    return {
        "reason": "sign_panel_reprojection",
        "projected": forward,
        "reverse": reverse,
        "outliers": sorted(bad.union(oversized)),
    }


def _union(p, q):
    return [op(x, y) for op, x, y in zip((min, min, max, max), p["box"], q["box"])]


def _seam(p, q):
    """Require contiguous, similarly sized sections on the same ground plane."""
    a, b = p["box"], q["box"]
    if (
        p.get("truncated")
        or q.get("truncated")
        or abs(p["position_m"][2] - q["position_m"][2]) > 0.20
        or not 0.32 <= math.dist(p["position_m"], q["position_m"]) <= 1.30
    ):
        return False
    small, large = sorted((_area(a), _area(b)))
    if small < 0.35 * large or _overlap(a, b) > 0.40 * small:
        return False
    spans = [
        (min(a[i + 2], b[i + 2]) - max(a[i], b[i])) / min(a[i + 2] - a[i], b[i + 2] - b[i]) for i in (0, 1)
    ]
    return min(spans) >= -0.06 and max(spans) >= 0.15


def _post(p, q, *, strict=True):
    """A pole is narrow, directly below the face, and at the same depth."""
    face, base = sorted((p["box"], q["box"]), key=lambda box: box[1])
    w = face[2] - face[0]
    return (
        base[2] - base[0] < (0.5 if strict else 1.2) * w
        and base[3] - base[1] >= 1.7 * (base[2] - base[0])
        and abs((base[0] + base[2]) - (face[0] + face[2])) <= 0.60 * w
        and abs(base[1] - face[3]) <= (0.25 if strict else 0.7) * (base[3] - base[1])
        and abs(p["depth_m"] - q["depth_m"]) <= 0.45
    )


def _projected_pairs(x, y, poses, k):
    """Project a short distance in time to resolve alternating detector labels.

    Match at most once per view on each side. These projected rectangles are
    used solely for comparison and never published as measured observations.
    """
    if not poses or k is None:
        return []
    inv = np.linalg.inv(k)
    hits = []
    used = set()
    for f, p in x.items():
        if f not in poses:
            continue
        left, top, right, bottom = p["box"]
        ray = inv @ [(left + right) / 2, (top + bottom) / 2, 1]
        point = poses[f][:3, :3] @ (ray * p["depth_m"]) + poses[f][:3, 3]
        for offset in (-1, 1, -2, 2, -3, 3):
            g = f + offset
            if g not in y or g not in poses or g in used:
                continue
            local = poses[g][:3, :3].T @ (point - poses[g][:3, 3])
            z = local[2]
            if z <= 0 or abs(z - y[g]["depth_m"]) > 0.65:
                continue
            u, v = (k @ local)[:2] / z
            dx = 0.5 * (right - left) * p["depth_m"] / z
            dy = 0.5 * (bottom - top) * p["depth_m"] / z
            a, b = (u - dx, v - dy, u + dx, v + dy), y[g]["box"]
            inter = _overlap(a, b)
            if inter >= 0.75 * min(_area(a), _area(b)) and inter >= 0.30 * (_area(a) + _area(b) - inter):
                hits.append([f, g])
                used.add(g)
                break
    return hits


def _family(a, b):
    labels = {a["class_name"], b["class_name"]}
    if labels <= SIGNS and "sign" in labels:
        return "sign"
    if labels <= BIKES | {"sign"} and labels & BIKES:
        colors = {(row.get("appearance") or {}).get("color") for row in (a, b)}
        return "bike" if len(colors - {None, ""}) < 2 else None
    if labels == {"tree"}:
        return "tree"
    if len(labels) == 1 and labels <= COVERS:
        shapes = {(row.get("category_review") or {}).get("shape") for row in (a, b)}
        if not {"cover", "grate"} <= shapes:
            return "grate" if labels == {"drain_grate"} and "cover" not in shapes else "cover"
    return None


def _context(row):
    return (row.get("category_review") or {}).get("action") == "fragment"


def _relation(a, b, x, y, distance, poses, k, signature):
    family = _family(a, b)
    if family is None:
        return None
    ground, tree, sign, bike = (family == key for key in ("grate", "tree", "sign", "bike"))
    same_label = a["class_name"] == b["class_name"]
    common = sorted(x.keys() & y.keys())
    same, seams, posts, nested, trunks, separate, outliers, clipped = [], [], [], [], [], [], [], []
    for f in common:
        p, q = x[f], y[f]
        r, s = p["box"], q["box"]
        inter = _overlap(r, s)
        small, large = sorted((_area(r), _area(s)))
        ioa = inter / small
        iou = inter / (small + large - inter)
        gap = abs(p["depth_m"] - q["depth_m"])
        if sign and _post(p, q):
            posts.append(f)
        elif inter == 0 and sign and _post(p, q, strict=False) and min(p["conf"], q["conf"]) < 0.30:
            continue  # An uncertain crop of a vertical section cannot establish or veto a join.
        elif ground and _seam(p, q):
            seams.append(f)
        elif inter == 0:
            bad = _background_switch(a, b, p, q, signature) if sign and distance < 2.25 else []
            if bad:
                outliers.extend(bad)
            elif p.get("truncated") or q.get("truncated"):
                clipped.append(f)
            else:
                separate.append(f)
        elif ioa >= 0.72 or (sign and iou >= 0.38):
            if bike:
                if (iou >= 0.60 and gap < 1.5) or (iou >= 0.30 and gap <= 0.5):
                    same.append(f)
            elif iou >= 0.23 and gap <= 0.80:
                same.append(f)
            if small < 0.40 * large and ioa >= 0.85:
                nested.append(f)
                if tree and gap <= 0.9 and any(r[3] - r[1] > 2 * (r[2] - r[0]) for r in (r, s)):
                    trunks.append(f)

    pair = [a["track_id"], b["track_id"]]
    evidence = {"pair": pair, "distance_m": round(distance, 3), "common": len(common), "outliers": outliers}
    if separate or len(clipped) >= max(2, 0.15 * len(common)):
        if sign and same_label and same and distance <= 1.5:
            match = _panel_reprojection(a, b, x, y, separate + clipped, outliers, poses, k, signature)
            if match:
                excluded = {f for _, f in match["outliers"]}
                return dict(evidence, frames=[f for f in same if f not in excluded], **match)
        return dict(evidence, reason="separate", frames=separate, clipped_frames=clipped)
    # A rejected wide crop cannot provide an independent instance, even
    # if a handful of its temporal neighbors happen to be tight detections.
    if _context(a) or _context(b):
        child, parent = (a, b) if _context(a) else (b, a)
        review = child["category_review"]
        hits = sorted(set(review.get("supported_frames", [])) & set(common))
        if (
            ground
            and not _context(parent)
            and review.get("parent_id") == parent["track_id"]
            and len(hits) >= 3
        ):
            return dict(evidence, reason="context", frames=hits, context_id=child["track_id"])
        return None
    n = len(common) - len({f for _, f in outliers})
    xy = math.dist(a["position_m"][:2], b["position_m"][:2])
    if bike:
        if len(same) >= max(4, 0.75 * n) and distance <= 2.1:
            return dict(evidence, reason="two_wheeler", frames=same)
        # A repeated color on its own cannot distinguish neighboring bikes.
        # Use it only in conjunction with co-visible and reprojected matches.
        color = (a.get("appearance") or {}).get("color")
        if (
            color
            and color == (b.get("appearance") or {}).get("color")
            and distance <= 2
            and len(same) >= max(2, 0.30 * n)
        ):
            projected = _projected_pairs(x, y, poses, k)
            if len(projected) >= 3:
                return dict(evidence, reason="bike_appearance", frames=same, projected=projected)
        return None
    if ground and distance <= 1.5 and len(seams) >= max(3, 0.15 * n):
        return dict(evidence, reason="ground_seam", frames=seams)
    if sign and xy < 0.55 and len(posts) >= 3:
        return dict(evidence, reason="sign_post", frames=posts)
    if tree and xy < 1.7 and len(trunks) >= 3 and len(nested) >= 0.55 * n:
        return dict(evidence, reason="tree_trunk", frames=trunks)
    if distance <= 1.5 and len(same) >= max(3, 0.38 * n) and (not sign or same_label):
        return dict(evidence, reason="overlap", frames=same)
    # Two nearby covers can be distinct. For alternating detections require
    # co-visibility as well as independent reprojection in both directions.
    if family == "cover" and distance < 0.85 and 0 < len(same) == n:
        forward, reverse = _projected_pairs(x, y, poses, k), _projected_pairs(y, x, poses, k)
        if min(len(forward), len(reverse)) >= 3:
            return dict(
                evidence, reason="cover_reprojection", frames=same, projected=forward, reverse=reverse
            )
    projectable = (sign and (same_label or n == 0)) or (ground and distance < 1)
    if projectable and distance <= 2.2 and (n <= 3 or len(same) >= 2 or len(nested) >= 0.7 * n):
        projected = _projected_pairs(x, y, poses, k)
        if len(projected) >= max(2 if len(same) >= 2 else 3, 0.25 * n):
            return dict(evidence, reason="adjacent_reprojection", frames=same, projected=projected)
    # Oversized detector boxes often switch to a tight crop for a few frames.
    # Keep these as non-voting context only for an already confirmed group.
    if (ground or tree) and len(nested) >= max(5, 0.60 * n):
        if ground:
            context = (
                a if sum(_area(x[f]["box"]) > _area(y[f]["box"]) for f in nested) > len(nested) / 2 else b
            )
        else:
            context = (
                a if sum(_area(x[f]["box"]) < _area(y[f]["box"]) for f in nested) > len(nested) / 2 else b
            )
            if any(o["box"][3] - o["box"][1] > o["box"][2] - o["box"][0] for o in context["observations"]):
                return None
        return dict(evidence, reason="context", frames=nested, context_id=context["track_id"])
    return None


def _clusters(rows, relations, audit, signature):
    # An anchor must have direct support for every member. A second
    # unobserved neighbor cannot extend the cluster by transitivity.
    edges, veto, contexts = defaultdict(dict), defaultdict(set), []
    for item in relations:
        i, j = item["pair"]
        if item["reason"] == "separate":
            veto[i].add(j)
            veto[j].add(i)
            audit["conflicts"].append(item)
        elif item["reason"] == "context":
            contexts.append(item)
        else:
            edges[i][j] = edges[j][i] = item
    groups, owner = {}, {}
    for i in sorted(edges, key=lambda t: (-len(edges[t]), -rows[t]["num_obs"], t)):
        if i in owner:
            continue
        members = {i}
        support = []
        for j, item in sorted(edges[i].items(), key=lambda p: (-len(p[1]["frames"]), p[0])):
            if j in owner or veto[j].intersection(members):
                continue
            if any(_family(rows[j], rows[m]) != _family(rows[i], rows[j]) for m in members - {i}):
                continue
            if (
                any(math.dist(rows[j]["position_m"], rows[m]["position_m"]) > 2.5 for m in members)
                and rows[i]["class_name"] != "tree"
            ):
                continue
            siblings = members - {i}
            shared = any(m in edges[j] or set(rows[m]["frames"]) & set(rows[j]["frames"]) for m in siblings)
            # A disjoint visit must agree on the face of every sibling,
            # in addition to its own direct evidence to the anchor.
            if (
                siblings
                and not shared
                and not all(
                    "sign_panel_reprojection" in (item["reason"], edges[i][m]["reason"])
                    and _matching_panels(rows[j], rows[m], signature) is not None
                    for m in siblings
                )
            ):
                continue
            support.extend(edges[j][m] for m in sorted(members - {i}) if m in edges[j])
            members.add(j)
            support.append(item)
        if len(members) >= 2:
            groups[i] = (members, [], support)
            owner.update(dict.fromkeys(members, i))

    choices = defaultdict(dict)
    for item in contexts:
        i = item["context_id"]
        j = next(t for t in item["pair"] if t != i)
        if i in owner or len(item["frames"]) < 0.30 * rows[i]["num_obs"]:
            continue
        if j not in owner:
            if not _context(rows[i]):
                continue
            groups[j] = ({j}, [], [])
            owner[j] = j
        parent = owner[j]
        if veto[i].intersection(groups[parent][0]):
            continue
        previous = choices[i].get(parent)
        if not previous or len(previous["frames"]) < len(item["frames"]):
            choices[i][parent] = item
    for i, targets in choices.items():
        if len(targets) != 1:
            audit["conflicts"].append(
                {"track_id": i, "reason": "ambiguous_context", "targets": sorted(targets)}
            )
            continue
        parent, item = next(iter(targets.items()))
        groups[parent][1].append(i)
        groups[parent][2].append(item)
    return [group for group in groups.values() if len(group[0]) > 1 or group[1]]


def _joined_views(rows, members, ids, *, post):
    """Use two measured, untruncated boxes from the very same image.

    Bound the union in map space using both measured section centers and
    section sizes. A median across frames avoids publishing a single peak.
    """
    candidates = defaultdict(list)
    for i, j in combinations(ids, 2):
        left, right = members[i], members[j]
        for f in sorted(left.keys() & right.keys()):
            p, q = left[f], right[f]
            if any(o.get("review_action") in ("hold", "part") or o.get("truncated") for o in (p, q)):
                continue
            if not (_post(p, q) if post else _seam(p, q)):
                continue
            score = (p["conf"] + q["conf"]) / 2 + 0.075 * math.log(
                min(_area(p["box"]), _area(q["box"])) / 100
            )
            centers = np.array([p["position_m"], q["position_m"]])
            radii = 0.5 * np.array(
                [o.get("dimensions_m", rows[t]["dimensions_m"]) for t, o in ((i, p), (j, q))]
            )
            lo, hi = (centers - radii).min(axis=0), (centers + radii).max(axis=0)
            candidates[f].append(
                {
                    "frame_idx": f,
                    "box": _union(p, q),
                    "quality": round(score, 5),
                    "position_m": ((lo + hi) / 2).round(4).tolist(),
                    "dimensions_m": (hi - lo).round(4).tolist(),
                    "source": "sign_post" if post else "ground_seam",
                    "depth_m": round((p["depth_m"] + q["depth_m"]) / 2, 4),
                    "conf": min(p["conf"], q["conf"]),
                    "truncated": False,
                    "component_ids": [i, j],
                    "component_boxes": [p["box"], q["box"]],
                }
            )
    return [max(candidates[f], key=lambda v: v["quality"]) for f in sorted(candidates)]


def _panel_visits(row, poses, signature):
    """Balance independent passes of the same static face after identity is settled.

    Repeated frames on one approach share pose drift. Allow one estimate per
    pass, provided each has a moving camera and a consistent, uncut panel.
    Do not use a post, an unrelated face or one isolated return observation.
    """
    obs = row["observations"]
    if not poses or not any(b["frame_idx"] - a["frame_idx"] > 30 for a, b in zip(obs, obs[1:])):
        return None
    ref = next(o for o in obs if o["frame_idx"] == row["best_frame"])
    if ref.get("truncated") or ref["conf"] < 0.6:
        return None
    face = signature(ref["frame_idx"], tuple(ref["box"]))
    if face is None:
        return None
    hue = int(face[1].mean(axis=0).argmax())
    bands = face[1][:, hue]
    if bands.mean() < 0.30 or np.ptp(bands) < 0.35:
        return None
    passes = []
    last = None
    for o in obs:
        f = o["frame_idx"]
        if last is None or f - last > 30:
            passes.append([])
        last = f
        if f not in poses or o.get("truncated") or o["conf"] < 0.6 or o["class_name"] != "sign":
            continue
        if any(min(x, y) < 0.75 * max(x, y) for x, y in zip(_panel_size(ref), _panel_size(o))):
            continue
        sig = signature(f, tuple(o["box"]))
        if sig is not None and np.abs(sig[1][:, hue] - bands).mean() <= 0.20:
            passes[-1].append(o)
    estimates, directions = [], []
    for views in passes:
        if len(views) < 3:
            continue
        points = np.array([v["position_m"] for v in views])
        center = np.median(points, axis=0)
        if np.median(np.linalg.norm(points - center, axis=1)) > 0.45:
            continue
        frames = [v["frame_idx"] for v in views]
        cameras = np.array([poses[f][:3, 3] for f in frames])
        direction = np.median(cameras, axis=0) - center
        if np.linalg.norm(cameras[-1] - cameras[0]) < 0.3 or np.linalg.norm(direction) < 0.5:
            continue
        directions.append(direction / np.linalg.norm(direction))
        estimates.append({"frames": frames, "center_m": center.round(4).tolist()})
    if len(estimates) < 2:
        return None
    centers = np.array([e["center_m"] for e in estimates])
    if np.ptp(centers[:, 2]) > 0.4 or any(math.dist(x, y) > 2.5 for x, y in combinations(centers, 2)):
        return None
    if any(a @ b > math.cos(math.radians(30)) for a, b in combinations(directions, 2)):
        return None
    return {
        "visits": estimates,
        "all_frames_m": row["position_m"],
        "center_m": np.median(centers, axis=0).round(4).tolist(),
    }


def _combine(rows, evidence, ids, contexts, support):
    post = any(e["reason"] == "sign_post" for e in support)

    def priority(t):
        return (
            t["class_name"] in BIKES,
            t["class_name"] == "motorcycle",
            post and t["class_name"] == "sign",
            t["num_obs"],
            t["best_score"],
            -t["track_id"],
        )

    members = [rows[i] for i in sorted(ids)]
    primary = max(members, key=priority)
    alternate = [o for row in members for o in row.get("duplicate_observations", [])]
    bad = {tuple(pair) for edge in support for pair in edge["outliers"]}
    frames = defaultdict(list)
    for i in sorted(ids):
        for f, o in evidence[i].items():
            if (i, f) in bad:
                alternate.append(o)
            else:
                frames[f].append(o)
    selected = []
    for f in sorted(frames):
        options = sorted(frames[f], key=_quality, reverse=True)
        selected.append(options[0])
        alternate.extend(options[1:])
    out = _rebuild(primary, selected)
    original = sorted({j for row in members for j in row.get("merged_track_ids", [row["track_id"]])})
    parts = [part for row in members for part in row.get("parts", [])] + [rows[i] for i in contexts]
    out.update(
        duplicate_observations=alternate,
        merged_track_ids=original,
        fragment_track_ids=sorted(ids.union(contexts)),
        parts=parts,
        part_track_ids=sorted({j for row in members for j in row.get("part_track_ids", [])} | set(contexts)),
    )
    out.pop("association", None)
    out.pop("instance_views", None)
    if not out.get("appearance"):
        appearance = next((r["appearance"] for r in members if r.get("appearance")), None)
        if appearance:
            out["appearance"] = appearance
    kind = out["class_name"]
    best = None
    if post or (
        kind == "drain_grate"
        and not any((r.get("category_review") or {}).get("shape") == "cover" for r in members)
    ):
        views = _joined_views(rows, evidence, sorted(ids), post=post)
        if len(views) >= 3:
            out["instance_views"] = views
            for field in ("position_m", "dimensions_m"):
                out[field] = np.median([v[field] for v in views], axis=0).round(4).tolist()
            best = max(views, key=lambda o: o["quality"])
    if kind == "tree":
        trunks = [
            o
            for o in selected
            if o["box"][3] - o["box"][1] >= 2 * (o["box"][2] - o["box"][0])
            and o.get("review_action") not in ("hold", "part")
        ]
        if len(trunks) >= 3:
            best = max(trunks, key=_quality)
            out["position_m"] = np.median([o["position_m"] for o in trunks], axis=0).round(4).tolist()
    if best:
        out.update(
            best_frame=best["frame_idx"],
            best_box=best["box"],
            best_score=best["quality"],
            best_truncated=best.get("truncated", False),
        )
    return out


def fuse_fragments(tracks, *, poses=None, camera_k=None, dataset=None):
    """Return new track list and auditable, JSON-safe decisions before assignment."""
    if len({row["track_id"] for row in tracks}) != len(tracks):
        raise ValueError("Duplicate input track ID")
    rows = {row["track_id"]: row for row in tracks if _eligible(row)}
    evidence = {
        i: {o["frame_idx"]: dict(o, source_track_id=o.get("source_track_id", i)) for o in t["observations"]}
        for i, t in rows.items()
    }
    signature = _appearance_check(dataset)
    audit = {"merges": [], "conflicts": [], "held": []}
    relations = []
    for i, j, distance in _nearby(rows):
        edge = _relation(rows[i], rows[j], evidence[i], evidence[j], distance, poses, camera_k, signature)
        if edge:
            relations.append(edge)
    merged, consumed = [], set()
    for ids, contexts, support in _clusters(rows, relations, audit, signature):
        result = _combine(rows, evidence, ids, contexts, support)
        if result["class_name"] == "sign" and not result.get("instance_views"):
            location = _panel_visits(result, poses, signature)
            if location is not None:
                result["panel_location"] = location
                result["position_m"] = location["center_m"]
        consumed.update(ids, contexts)
        merged.append(result)
        audit["merges"].append(
            {
                "track_id": result["track_id"],
                "class_name": result["class_name"],
                "member_ids": sorted(ids),
                "context_ids": sorted(contexts),
                "evidence": support,
                "best_frame": result["best_frame"],
                "best_box": result["best_box"],
            }
        )
    output = merged
    for row in tracks:
        if row["track_id"] not in consumed:
            if _context(row):
                audit["held"].append(dict(row, hold_reason="unresolved_context"))
            else:
                output.append(row)
    # A measured enclosure may only become available after assembling the
    # larger panels. Keep the original pairwise conflicts in the audit.
    output, ground = fuse_ground_parts(output, dataset=dataset, poses=poses, camera_k=camera_k)
    audit["conflicts"].extend(ground["conflicts"])
    by_id = {t["track_id"]: t for t in output}
    records = {m["track_id"]: m for m in audit["merges"]}
    for link in ground["merges"]:
        i = link["track_id"]
        if i not in records:
            parent = by_id[i]
            records[i] = {
                "track_id": i,
                "class_name": parent["class_name"],
                "member_ids": [i],
                "context_ids": [],
                "evidence": [],
                "best_frame": parent["best_frame"],
                "best_box": parent["best_box"],
            }
            audit["merges"].append(records[i])
        records[i]["context_ids"].append(link["context_id"])
        records[i]["evidence"].append(link["evidence"])
    audit["summary"] = {
        "input_tracks": len(tracks),
        "instances": len(output),
        "merges": len(audit["merges"]),
        "held": len(audit["held"]),
        "ground_parts": len(ground["merges"]),
        "context_tracks": sum(len(m["context_ids"]) for m in audit["merges"]),
        "conflicts": len(audit["conflicts"]),
    }
    return sorted(output, key=lambda row: row["track_id"]), audit
