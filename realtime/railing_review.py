"""Separate measured fence panels from support posts, context and access gaps.

Use PnP poses to compare alternating detections. A pair of distinct sections
can share a facility only with repeated co-visibility and a narrow, occupied
gap (or a shared end). A section cannot connect two other facilities.
"""

from __future__ import annotations

import math
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from category_review import _views
from fragment_fusion import _projected_pairs
from instance_fusion import _area, _overlap, _quality, _rebuild
from PIL import Image
from structure_fusion import _best, _size

_PROMPTS = {
    "rail": "a metal fence with vertical bars, a safety railing",
    "fence": "a low metal pedestrian barrier fence at a parking lot",
    "bin": "a pair of metal outdoor trash cans",
    "waste": "a rectangular stainless steel street litter bin with a black bag",
    "sign": "a small rectangular sign hanging above a parking area",
    "light": "a rectangular floodlight fixture hanging from a roof",
    "ceiling": "a ceiling with beams inside a carport",
    "post": "a column supporting a carport roof",
    "door": "a glass entrance door of a building",
    "wall": "a patch of a building wall, a door frame or a window frame",
    "construction": "temporary orange construction barriers",
    "car": "a car",
    "wheel": "a parked scooter motorcycle",
    "bicycle": "a parked bicycle",
    "potted": "trees and bushes",
    "pole": "a light pole by the road",
    "tree": "a tall tree trunk",
}


def _classify(rows, dataset, device):
    from memory_visual import Clip

    samples = [(i, o) for i, t in rows.items() for o in _views(t)]
    views = defaultdict(list)
    if not samples:
        return views
    model = Clip(device)
    with model.torch.inference_mode():
        tokens = model.tokenize(["a photograph of " + p for p in _PROMPTS.values()])
        vectors = model.model.encode_text(tokens.to(device))
        text = model.torch.nn.functional.normalize(vectors.float(), dim=-1).cpu().numpy()

    def crops(pair):
        _, o = pair
        x, y, r, b = o["box"]
        dx, dy = max(20, (r - x) // 2), max(20, (b - y) // 2)
        with Image.open(Path(dataset) / "rgb" / f"{o['frame_idx']:06d}.png") as image:
            context = (max(0, x - dx), max(0, y - dy), min(image.width, r + dx), min(image.height, b + dy))
            return [model.transform(image.crop(box)) for box in ((x, y, r, b), context)]

    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(samples), 24):
            batch = samples[start : start + 24]
            pairs = pool.map(crops, batch)
            scores = model.encode(images=[image for pair in pairs for image in pair]) @ text.T
            for (i, o), pair in zip(batch, scores.reshape(len(batch), 2, -1)):
                v = {"frame_idx": o["frame_idx"], "box": o["box"]}
                for name, score in zip(("crop", "context"), pair):
                    v[name] = {key: round(float(x), 5) for key, x in zip(_PROMPTS, score)}
                views[i].append(v)
    return views


def _shape(o, k, category):
    w, h = _size(o, k)
    if h <= 0 or o.get("review_action") in {"hold", "part"}:
        return False
    if category == "pillar":
        return 0.08 <= w / h <= 0.4 and 2.2 <= h <= 5.5
    if o.get("truncated"):
        return False
    if category == "trash_can":
        return 0.63 <= w / h <= 1.85 and 0.35 <= h <= 1.6 and w <= 1.55
    return w / h >= 1.2 and w >= 0.6 and 0.3 <= h <= 1.65


def _beam_support(o, dataset):
    """Require both a long shaft edge and a beam crossing its upper end."""
    x, y, r, b = o["box"]
    w, h = r - x, b - y
    top, left = max(0, y - h // 2), max(0, x - w)
    image = cv2.imread(str(Path(dataset) / "rgb" / f"{o['frame_idx']:06d}.png"))
    if image is None:
        return False
    gray = cv2.cvtColor(image[top:b, left : r + w], cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 25, 75)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, int(0.28 * h), minLineLength=0.4 * h, maxLineGap=0.06 * h)
    if lines is None:
        return False
    shaft = beam = False
    for x1, y1, x2, y2 in lines[:, 0]:
        if (
            abs(y2 - y1) > 0.6 * h
            and abs(x2 - x1) < 0.15 * h
            and x - 0.1 * w <= left + (x1 + x2) / 2 <= r + 0.1 * w
        ):
            shaft = True
        if abs(x2 - x1) > 1.4 * w and abs(y2 - y1) < 0.18 * h and abs(top + (y1 + y2) / 2 - y) < 0.2 * h:
            beam = True
    return shaft and beam


def _votes(views, keys, threshold, *, side=None):
    """Count distinct views. A contextual positive never counts twice."""
    return sum(
        any(
            max(c[key] for key in keys) >= max(threshold, max(c.values()) - 0.008)
            for c in ([v[side]] if side else [v["crop"], v["context"]])
        )
        for v in views
    )


def _pickets(o, dataset):
    """Periodicity across the central band of a low-resolution picket fence."""
    x, y, r, b = o["box"]
    if r - x < 16 or b - y < 10:
        return False
    image = cv2.imread(str(Path(dataset) / "rgb" / f"{o['frame_idx']:06d}.png"), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return False
    profile = image[y + int(0.15 * (b - y)) : y + int(0.85 * (b - y)), x:r].mean(axis=0)
    baseline = np.convolve(np.pad(profile, (2, 2), mode="edge"), np.ones(5) / 5, mode="valid")
    signal = profile - baseline
    power = np.abs(np.fft.rfft(signal)) ** 2
    peak = int(np.argmax(power))
    return 4 <= peak <= len(profile) / 3 and np.std(signal) > 4 and power[peak] >= 0.30 * sum(power)


def _decide(t, views, panels, dataset, k):
    if len(views) < 2:
        return "keep", "insufficient_views", []
    if _votes(views, ["construction"], 0.32) >= 2:
        return "keep", "construction_barrier", []
    panel_views = [v for v in views if v["frame_idx"] in panels]
    rail = _votes(panel_views, ["rail", "fence"], 0.25)
    obs = t["observations"]
    # Never transfer a roof- or vehicle-sized crop's classification to an
    # unrelated, smaller detection that happened to inherit the same ID.
    bins = {o["frame_idx"]: o for o in obs if _shape(o, k, "trash_can")}
    bin_views = [v for v in views if v["frame_idx"] in bins]
    if len(bins) >= max(3, 0.4 * len(obs)) and rail <= 1:
        repeated = _votes(bin_views, ["bin", "waste"], 0.275, side="context") >= 2
        # When a bin is directly in front of a railing the latter can
        # dominate the context. Require three independently visible bins.
        repeated |= (
            sum(
                max(v["context"]["bin"], v["context"]["waste"])
                >= max(0.28, max(v["context"].values()) - 0.02)
                for v in bin_views
            )
            >= 3
        )
        if repeated and not _votes(bin_views, ["wheel", "bicycle", "car"], 0.27):
            return "trash_can", "repeated_bin_context", list(bins.values())
    if rail >= 2 and len(panels) >= 3:
        return "panel", "repeated_panel", []
    if rail:
        return "fragment", "partial_panel", []
    if (
        _votes(views, ["rail", "fence"], 0.25) >= 2
        and sum(o.get("truncated", False) for o in obs) >= 2
        and not panels
    ):
        return "keep", "clipped_panel", []
    if len(panels) >= max(6, 0.5 * len(obs)) and len(panel_views) >= 2:
        best = sorted(panels.values(), key=_quality, reverse=True)[:6]
        picks = [o for o in best if _pickets(o, dataset)]
        if len(picks) >= 4:
            return "panel", "periodic_pickets", picks
    if _votes(views, ["light"], 0.26, side="context") >= 2:
        return "hold", "overhead_light_or_sign", []
    if _votes(views, ["wheel", "bicycle", "car"], 0.26, side="crop"):
        return "hold", "vehicle_or_mixed_track", []
    if _votes(views, ["door", "wall"], 0.25) >= 2:
        return "hold", "facade_or_door", []
    if not panels:
        tall = sorted((o for o in obs if _shape(o, k, "pillar")), key=_quality, reverse=True)
        supports = [o for o in tall[:6] if _beam_support(o, dataset)]
        if (
            len(supports) >= 2
            and any(not o.get("truncated") for o in supports)
            and math.dist(supports[0]["position_m"], supports[1]["position_m"]) < 0.65
        ):
            return "pillar", "beam_and_shaft", supports
    return "hold", "insufficient_panel_geometry", []


def _relations(a, b, poses, k):
    shared, conflict = [], []
    for f in sorted(a.keys() & b.keys()):
        p, q = a[f], b[f]
        r, s = p["box"], q["box"]
        ratio = _overlap(r, s) / min(_area(r), _area(s))
        delta = abs(p["depth_m"] - q["depth_m"])
        if ratio >= 0.75 and delta <= 0.9:
            shared.append(f)
        elif ratio < 0.12 or delta > 1.8:
            conflict.append(f)
    return {"shared": shared, "conflict": conflict, "projected": _projected_pairs(a, b, poses, k)}


def _section_groups(panels, fragments, poses, k, audit):
    """Strong duplicates need a common anchor. Weak parts do not vote."""
    links, veto = {}, set()
    for i, j in combinations(sorted(panels), 2):
        rec = _relations(panels[i], panels[j], poses, k)
        if rec["conflict"]:
            veto.add((i, j))
        elif len(rec["shared"]) >= 2 or len(rec["projected"]) >= 3:
            links[i, j] = rec
    pending = set(panels)
    groups = []
    while pending:

        def strength(i):
            adjacent = [pair for pair in links if i in pair and pending.issuperset(pair)]
            return len(adjacent), len(panels[i]), -i

        anchor = max(pending, key=strength)
        group = [anchor]
        pending.remove(anchor)
        for j in sorted(pending, key=strength, reverse=True):
            pair = tuple(sorted((anchor, j)))
            if pair not in links or any(tuple(sorted((m, j))) in veto for m in group):
                continue
            audit["links"].append(dict(pair=list(pair), **links[pair]))
            group.append(j)
            pending.remove(j)
        combined = {}
        for i in group:
            for f, o in panels[i].items():
                if f not in combined or _area(o["box"]) > _area(combined[f]["box"]):
                    combined[f] = o
        groups.append({"members": group, "parts": [], "views": combined})
    for i, views in fragments.items():
        candidates = []
        for g in groups:
            rel = _relations(views, g["views"], poses, k)
            if rel["shared"] and not rel["conflict"] and (len(rel["shared"]) >= 2 or rel["projected"]):
                candidates.append((g, rel))
        if len(candidates) == 1:
            group, rel = candidates[0]
            group["parts"].append(i)
            audit["links"].append(dict(pair=[group["members"][0], i], role="part", **rel))
    return groups


def _blocks_gap(p, q, box):
    x, y, r, b = box["box"]
    left, right = p["box"][2], q["box"][0]
    if right <= left:
        return False
    return (
        min(right, r) - max(left, x) >= 0.6 * (right - left)
        and min(b, p["box"][3], q["box"][3]) - max(y, p["box"][1], q["box"][1]) >= 0.25 * (b - y)
        and abs(box["depth_m"] - min(p["depth_m"], q["depth_m"])) < 1.8
    )


def _joint(a, b, blockers, poses, k):
    """Estimate both ground-contact segments in a common frame.

    A pixel inside a picket often returns a vehicle *behind* the fence. Use
    depth to estimate the common foot elevation across views, then intersect
    each bottom corner ray with this elevation. Require agreement with
    screen-space gaps and repeated physical occupancy for separate ends.
    """
    inv = np.linalg.inv(k)
    samples, feet, gaps, occupied = {}, [], [], defaultdict(list)
    common = sorted(a.keys() & b.keys())
    for f in common:
        if f not in poses:
            continue
        p, q = sorted((a[f], b[f]), key=lambda o: o["box"][0])
        x, y, r, d = p["box"]
        u, v, s, h = q["box"]
        if u < r - 0.15 * min(r - x, s - u) or min(d, h) - max(y, v) < 0.45 * max(d - y, h - v):
            continue
        if abs(p["position_m"][2] - q["position_m"][2]) > 0.38:
            continue
        if abs(p["depth_m"] - q["depth_m"]) > 3:
            continue
        pos = poses[f]
        rays = np.array([[x, d, 1], [r, d, 1], [u, h, 1], [s, h, 1]]) @ inv.T @ pos[:3, :3].T
        if np.max(rays[:, 2]) >= -0.02:
            continue
        feet.extend(pos[2, 3] + rays[:, 2] * np.repeat([p["depth_m"], q["depth_m"]], 2))
        gaps.append((u - r) * (p["depth_m"] + q["depth_m"]) / (2 * k[0, 0]))
        samples[f] = (p, q, rays)
        for i, views in blockers.items():
            if f in views and _blocks_gap(p, q, views[f]):
                occupied[i].append(f)
    if len(samples) < max(5, 0.55 * len(common)) or np.percentile(gaps, 75) > 0.85:
        return None
    blocker = max(occupied, key=lambda i: len(occupied[i]), default=None)
    level = np.median(feet)
    points = []
    for f, (_, _, rays) in samples.items():
        c = poses[f][:3, 3]
        points.append(c + rays * ((level - c[2]) / rays[:, 2:]))
    ends = np.median(points, axis=0)
    v, gap, w = np.diff(ends, axis=0)
    length = np.linalg.norm(ends[-1] - ends[0])
    if min(np.linalg.norm(v), np.linalg.norm(w)) < 0.55 or length > 8 or np.linalg.norm(gap) > 0.85:
        return None
    occupied_count = len(occupied.get(blocker, []))
    if max(np.median(gaps), np.linalg.norm(gap)) > 0.15 and occupied_count < max(3, 0.25 * len(samples)):
        return None
    # Two heavily occluded inner ends can have biased bottom corners. Only
    # relax the transverse tolerance if a single physical obstruction
    # occupies the interval in most co-visible views. Keep the same gap cap.
    lateral_limit = 0.50 if occupied_count >= max(8, 0.75 * len(samples)) else 0.38
    axis = v / np.linalg.norm(v)
    if axis @ w < 0.9 * np.linalg.norm(w) or np.linalg.norm(gap - axis * (axis @ gap)) > lateral_limit:
        return None
    return {
        "frames": list(samples),
        "endpoints_m": ends.round(4).tolist(),
        "foot_z_m": round(float(level), 4),
        "length_m": round(float(length), 4),
        "gap_m": round(float(np.linalg.norm(gap)), 4),
        "screen_gap_m": round(float(np.median(gaps)), 4),
        "blocker_id": blocker,
        "blocked_frames": occupied.get(blocker, []),
    }


def _join_views(groups, proof, k):
    corners = np.array(proof["endpoints_m"])
    views = []
    for f in proof["frames"]:
        p, q = (g["views"][f] for g in groups)
        boxes = [p["box"], q["box"]]
        x, y = np.min(boxes, axis=0)[:2]
        r, b = np.max(boxes, axis=0)[2:]
        height = np.mean([_size(o, k)[1] for o in (p, q)])
        center = (corners[0] + corners[-1]) / 2
        center[2] += height / 2
        extent = np.ptp(corners, axis=0)
        extent[2] = height
        views.append(
            {
                "frame_idx": f,
                "box": [int(x), int(y), int(r), int(b)],
                "position_m": center.round(4).tolist(),
                "dimensions_m": extent.round(4).tolist(),
                "component_boxes": boxes,
                "component_ids": [o["source_track_id"] for o in (p, q)],
                "source": "railing_sections",
                "quality": round((p["quality"] + q["quality"]) / 2, 5),
                "conf": min(p["conf"], q["conf"]),
                "truncated": False,
                "depth_m": round((p["depth_m"] + q["depth_m"]) / 2, 4),
            }
        )
    return views


def _assemble(rows, sections, proof, audit, k):
    ids = [i for section in sections for i in section["members"]]
    parts = [i for section in sections for i in section["parts"]]
    primary = max(sections, key=lambda g: len(g["views"]))["members"][0]
    by_frame = defaultdict(list)
    for section in sections:
        for f, o in section["views"].items():
            by_frame[f].append(o)
    selected = [max(obs, key=_quality) for obs in by_frame.values()]
    out = _rebuild(rows[primary], selected)
    chosen = {id(o) for o in selected}
    alternate = [o for i in ids for o in rows[i]["observations"] if id(o) not in chosen]
    alternate.extend(o for i in ids for o in rows[i].get("duplicate_observations", []))
    out.update(
        duplicate_observations=alternate,
        structure_family="railing",
        merged_track_ids=sorted({n for i in ids for n in rows[i].get("merged_track_ids", [i])}),
        parts=[p for i in ids for p in rows[i].get("parts", [])] + [rows[i] for i in parts],
        part_track_ids=sorted(set(parts) | {p for i in ids for p in rows[i].get("part_track_ids", [])}),
        railing_track_ids=sorted(ids + parts),
        railing_sections=[
            {"member_ids": sorted(g["members"]), "part_ids": g["parts"], "frames": sorted(g["views"])}
            for g in sections
        ],
    )
    out.pop("association", None)
    if proof:
        views = _join_views(sections, proof, k)
        out.update(instance_views=views, railing_geometry=proof)
        for field in ("position_m", "dimensions_m"):
            out[field] = np.median([v[field] for v in views], axis=0).round(4).tolist()
        _best(out, max(views, key=lambda v: v["quality"]))
    if len(ids + parts) > 1:
        audit["merges"].append(
            {
                "track_id": primary,
                "member_ids": sorted(ids + parts),
                "evidence": proof,
                "sections": out["railing_sections"],
            }
        )
    return out


def review_railings(tracks, *, dataset, poses, camera_k, device="cpu"):
    """Review before category fusion. Every held track retains its source boxes."""
    rows = {
        t["track_id"]: t
        for t in tracks
        if t["class_name"] == "railing"
        and t.get("observations")
        and not (t.get("facade_geometry") or t.get("railing_sections") or t.get("row_instance"))
    }
    result = [t for t in tracks if t["track_id"] not in rows]
    audit = {"rows": [], "held": [], "links": [], "merges": []}
    evidence = _classify(rows, dataset, device) if rows else {}
    panels, fragments = {}, {}
    for i, t in sorted(rows.items()):
        views = {o["frame_idx"]: o for o in t["observations"] if _shape(o, camera_k, "panel")}
        action, reason, measured = _decide(t, evidence[i], views, dataset, camera_k)
        rec = {
            "track_id": i,
            "action": action,
            "reason": reason,
            "views": evidence[i],
            "frames": [o["frame_idx"] for o in measured],
        }
        audit["rows"].append(rec)
        if action == "panel":
            panels[i] = views
        elif action == "fragment":
            fragments[i] = views
        elif action == "hold":
            audit["held"].append(t)
        elif action == "keep":
            result.append(t)
        else:
            out = _rebuild(t, measured)
            selected = {id(o) for o in measured}
            extra = [o for o in t["observations"] if id(o) not in selected]
            out.update(
                original_class_name=t["class_name"],
                class_name=action,
                class_correction="railing_review",
                structure_family="cabinet" if action == "trash_can" else "pillar",
                mobility="movable" if action == "trash_can" else "immovable",
                duplicate_observations=extra + t.get("duplicate_observations", []),
            )
            out.pop("association", None)
            result.append(out)
    groups = _section_groups(panels, fragments, poses, camera_k, audit)
    used = {i for g in groups for i in g["parts"]}
    for rec in audit["rows"]:
        if rec["action"] == "fragment" and rec["track_id"] not in used:
            audit["held"].append(rows[rec["track_id"]])
            rec.update(action="hold", reason="unresolved_partial_panel")
    blockers = {
        t["track_id"]: {o["frame_idx"]: o for o in t["observations"]}
        for t in result
        if t["class_name"] == "trash_can"
    }
    pairs = []
    for i, j in combinations(range(len(groups)), 2):
        proof = _joint(groups[i]["views"], groups[j]["views"], blockers, poses, camera_k)
        if proof:
            pairs.append((i, j, proof))
    pending = set(range(len(groups)))
    for i, j, proof in sorted(pairs, key=lambda p: -len(p[2]["frames"])):
        if i in pending and j in pending:
            result.append(_assemble(rows, [groups[i], groups[j]], proof, audit, camera_k))
            pending.difference_update([i, j])
    for i in sorted(pending):
        result.append(_assemble(rows, [groups[i]], None, audit, camera_k))
    audit["summary"] = {
        "input_tracks": len(rows),
        "held_tracks": len(audit["held"]),
        "corrected_tracks": sum(r["action"] in {"trash_can", "pillar"} for r in audit["rows"]),
        "merged_groups": len(audit["merges"]),
        "railings": sum(t["class_name"] == "railing" for t in result),
    }
    return sorted(result, key=lambda t: t["track_id"]), audit
