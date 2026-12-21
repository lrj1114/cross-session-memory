"""Resolve competing local tracks before committing identities or arrays.

Positions propose a pair. Test it against the actual boxes in common frames
and the centres projected into the other views. A row or a shared historical
identity is never by itself a reason to fuse objects.
"""

from __future__ import annotations

from collections import Counter
from itertools import combinations
from math import dist

import numpy as np

from instance_fusion import _area, _evidence, _overlap, _quality, _rebuild


def family(cls):
    if cls in {"sign", "temporary_sign"}:
        return "sign"
    if cls in {"fire_cabinet", "electrical_box", "trash_can"}:
        return "cabinet"
    return cls


# Upper bound on the difference in the centres of two partial views.
_LIMIT = dict(
    bench=1.85,
    sign=2.25,
    cabinet=1.55,
    drain_grate=2.5,
    furniture=1.2,
    car=3.8,
    bus=5.5,
    shelf=1.6,
    lamp_post=1.15,
    barrier=2.0,
    tree=1.1,
    railing=1.4,
    pillar=0.9,
    cart=0.85,
    motorcycle=1.5,
)


def _project_error(point, views, poses, k):
    """Offset from box centre in units of width/height. Edge is 0.5."""
    coords = []
    for f, obs in views.items():
        pose = poses.get(f)
        if pose is None or obs.get("truncated"):
            continue
        q = (point - pose[:3, 3]) @ pose[:3, :3]
        if q[2] < 0.25:
            continue
        u, v = (k @ q)[:2] / q[2]
        x, y, r, b = obs["box"]
        coords.append(
            max(abs((u - x) / max(1, r - x) - 0.5), abs((v - y) / max(1, b - y) - 0.5))
        )
    return float(np.percentile(coords, 35)) if len(coords) >= 3 else float("inf")


def match_views(a, b, poses, camera_k):
    cls = family(a["class_name"])
    if (
        cls != family(b["class_name"])
        or cls not in _LIMIT
        or a.get("anchor_entity_id")
        or b.get("anchor_entity_id")
        or a.get("row_instance")
        or b.get("row_instance")
    ):
        return None
    p, q = map(np.asarray, (a["position_m"], b["position_m"]))
    if dist(p, q) > _LIMIT[cls] or abs(p[2] - q[2]) > (
        0.8 if cls in {"sign", "cabinet"} else 1.1
    ):
        return None
    x, y = _evidence(a), _evidence(b)
    common = x.keys() & y.keys()
    hits = apart = contained = 0
    for f in common:
        first, second = x[f]["box"], y[f]["box"]
        overlap = _overlap(first, second) / max(1, min(_area(first), _area(second)))
        hits += overlap >= 0.10
        contained += overlap >= 0.45
        if not overlap and not x[f].get("truncated") and not y[f].get("truncated"):
            apart += 1
    n = len(common)
    # Repeated disjoint observations are an explicit cannot-link. Do not
    # let one wide crop collapse two neighbours, even transitively.
    if apart >= 2 and apart >= 0.13 * n:
        return None
    if n >= 3 and contained >= 0.8 * n and hits >= 0.9 * n:
        return "contained" if cls == "drain_grate" else "coincident"
    if (
        not poses
        or camera_k is None
        or cls in {"drain_grate", "tree", "railing", "barrier"}
    ):
        return None
    if n and (hits == 0 or hits < 0.60 * n):
        return None
    reciprocal = max(
        _project_error(p, y, poses, camera_k), _project_error(q, x, poses, camera_k)
    )
    if reciprocal > 0.35:
        return None
    if n and (contained or (n >= 3 and hits == n and reciprocal < 0.30)):
        return "reciprocal_overlap"
    if not n and reciprocal < 0.27 and dist(p, q) < min(_LIMIT[cls], 1.2):
        if cls in {"bench", "cabinet", "sign", "furniture"}:
            return "reciprocal_centres"
    return None


def _combine_views(members):
    # Long grates can yield a whole and a small part on the same frame.
    # Preserve the measured whole. Never average its centre with the part.
    grate = members[0]["class_name"] == "drain_grate"

    def rank(t):
        return (_area(t["best_box"]) if grate else t["num_obs"], -t["track_id"])

    primary = max(members, key=rank)

    def ids(t):
        return t.get("merged_track_ids", [t["track_id"]])

    if grate:
        parts = [t for t in members if t is not primary]
        return dict(
            primary,
            part_track_ids=sorted(
                set(primary.get("part_track_ids", []))
                | {i for t in parts for i in ids(t)}
            ),
            parts=primary.get("parts", []) + parts,
        )
    by_frame = {}
    for t in members:
        for o in t["observations"]:
            f = o["frame_idx"]
            o = dict(o, source_track_id=o.get("source_track_id", t["track_id"]))
            if f not in by_frame or _quality(o) > _quality(by_frame[f]):
                by_frame[f] = o
    result = _rebuild(primary, list(by_frame.values()))
    result["merged_track_ids"] = sorted({i for t in members for i in ids(t)})
    result["part_track_ids"] = sorted(
        {i for t in members for i in t.get("part_track_ids", [])}
    )
    result["parts"] = [p for t in members for p in t.get("parts", [])]
    return result


def reconcile_fragments(rows, poses, camera_k):
    """Complete-link clustering. Every pair in a merge must agree."""
    groups = []
    audit = []
    for t in sorted(rows, key=lambda r: (-r["num_obs"], r["track_id"])):
        choices = []
        for i, group in enumerate(groups):
            proof = [match_views(t, other, poses, camera_k) for other in group]
            if all(proof):
                choices.append(
                    (dist(t["position_m"], group[0]["position_m"]), i, proof)
                )
        if not choices:
            groups.append([t])
            continue
        _, i, proof = min(choices)
        audit.append(
            dict(
                track=t["track_id"],
                with_tracks=[r["track_id"] for r in groups[i]],
                reasons=proof,
            )
        )
        groups[i].append(t)
    return [g[0] if len(g) == 1 else _combine_views(g) for g in groups], audit


def ready_members(pending, current, cam_xy, quiet, radius):
    """Do not seal one member while a competing neighbour is still in view."""
    centers = {t.track_id: t.center[:2] for t in pending}
    ids = {t.track_id: t for t in pending}
    ready = set()
    for tid, t in ids.items():
        age = current - t.last_frame
        if age >= quiet * 2 or (
            age >= quiet and (cam_xy is None or dist(centers[tid], cam_xy) >= radius)
        ):
            ready.add(tid)
    # Propagate the wait along a row. Cap it in a sustained stream of
    # adjacent arrivals; a later revisit is checked against settled rows.
    edges = []
    for a, b in combinations(pending, 2):
        cls = family(a.cls)
        if cls != family(b.cls):
            continue
        gate = {"sign": 4.5, "traffic_cone": 5.8}.get(cls, _LIMIT.get(cls, 1.5))
        if dist(centers[a.track_id], centers[b.track_id]) <= gate:
            edges.append((a.track_id, b.track_id))
    while True:
        hold = {
            x if x in ready else y for x, y in edges if (x in ready) != (y in ready)
        }
        hold = {i for i in hold if current - ids[i].last_frame < 16 * quiet}
        if not hold:
            break
        ready -= hold
    return ready


def _appearance_reason(t, scores, patch):
    """A detector label must withstand a competing explanation of the final crop."""
    import cv2

    cls = t["class_name"]
    top = max(scores, key=scores.get)
    gap = scores[top] - scores.get(cls, scores[top])
    h, w = patch.shape[:2]
    chosen = next(
        (o for o in t["observations"] if o["frame_idx"] == t["best_frame"]), {}
    )
    confidence = chosen.get("conf", 0)
    point = chosen.get("position_m")
    offset = dist(point, t["position_m"]) if point is not None else 0.0
    if family(cls) in {"sign", "cabinet"} and confidence < 0.60:
        if offset > 0.65 or (
            top not in {cls, "temporary_sign", "sign"} and t.get("mean_conf", 0.0) < 0.4
        ):
            return "weak_or_displaced_view"
    if cls == "barrier" and (
        confidence < 0.4 or (offset > 0.75 and t.get("mean_conf", 0.0) < 0.55)
    ):
        return "uncertain_barrier"

    if t["best_truncated"] and cls not in {"building", "railing", "tree", "lamp_post"}:
        return "no_complete_outline"
    if cls in {"sign", "temporary_sign"}:
        margin = scores[top] - max(scores["sign"], scores["temporary_sign"])
        if (
            top not in {"sign", "temporary_sign", "letter", "display"}
            and margin > 0.009
            or (top in {"strip", "glass", "wall", "tree", "ground"} and margin > 0.003)
        ):
            return "not_a_sign"
        if scores["strip"] > max(scores["sign"], scores["temporary_sign"]) + 0.002 or (
            h > 1.9 * w and scores["glass"] > scores["sign"]
        ):
            return "glass_or_decal"
        if offset > 0.90 and confidence < 0.66:
            return "representative_position_conflict"
        if max(w, h) > 9 * min(w, h):
            return "thin_fragment"
        if t["num_obs"] < 5 or (min(w, h) < 42 and max(w, h) < 85):
            return "unreadable_sign"
    elif cls == "drain_grate" and (gap > 0.014 or min(w, h) < 25 or confidence < 0.50):
        return "uncertain_ground_feature"
    elif cls == "bench" and (gap > 0.018 or w < h or t["num_obs"] < 5):
        return "bench_fragment"
    elif cls == "tree":
        if top != "tree" or w > h or t["best_truncated"]:
            return "unverified_trunk"
    elif cls == "potted_plant":
        if top != "plant" or min(w, h) < 35:
            return "unverified_planter"
    elif cls in {"pillar", "electrical_box", "trash_can", "lamp_post", "cart"}:
        if (
            (cls == "electrical_box" and min(w, h) < 65 and confidence < 0.65)
            or gap > 0.014
            or (cls == "pillar" and h < 2 * w)
        ):
            return "background_or_fragment"
    elif cls == "fire_cabinet":
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        red = (
            ((hsv[:, :, 0] < 12) | (hsv[:, :, 0] > 166))
            & (hsv[:, :, 1] > 70)
            & (hsv[:, :, 2] > 65)
        )
        if top == "trash_can" and w >= 1.1 * h and np.mean(red) < 0.05:
            t.update(class_name="trash_can", instance_type=None, mobility="movable")
        elif gap > 0.042 or np.mean(red) < 0.017 or min(w, h) < 30:
            return "unconfirmed_fire_cabinet"
    elif cls in {"car", "bus"}:
        if top in {"motorcycle", "bicycle", "tree", "body", "wall"} and gap > 0.015:
            return "vehicle_fragment"
        if (
            w < h * 0.8
            or min(w, h) < 55
            or (top != cls and confidence < 0.66)
            or (cls == "car" and w > h * 3.5)
        ):
            return "vehicle_fragment"
    elif cls in {"shelf", "railing", "furniture", "barrier"}:
        if cls == "railing" and (min(w, h) < 50 or top == "trash_can"):
            return "structural_detail"
        if cls in {"shelf", "railing"} and (
            top in {"letter", "plant", "body", "bench"} or t["best_truncated"]
        ):
            return "unconfirmed_structure"
        if top in {
            "glass",
            "strip",
            "wall",
            "ground",
            "car",
            "plate",
            "fire_cabinet",
            "display",
        }:
            return "structural_detail"
    return None


def _panel_conflict(a, b, p, q, similar_aspect):
    """Two tracks compete for one measured face. Never merge by proximity alone."""
    if abs(a["best_frame"] - b["best_frame"]) > 150 or dist(p, q) > 0.80:
        return False
    x, y = _evidence(a), _evidence(b)
    overlap = separate = 0
    for f in x.keys() & y.keys():
        first, second = x[f], y[f]
        if first.get("truncated") or second.get("truncated"):
            continue
        c, d = first["box"], second["box"]
        area = _overlap(c, d)
        if not area and min(first["conf"], second["conf"]) > 0.62:
            separate += 1
        if area > 0.35 * min(_area(c), _area(d)):
            overlap += 1
    if separate >= 2:
        return False
    # A frontal and a side view may have opposite aspect ratios.
    if (
        overlap >= 3
        and dist(p, q) < 0.55
        and dist(a["position_m"], b["position_m"]) < 1.3
    ):
        return True
    return similar_aspect and (
        dist(p, q) < 0.32
        or (
            b["num_obs"] * 2 < a["num_obs"]
            and dist(b["position_m"], a["position_m"]) < 0.85
        )
    )


def confirm_views(rows, dataset, gate):
    """Recheck chosen crops with the existing CLIP encoder, on the fusion worker."""
    from evidence_quality import read_image

    if gate is None:
        return rows, []
    held, kept = [], []
    for i in range(0, len(rows), 8):
        batch, items = [], []
        for row in rows[i : i + 8]:
            if row.get("cone_instance") or row.get("subtype") == "parking_a_frame":
                kept.append(row)
                continue
            path = dataset / "rgb" / f"{row['best_frame']:06d}.png"
            image = read_image(path)
            if image is None:
                held.append({"track_id": row["track_id"], "reason": "missing_rgb"})
                continue
            batch.append((image, row["best_box"]))
            items.append(row)
        if not items:
            continue
        for t, scores, (image, box) in zip(
            items, gate.classify(batch), batch, strict=True
        ):
            x, y, r, b = (max(0, round(v)) for v in box)
            patch = image[y:b, x:r]
            top = max(scores, key=scores.get)
            reason = (
                _appearance_reason(t, scores, patch) if patch.size else "empty_crop"
            )
            t["evidence_quality"]["visual_top"] = top
            if reason:
                held.append(
                    {"track_id": t["track_id"], "reason": reason, "visual_top": top}
                )
            else:
                kept.append(t)
    # Tracks switching from a post to a panel can have disjoint boxes in
    # earlier views yet choose the very same panel in the end. Only publish
    # the stronger view, leaving the mixed track unresolved for later review.
    sign_views, verified = [], []
    for t in sorted(kept, key=lambda r: -r["num_obs"]):
        # A large view can bridge two conflicting component tracks. Do
        # not absorb the conflict transitively. If the selected, rebuilt
        # tracks still present the same box, withhold the weaker one.
        if not t.get("row_instance"):
            rival = next((r for r in verified if match_views(t, r, {}, None)), None)
            if rival:
                held.append(
                    dict(
                        track_id=t["track_id"],
                        reason="ambiguous_shared_views",
                        competing_id=rival["track_id"],
                    )
                )
                continue
        if family(t["class_name"]) == "sign" and not t.get("row_instance"):
            view = next(
                o for o in t["observations"] if o["frame_idx"] == t["best_frame"]
            )
            point = view.get("position_m")
            if point is not None:
                a = t["best_box"]
                tall = a[3] - a[1] > 1.8 * (a[2] - a[0])
                conflicts = [
                    r
                    for r, q, vertical in sign_views
                    if _panel_conflict(r, t, q, point, tall == vertical)
                ]
                if conflicts:
                    held.append(
                        dict(
                            track_id=t["track_id"],
                            reason="ambiguous_panel",
                            competing_id=conflicts[0]["track_id"],
                        )
                    )
                    continue
                sign_views.append((t, point, tall))
        verified.append(t)
    return verified, held


def confirm_layouts(rows, proposals):
    """Membership belongs to the current observations, never the prior footprint alone."""
    by_id = {r["track_id"]: r for r in rows}
    taken, layouts = set(), []
    for prop in proposals:
        keys = prop["track_ids"]
        if (
            len(set(keys)) != len(keys)
            or taken.intersection(keys)
            or not set(keys) <= by_id.keys()
        ):
            continue
        members = [by_id[i] for i in keys]
        cls = members[0]["class_name"]
        if not all(t["class_name"] == cls for t in members) or len(keys) < 3:
            continue
        points = np.array([t["position_m"][:2] for t in members])
        if prop["layout"] == "line":
            centered = points - points.mean(axis=0)
            _, s, vt = np.linalg.svd(centered, full_matrices=False)
            if s[-1] / len(keys) ** 0.5 > 0.30:
                continue
            along = centered @ vt[0]
            if np.diff(np.sort(along)).min() < 0.36:
                continue
            keys = [keys[i] for i in np.argsort(along)]
        counts = Counter(f for r in members for f in r["frames"])
        references = [f for f, n in counts.most_common(5) if n >= 2]
        if not references:
            continue
        taken.update(keys)
        subtype = members[0].get("subtype") or (
            "striped_cone" if cls == "traffic_cone" else "parking_a_frame"
        )
        layouts.append(
            dict(
                track_ids=keys,
                class_name=cls,
                subtype=subtype,
                layout=prop["layout"],
                reference_frames=references,
            )
        )
    return layouts


def validate_window(
    rows, *, dataset, poses, camera_k, track_ids, current_frame, anchors, gate
):
    from cone_instances import refine_cone_instances
    from evidence_quality import refine_evidence
    from parking_instances import refine_parking_instances

    kwargs = dict(
        dataset=dataset,
        poses=poses,
        camera_k=camera_k,
        track_ids=track_ids,
        current_frame=current_frame,
        anchors=anchors,
    )
    rows, cones = (
        refine_cone_instances(rows, **kwargs)
        if any(t["class_name"] == "traffic_cone" for t in rows)
        else (rows, {})
    )
    rows, signs = (
        refine_parking_instances(rows, **kwargs)
        if any(family(t["class_name"]) == "sign" for t in rows)
        else (rows, {})
    )
    proposals = cones.get("layouts") or [
        dict(track_ids=g, layout="line") for g in cones.get("groups", [])
    ]
    proposals += [dict(track_ids=g, layout="line") for g in signs.get("groups", [])]
    rows, merges = reconcile_fragments(rows, poses, camera_k)
    rows, rejected = refine_evidence(rows, dataset=dataset)
    rows, held = confirm_views(rows, dataset, gate)
    deferred = [
        {"track_id": r["track_id"], "reason": r["evidence_quality"]["reason"]}
        for r in rejected
    ]
    deferred.extend(held)
    deferred.extend(cones.get("deferred", []))
    layouts = confirm_layouts(rows, proposals)
    for group in layouts:
        for r in rows:
            if r["track_id"] in group["track_ids"]:
                r.setdefault("subtype", group["subtype"])
                r.setdefault("row_instance", True)
    return rows, dict(
        layouts=layouts,
        merges=merges,
        deferred=deferred,
        parking_absorbed=signs.get("absorbed", []),
    )
