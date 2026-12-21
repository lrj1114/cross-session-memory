"""Persist observed instances before deriving sets or inferring presence changes."""

from __future__ import annotations

import json
import math
from hashlib import sha256

import numpy as np
from scipy.optimize import linear_sum_assignment


def reserve_arrays(updater, tracks, layouts):
    """Match a row to its historical members as a set, preserving one-to-one identity.

    A tight per-pair gate alone switches front/back signs during a shifted
    revisit. Compare centered configurations, but never move the observations.
    """
    by_id = {t.track_id: t for t in tracks}
    choices = []
    for row in layouts:
        if row["subtype"] != "parking_a_frame":
            continue
        members = [by_id[tid] for tid in row["track_ids"]]
        if len(members) < 2:
            continue
        current = np.array([t.center for t in members])
        for gid, ids in updater.groups.items():
            if updater.entities[gid]["class_name"] != "temporary_sign" or len(
                ids
            ) != len(members):
                continue
            if any(
                updater.entities[eid].get("subtype") not in {None, row["subtype"]}
                for eid in ids
            ):
                continue
            previous = np.array([updater.entities[eid]["pos"] for eid in ids])
            shift = current.mean(0) - previous.mean(0)
            if np.linalg.norm(shift[:2]) > 1.8 or abs(shift[2]) > 0.8:
                continue
            error = np.linalg.norm(
                current[:, None, :] - previous[None, :, :] - shift, axis=2
            )
            i, j = linear_sum_assignment(error)
            if max(error[i, j]) > 0.70:
                continue
            mapping = [
                (
                    members[a].track_id,
                    ids[b],
                    float(np.linalg.norm(current[a, :2] - previous[b, :2])),
                )
                for a, b in zip(i, j)
            ]
            choices.append(
                (float(error[i, j].mean() + 0.25 * np.linalg.norm(shift)), gid, mapping)
            )
    reserved = {}
    used = set()
    for _, gid, mapping in sorted(choices):
        if any(tid in reserved or eid in used for tid, eid, _ in mapping):
            continue
        for tid, eid, distance in mapping:
            reserved[tid] = (eid, distance)
            used.add(eid)
    return reserved


def projected_fixed_candidates(updater, track):
    """Flag possible repeat views outside the normal 3-D gate, never merge on proximity alone.

    Distant depth can come from a foreground hedge. Require the historical
    center in multiple real boxes across a moving camera before withholding
    a new ID. Competing identities remain reviewable in the track ledger.
    """
    if track.mobility != "immovable":
        return []
    views = {}
    for obs in track.observations:
        frame = obs["frame_idx"]
        if frame in updater.query_poses and not obs.get("truncated") and obs.get("box"):
            views[frame] = (updater.query_poses[frame], obs["box"])
    if len(views) < 5:
        return []
    candidates = []
    for eid, ent in updater.entities.items():
        if (
            ent["class_name"] != track.cls
            or ent["mobility"] != "immovable"
            or ent["entity_kind"] != "object"
            or np.linalg.norm(ent["pos"] - track.center) > 5
        ):
            continue
        votes = []
        for pose, (x, y, u, v) in views.values():
            xyz = pose[:3, :3].T @ (ent["pos"] - pose[:3, 3])
            if xyz[2] < 1:
                continue
            px, py, depth = updater.k @ xyz
            if x <= px / depth <= u and y <= py / depth <= v:
                votes.append(pose[:3, 3])
        if (
            len(votes) >= max(5, 0.7 * len(views))
            and np.linalg.norm(np.ptp(votes, axis=0)) >= 0.5
        ):
            candidates.append(eid)
    return sorted(candidates)


def register_observations(updater, rows, restored):
    """Record a clear unassociated multi-view object without claiming a change.

    This operation writes the candidate-run ledger only. Ground-truth and
    user-reviewed ledgers are never modified. There is no 'appeared' event
    without sufficient earlier visibility and an affirmative comparison.
    """
    by_id = {t.track_id: t for t in restored}
    for row in rows:
        tr = by_id[row["track_id"]]
        if tr.matched_entity_id or tr.track_id in updater.group_overviews:
            continue
        sub = row.get("subtype")
        if row.get("furniture_auto"):
            name = row["furniture_auto"]["name"]
            views = row.get("instance_views", [])
        elif row.get("row_instance"):
            name = {
                "striped_cone": "黄黑路锥",
                "warning_cone": "路锥",
                "parking_a_frame": "A 字停车标牌",
                "reflective_post": "反光立柱",
            }.get(sub, tr.cls)
            views = tr.observations
        elif row.get("structure_family") and tr.cls in {
            "building",
            "trash_can",
            "bench",
            "lamp_post",
            "fire_cabinet",
        }:
            # Fragment-only and losing assignments cannot create new identities.
            if row["association"]["action"] in {
                "ambiguous",
                "duplicate_candidate",
                "suspected_replaced",
            }:
                continue
            if tr.cls == "building":
                geom = row.get("facade_geometry", {})
                if (
                    geom.get("extent_m", 0) < 4
                    or geom.get("max_residual_m", math.inf) > 1.25
                ):
                    continue
            elif tr.best_truncated:
                continue
            views = tr.observations
            if len({o["frame_idx"] for o in views}) < 5:
                continue
            if tr.cls != "building" and (
                possible := projected_fixed_candidates(updater, tr)
            ):
                row["association"].update(
                    action="ambiguous",
                    candidate_ids=possible,
                    reason="projected_fixed_object",
                )
                continue
            name = {
                "building": "建筑立面",
                "trash_can": "垃圾桶",
                "lamp_post": "灯柱",
                "bench": "长椅",
                "fire_cabinet": "消防柜",
            }[tr.cls]
        else:
            continue
        if len({o["frame_idx"] for o in views}) < 3:
            continue
        eid = f"instance:{updater.session_id}:{tr.track_id}"
        position = json.dumps(np.round(tr.center, 4).tolist())
        updater.con.execute(
            """INSERT INTO entities VALUES (?, ?, ?, 'live', ?, ?, ?, ?, 'object')""",
            (
                eid,
                tr.cls,
                tr.mobility,
                position,
                updater.session_seq,
                updater.session_seq,
                name,
            ),
        )
        updater._write_track_observation(
            eid,
            tr,
            "seen",
            {
                **updater._track_evidence(tr),
                "mode": "automatic_multiview_observation",
                "subtype": sub,
                "instance_type": row.get("instance_type"),
                "frames_sampled": [v["frame_idx"] for v in views],
                "row_instance": row.get("row_instance"),
                "structure_family": row.get("structure_family"),
                "facade_geometry": row.get("facade_geometry"),
                "instance_views": row.get("instance_views", []),
                "desc_zh": name,
            },
        )
        tr.matched_entity_id = eid
        updater.seen_entities.add(eid)
        row["association"].update(observation_only=True, entity_id=eid)


def resolve_layouts(known, layouts, observed):
    """Current physical sets can span several older, fragmented parent IDs."""
    ids = {t.track_id: eid for eid, t in observed.items()}
    parents = {}
    geometry = {}
    owned = set()
    for row in layouts:
        keys = row["track_ids"]
        if len(keys) < 2 or len(set(keys)) != len(keys):
            raise ValueError("An array requires distinct members")
        members = [ids[key] for key in keys if key in ids]
        if len(members) < 2:
            continue
        if owned.intersection(members):
            raise ValueError("An object cannot belong to two arrays in one recording")
        owned.update(members)
        prior = sorted(
            (len(set(members).intersection(links)), gid)
            for gid, links in known.items()
            if set(members).intersection(links)
        )
        if (
            len(prior) == 1
            and prior[0][0] >= 2
            and prior[0][1] not in parents
            and prior[0][0] >= len(members) / 2
        ):
            gid = prior[0][1]
            parents[gid] = members + sorted(set(known[gid]) - set(members))
        else:
            digest = sha256("\0".join(sorted(members)).encode()).hexdigest()[:20]
            gid = f"group:array:{row['class_name']}:{digest}"
            parents[gid] = members
        geometry[gid] = {**row, "previous_groups": [key for _, key in prior]}
    for gid, members in known.items():
        if gid in parents:
            continue
        remaining = [eid for eid in members if eid not in owned]
        if len(remaining) >= 2:
            parents[gid] = remaining
    for gid in geometry:
        parents[gid] = [
            eid
            for eid in parents[gid]
            if eid not in owned or observed[eid].track_id in geometry[gid]["track_ids"]
        ]
    return parents, geometry


def describe_layout(info, matched, layout):
    """Export ordered member coordinates, evidence, and measured distances."""
    observed = list(matched.items())
    if layout:
        order = {tid: i for i, tid in enumerate(layout["track_ids"])}
        observed.sort(key=lambda pair: order[pair[1].track_id])
    info["members"] = [
        {
            "entity_id": eid,
            "track_id": tr.track_id,
            "position_m": np.round(tr.center, 4).tolist(),
            "best_frame": tr.best_frame,
            "best_box": tr.best_box,
        }
        for eid, tr in observed
    ]
    info["member_track_ids"] = [m["track_id"] for m in info["members"]]
    if layout:
        info["layout"] = layout["layout"]
        info["subtype"] = layout["subtype"]
        info["previous_groups"] = layout["previous_groups"]
        info["reference_frames"] = list(layout.get("reference_frames", []))
        info["references"] = []
        for frame in info["reference_frames"]:
            boxes = []
            for i, (eid, tr) in enumerate(observed, 1):
                view = next(
                    (o for o in tr.observations if o["frame_idx"] == frame), None
                )
                if view is not None:
                    boxes.append(
                        {
                            "entity_id": eid,
                            "track_id": tr.track_id,
                            "member_number": i,
                            "bbox": view["box"],
                        }
                    )
            if len(boxes) < 2:
                continue
            region = [
                fn(b["bbox"][j] for b in boxes)
                for j, fn in enumerate((min, min, max, max))
            ]
            info["references"].append({"frame": frame, "boxes": boxes, "bbox": region})
        if info["references"]:
            # Choose the clearest witness with maximum independent coverage.
            ref = info["references"][0]
            info.update(
                overview_frame=ref["frame"],
                overview_box=ref["bbox"],
                member_reference_frame=ref["frame"],
                member_reference_boxes=ref["boxes"],
            )
        info["gaps_m"] = [
            round(math.dist(a["position_m"][:2], b["position_m"][:2]), 3)
            for a, b in zip(info["members"], info["members"][1:])
        ]
        if layout.get("measured_positions_m"):
            positions = dict(
                zip(layout["track_ids"], layout["measured_positions_m"], strict=True)
            )
            for m in info["members"]:
                m["measured_position_m"] = positions[m["track_id"]]
            info["max_adjustment_m"] = layout["max_adjustment_m"]
        coords = np.asarray(
            [m.get("measured_position_m", m["position_m"])[:2] for m in info["members"]]
        )
        if len(coords) >= 3 and info["layout"] == "line":
            local = coords - coords.mean(axis=0)
            info["measured_line_rms_m"] = round(
                float(
                    np.linalg.svd(local, compute_uv=False)[-1] / math.sqrt(len(local))
                ),
                4,
            )


def contested_slot(entity, tracks):
    """Avoid declaring a free slot inside the correspondence uncertainty of a row.

    A different physical ID in the same neighborhood is not proof of continuity
    either. Retain the original negative candidate with an explicit review flag.
    """
    if entity["class_name"] not in {"traffic_cone", "temporary_sign"}:
        return None
    for tr in tracks:
        kind = getattr(tr, "subtype", None)
        if not kind:
            continue
        related = tr.cls == entity["class_name"] or (
            kind == "reflective_post" and entity["class_name"] == "traffic_cone"
        )
        if not related:
            continue
        gate = 1.6 if entity["class_name"] == "traffic_cone" else 1.35
        d = math.dist(entity["pos"][:2], tr.center[:2])
        if d < gate and abs(entity["pos"][2] - tr.center[2]) < 0.9:
            return {
                "track_id": tr.track_id,
                "distance_m": round(d, 3),
                "reason": "nearby_individual_in_slot",
            }
    return None
