"""Stationary two-wheeler clusters. A cluster is a location, never a vehicle count."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from workspace_paths import PROJECT

CLASS = "two_wheeler_parking"
NAME = "两轮车停车区"
BIKES = {"bicycle", "motorcycle"}


def _overlap(a, b):
    """Intersection over smaller box, to reject nested duplicates."""

    def area(r):
        return (r[2] - r[0]) * (r[3] - r[1])

    return (
        max(0, min(a[2], b[2]) - max(a[0], b[0]))
        * max(0, min(a[3], b[3]) - max(a[1], b[1]))
        / max(1, min(area(a), area(b)))
    )


def _boxes(vehicles):
    boxes = []
    for v in sorted(vehicles, key=lambda v: -v["confidence"]):
        if v["class_name"] not in BIKES or v["confidence"] < 0.35:
            continue
        b = list(map(round, v["bbox_xyxy"]))
        if (
            b[3] - b[1] < 32
            or b[2] - b[0] < 12
            or any(_overlap(a, b) > 0.55 for a in boxes)
        ):
            continue
        boxes.append(b)
    return boxes


def _project_row(db, sid, dataset, camera, f, boxes):
    """Accept a row only when three separated detections have measurable depth."""
    import numpy as np

    result = db.execute(
        "SELECT pose FROM session_poses WHERE session_id=? AND frame_idx=?", (sid, f)
    ).fetchone()
    path = dataset / "depth" / f"{f:06d}.npy"
    if not result or not result[0] or not path.is_file():
        return []
    pose = np.array(json.loads(result[0]))
    depth = np.load(path, mmap_mode="r")
    points = []
    for x, y, x2, y2 in boxes:
        cx, cy = (x + x2) / 2, (y + y2) / 2
        dx, dy = (x2 - x) / 4, (y2 - y) / 4
        patch = depth[round(cy - dy) : round(cy + dy), round(cx - dx) : round(cx + dx)]
        valid = patch[(patch > 0.6) & (patch < 14)]
        if len(valid) < max(10, patch.size * 0.3):
            continue
        point = pose[:3, 3] + pose[:3, :3] @ (camera @ [cx, cy, 1]) * np.median(valid)
        if all(math.dist(point[:2], p[:2]) > 0.45 for p in points):
            points.append(point.tolist())
    return points


def _center(points):
    return [round(median(axis), 3) for axis in zip(*points)]


def _stationary(a, b):
    # Require three different positions in both views. No vehicle identity is inferred.
    remaining = list(b)
    matched = 0
    for p in a:
        if not remaining:
            break
        q = min(remaining, key=lambda x: math.dist(x[:2], p[:2]))
        if math.dist(p[:2], q[:2]) < 0.65:
            remaining.remove(q)
            matched += 1
    return matched >= 3


def _depth_groups(db, sid, dataset, candidates, results):
    if not candidates or not (dataset / "camera_info.json").is_file():
        return
    import numpy as np

    camera = np.linalg.inv(
        json.loads((dataset / "camera_info.json").read_bytes())["intrinsics"]
    )
    placed = []
    for f, boxes in candidates:
        points = _project_row(db, sid, dataset, camera, f, boxes)
        if len(points) < 3 or any(
            math.dist(a[:2], b[:2]) > 10 for a in points for b in points
        ):
            continue
        pos = _center(points)
        if any(math.dist(pos[:2], r["position"][:2]) < 10 for r in results):
            continue
        placed.append((f, boxes, points, pos))
    for f, boxes, points, pos in sorted(placed, key=lambda v: -len(v[2])):
        if any(math.dist(pos[:2], r["position"][:2]) < 10 for r in results):
            continue
        support = [
            i for i, _, p, _ in placed if abs(i - f) <= 60 and _stationary(points, p)
        ]
        if len(support) >= 4 and max(support) - min(support) >= 15:
            results.append(
                {
                    "frame": f,
                    "box": _bounds(boxes),
                    "position": pos,
                    "track_ids": [],
                    "supporting_frames": len(support),
                    "aliases": {},
                    "mixed_ids": [],
                    "split_boxes": {},
                }
            )


def _bounds(boxes):
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def _row(boxes, anchors):
    # Expand from a parked track, requiring neighbors near the same ground line.
    row = [b for b in boxes if any(_overlap(b, a) > 0.55 for a in anchors)]
    for b in row:
        for a in boxes:
            h = min(a[3] - a[1], b[3] - b[1])
            if (
                a not in row
                and abs(a[3] - b[3]) < 0.6 * h
                and max(a[0] - b[2], b[0] - a[2]) < 0.5 * h
            ):
                row.append(a)
    if len(row) < 3:
        return None
    return len(row), _bounds(row)


def _clusters(tracks):
    """Limit total diameter so an isolated vehicle cannot chain two rows together."""
    groups = []
    for t in sorted(tracks, key=lambda t: t["track_id"]):
        if (
            t.get("class_name") not in BIKES
            or t.get("motion_state") != "parked"
            or not t.get("position_m")
        ):
            continue
        for group in groups:
            if all(
                math.dist(t["position_m"][:2], other["position_m"][:2]) <= 10
                for other in group
            ):
                group.append(t)
                break
        else:
            groups.append([t])
    return [group for group in groups if len(group) >= 2]


def parking_observations(tracks, detections, projection=None):
    groups = _clusters(tracks)
    anchors = defaultdict(dict)
    for i, group in enumerate(groups):
        for t in group:
            for o in t.get("observations", []):
                if o.get("box") and o.get("class_name") in BIKES:
                    anchors[o["frame_idx"]].setdefault(i, {})[t["track_id"]] = o["box"]
    frames = defaultdict(dict)
    candidates = []
    for line in detections:
        rec = line if isinstance(line, dict) else json.loads(line)
        f = rec["frame_index"]
        project = projection and f % 5 == 0
        if not project and f not in anchors:
            continue
        boxes = _boxes(rec["vehicles"])
        for i, by_id in anchors.get(f, {}).items():
            row = _row(boxes, by_id.values())
            if row:
                frames[i][f] = (*row, list(by_id))
        if project and len(boxes) >= 3:
            candidates.append((f, boxes))
    results = []
    for i, views in frames.items():
        # Require repeated visual support and distinct parked tracks.
        if len(views) < 3 or len(set().union(*(v[2] for v in views.values()))) < 2:
            continue
        group = groups[i]
        f = max(views, key=lambda f: (views[f][0], views[f][1][2] - views[f][1][0], -f))
        pos = [round(median(t["position_m"][k] for t in group), 3) for k in range(3)]
        results.append(
            {
                "frame": f,
                "box": views[f][1],
                "position": pos,
                "track_ids": [t["track_id"] for t in group],
                "supporting_frames": len(views),
                "aliases": {},
                "mixed_ids": [],
                "split_boxes": {},
            }
        )
    if projection:
        _depth_groups(*projection, candidates, results)
    return results


def save_parking(db, sid, tracks, detections, review=None):
    """Persist the per-visit evidence with the session copied by the next online run."""
    (replay,) = db.execute(
        "SELECT json_extract(metadata_json,'$.localization_replay.dataset') FROM sessions WHERE session_id=?",
        (sid,),
    ).fetchone()
    projection = (db, sid, PROJECT / replay) if replay else None
    rows = parking_observations(tracks, detections, projection)
    if review:
        if review["session_id"] != sid:
            raise ValueError("Parking review session mismatch")
        by_id = {str(t["track_id"]): t for t in tracks}
        for tid, (frame, box) in review["inputs"].items():
            if [by_id[tid]["best_frame"], by_id[tid]["best_box"]] != [frame, box]:
                raise ValueError(f"Parking review no longer matches {sid} #{tid}")
        (row,) = [
            r for r in rows if set(map(int, review["inputs"])).issubset(r["track_ids"])
        ]
        row.update(
            review["correction"], reviewed_frame=True, reviewed_boxes=review["inputs"]
        )
        for item in review.get("extent_reviews", []):
            (group,) = [
                r
                for r in rows
                if r["frame"] == item["frame"] and r["box"] == item["detected_box"]
            ]
            group.update(box=item["box"], reviewed_frame=True)
    db.execute(
        """UPDATE sessions SET metadata_json=json_set(metadata_json,
                  '$.two_wheeler_parking', json(?)) WHERE session_id=?""",
        (json.dumps(rows), sid),
    )
    return rows


def index_parking(builder, src):
    """Associate nearby revisits one-to-one, against a fixed first location to avoid drift."""
    from build_memory import edge

    zones = {}
    for (
        sid,
        seq,
        raw,
    ) in src.execute("""SELECT session_id,seq_no,json_extract(metadata_json,'$.two_wheeler_parking')
                                     FROM sessions ORDER BY seq_no"""):
        for row in json.loads(raw or "[]"):
            pos = row["position"]
            frame = row["frame"]
            path = builder.rgb_dirs[sid] / f"{frame:06d}.png"
            if not path.is_file() or not (0 <= frame < len(builder.times[sid])):
                raise ValueError(f"Missing parking evidence {sid} frame {frame}")
            place = builder.index.locate(pos)["place_id"]
            nearby = sorted(
                (math.dist(history[0]["position"][:2], pos[:2]), key)
                for key, history in zones.items()
                if history[0]["place"] == place and history[-1]["seq"] != seq
            )
            if (
                nearby
                and nearby[0][0] < 10
                and (len(nearby) == 1 or nearby[1][0] - nearby[0][0] > 1)
            ):
                eid = nearby[0][1]
            else:
                key = min(row["track_ids"]) if row["track_ids"] else f"f{frame}"
                eid = f"zone:two_wheelers:{sid}:{key}"
            zones.setdefault(eid, []).append(
                dict(row, sid=sid, seq=seq, path=str(path), place=place)
            )
    for eid, history in zones.items():
        last = history[-1]
        meta = {"entity_kind": "group", "mobility": "movable", "name": NAME}
        builder.add(
            eid,
            "Entity",
            last["position"],
            NAME,
            [last["path"]],
            cls=CLASS,
            status="live",
            first_seen_seq=history[0]["seq"],
            last_seen_seq=last["seq"],
            **meta,
        )
        for row in history:
            sid, frame = row["sid"], row["frame"]
            start, end = builder.interval(sid, frame, frame)
            oid = f"seen:{sid}:{eid}"
            evidence = [row["path"]]
            overlays = [[{"bbox": row["box"], "label": NAME, "kind": "vehicle"}]]
            frames = [frame]
            for tid, (f, box) in row.get("reviewed_boxes", {}).items():
                if f not in frames[1:]:
                    path = builder.rgb_dirs[sid] / f"{f:06d}.png"
                    if not path.is_file():
                        raise ValueError(f"Missing parking detail {sid} frame {f}")
                    evidence.append(str(path))
                    frames.append(f)
                    overlays.append([])
                overlays[frames.index(f, 1)].extend(
                    {"bbox": b, "kind": "vehicle", "label": f"#{tid}"}
                    for b in row["split_boxes"].get(tid, [box])
                )
            builder.add(
                oid,
                "Observation",
                row["position"],
                f"{NAME}，可见多辆两轮车集中停放。轨迹可能重叠，不据此计车。",
                evidence,
                sid,
                CLASS,
                "observed",
                eid,
                start,
                end,
                frame=frame,
                evidence_frames=frames,
                frame_boxes=overlays,
                first_frame=frame,
                last_frame=frame,
                bbox_2d=row["box"],
                reviewed_frame=bool(row.get("reviewed_frame")),
                position_source="parked_tracks"
                if row["track_ids"]
                else "stationary_depth",
                **meta,
                **{
                    k: row[k]
                    for k in (
                        "track_ids",
                        "aliases",
                        "mixed_ids",
                        "split_boxes",
                        "supporting_frames",
                    )
                },
            )
            edge(builder.db, oid, eid, "OBSERVES", sid)


def parking_inventory(index: Path) -> list[dict]:
    from park_qa import _Question
    from retrieval import Memory

    groups = {}
    with Memory(index) as mem:
        codes = _Question(mem, {}).codes
        for r in mem.db.execute(
            """SELECT o.*,r.seq_no FROM nodes o JOIN recordings r USING(session_id)
                                 WHERE o.kind='Observation' AND o.class_name=? ORDER BY r.seq_no,o.id""",
            (CLASS,),
        ):
            eid = r["entity_id"]
            a = json.loads(r["attributes"])
            pos = [r["x"], r["y"], r["z"]]
            group = groups.setdefault(
                eid,
                {
                    "entity_id": eid,
                    "code": codes[eid],
                    "class_name": CLASS,
                    "name": NAME,
                    "mobility": "movable",
                    "first_seen_seq": r["seq_no"],
                    "observations": [],
                },
            )
            group["observations"].append(
                dict(
                    id=r["id"],
                    session_id=r["session_id"],
                    seq_no=r["seq_no"],
                    track_id=None,
                    start_s=r["start_s"],
                    end_s=r["end_s"],
                    frame=a["frame"],
                    position=pos,
                    box=a["bbox_2d"],
                    path=str((PROJECT / json.loads(r["evidence_refs"])[0]).resolve()),
                    **{
                        k: a[k]
                        for k in ("track_ids", "aliases", "mixed_ids", "split_boxes")
                    },
                )
            )
            group.update(
                place_id=r["place_id"],
                position=pos,
                observation_id=r["id"],
                anchor_id=r["id"],
                last_seen_seq=r["seq_no"],
                visit_count=len(group["observations"]),
            )
    return list(groups.values())
