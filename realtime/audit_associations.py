#!/usr/bin/env python3
"""Offline audit of cross-session identity links against reviewed observations.

Run only after inference. A same-ID spatial link is a consistency check, not a
calibrated identity decision. Groups, new objects and unreviewed objects are
separate from historical single-object links.
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path


def reference_objects(reviewed_db: Path, session_id: str):
    with closing(sqlite3.connect(reviewed_db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("SELECT seq_no FROM sessions WHERE session_id=?", (session_id,)).fetchone()
        if row is None or row[0] <= 1:
            raise ValueError("Expected a reviewed query session following the baseline")
        old = dict(
            db.execute(
                """SELECT e.entity_id,e.entity_kind FROM entities e WHERE e.first_seen_seq < ?
               AND EXISTS (SELECT 1 FROM entity_observations o JOIN sessions s ON s.session_id=o.session_id
                           WHERE o.entity_id=e.entity_id AND s.seq_no < ? AND o.observation_kind IN ('seen','member'))""",
                (row[0], row[0]),
            )
        )
        positions = defaultdict(list)
        for eid, position in db.execute(
            """SELECT entity_id,position_m FROM entity_observations WHERE session_id=?
               AND observation_kind IN ('seen','member')""",
            (session_id,),
        ):
            if old.get(eid) == "object":
                positions[eid].append(json.loads(position)[:2])
        return old, positions


def audit_tracks(tracks: list[dict], old: dict, positions: dict, radius_m: float) -> dict:
    """Score each linked track against the nearest query observation of that same ID."""
    if not math.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("radius_m must be finite and positive")
    object_links = Counter()
    near_ids, evaluated_ids = set(), set()
    far_links = []
    count = Counter()
    for t in tracks:
        eid = t.get("matched_entity_id")
        if not eid:
            count["unlinked_tracks"] += 1
            continue
        if eid not in old:
            count["new_or_unknown_links"] += 1
            continue
        if old[eid] == "group":
            count["group_links"] += 1
            continue
        object_links[eid] += 1
        if eid not in positions:
            count["unreviewed_object_links"] += 1
            continue
        evaluated_ids.add(eid)
        d = min(math.dist(t["position_m"][:2], p) for p in positions[eid])
        if d <= radius_m:
            near_ids.add(eid)
            count["near_links"] += 1
        else:
            far_links.append({"track_id": t["track_id"], "entity_id": eid, "distance_m": round(d, 3)})
    evaluated = count["near_links"] + len(far_links)
    return {
        "tracks": len(tracks),
        "unlinked_tracks": count["unlinked_tracks"],
        "new_or_unknown_links": count["new_or_unknown_links"],
        "group_links": count["group_links"],
        "historical_object_links": sum(object_links.values()),
        "distinct_historical_objects": len(object_links),
        "extra_object_links": sum(object_links.values()) - len(object_links),
        "multiply_linked_objects": sum(n > 1 for n in object_links.values()),
        "unreviewed_object_links": count["unreviewed_object_links"],
        "reviewed_shared_objects": len(positions),
        "reviewed_linked_objects": len(evaluated_ids),
        "reviewed_near_objects": len(near_ids),
        "reviewed_id_coverage": round(len(near_ids) / len(positions), 4) if positions else None,
        "evaluated_links": evaluated,
        "near_links": count["near_links"],
        "far_links": len(far_links),
        "far_link_details": far_links,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument(
        "--reviewed-db",
        type=Path,
        default=Path(__file__).resolve().parent / "backup/master_memory-reviewed.sqlite3",
    )
    p.add_argument("--session-id", default="20260827_151638")
    p.add_argument("--radius-m", default=2.8, type=float)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    old, positions = reference_objects(args.reviewed_db, args.session_id)
    report = {"session_id": args.session_id, "radius_m": args.radius_m, "runs": {}}
    for run in args.runs:
        if (run / "runtime.json").exists():
            sid = json.loads((run / "runtime.json").read_text())["session_id"]
            if sid != args.session_id:
                p.error(f"Session mismatch in {run}")
        tracks = json.loads((run / "tracks.json").read_text())
        summary = audit_tracks(tracks, old, positions, args.radius_m)
        report["runs"][str(run)] = summary
        print(
            f"{run}: {summary['historical_object_links']} history links, "
            f"{summary['extra_object_links']} extra, "
            f"{summary['reviewed_near_objects']}/{len(positions)} reviewed IDs within {args.radius_m:g} m, "
            f"{summary['far_links']}/{summary['evaluated_links']} outside"
        )
    if args.out:
        args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
