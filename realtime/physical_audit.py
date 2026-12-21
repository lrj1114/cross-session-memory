"""Check one final incremental map against its own local decisions and evidence.

This checks internal consistency, not accuracy against independent ground truth.
The optional comparison uses overlapping boxes from the SAME recording only.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from itertools import combinations
from pathlib import Path

import numpy as np

from instance_fusion import _area, _overlap
from physical_instances import confirm_layouts, family, match_views


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _check_shared_group(ledger, sid, eid, members):
    """A history group may have several member observations without individual IDs."""
    error = f"More than one node for {eid}"
    if ledger is None:
        raise ValueError(error)
    for row in members:
        assoc = row.get("association") or {}
        if (assoc.get("action") != "member" or assoc.get("entity_id") != eid
                or assoc.get("track_id") != row["track_id"]):
            raise ValueError(error)
    uri = Path(ledger).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        observations = db.execute(
            """SELECT o.evidence_json FROM entity_observations o
               JOIN entities e ON e.entity_id=o.entity_id
               WHERE o.session_id=? AND o.entity_id=? AND e.entity_kind='group'
                 AND o.observation_kind='member'""", (sid, eid)
        )
        observed = Counter(json.loads(data).get("track_id") for data, in observations)
    if observed != Counter(row["track_id"] for row in members):
        raise ValueError(error + " without matching group member observations")


def audit_instances(rows, state, decisions, *, ledger=None):
    def check(value, message):
        if not value:
            raise ValueError(message)

    tracks = {t["track_id"]: t for t in rows}
    check(len(tracks) == len(rows), "More than one final track with the same ID")
    check(
        set(tracks) == {t["track_id"] for t in state["tracks"]},
        "Final map and tracks disagree",
    )
    identities = defaultdict(list)
    for tid, row in tracks.items():
        quality = row.get("evidence_quality") or {}
        check(quality.get("decision") == "keep", f"Unverified representative for {tid}")
        check(np.isfinite(row["position_m"]).all(), f"Invalid position for {tid}")
        box, frame = row["best_box"], row["best_frame"]
        check(
            _area(box) > 0
            and any(
                o["frame_idx"] == frame and o["box"] == box for o in row["observations"]
            ),
            f"Representative has no measurement in frame {frame} for {tid}",
        )
        eid = row.get("matched_entity_id")
        if eid:
            identities[eid].append(row)
        check(
            not set(row.get("part_track_ids", [])) & tracks.keys(),
            f"Part is also an independent node under {tid}",
        )

    for eid, members in identities.items():
        if len(members) > 1:
            _check_shared_group(ledger, state["session_id"], eid, members)

    layouts = {
        frozenset(g["track_ids"]): g for d in decisions for g in d.get("layouts", [])
    }
    groups, used = [], set()
    for group in state["groups"]:
        keys = group["member_track_ids"]
        layout = layouts.get(frozenset(keys))
        check(
            layout and layout["layout"] == group["layout"],
            f"No measured layout for {keys}",
        )
        check(
            not group["pending_member_ids"] and not used.intersection(keys),
            f"Unresolved group {keys}",
        )
        check(
            len(keys) == len(set(keys)) and confirm_layouts(rows, [layout]),
            f"Unverified group {keys}",
        )
        members = [tracks[k] for k in keys]
        check(
            all(t["class_name"] == group["class_name"] for t in members),
            f"Mixed member types for {keys}",
        )
        member_ids = {t["matched_entity_id"] for t in members}
        check(
            len(member_ids) == len(members) == len(group["member_entity_ids"])
            and member_ids == set(group["member_entity_ids"]),
            f"Group references {keys}",
        )
        used.update(keys)
        groups.append(
            {
                "class": group["class_name"],
                "size": len(keys),
                "layout": group["layout"],
                "track_ids": keys,
                "rms_m": group.get("measured_line_rms_m"),
                "reference_frames": group["reference_frames"],
            }
        )
    # These deserve review, not automatic removal. Never merge through an
    # intermediate box or decide by distance to a previous survey alone.
    overlap = []
    buckets = defaultdict(list)
    for row in rows:
        buckets[family(row["class_name"])].append(row)
    for bucket in buckets.values():
        for a, b in combinations(bucket, 2):
            reason = match_views(a, b, {}, None)
            if reason:
                overlap.append([a["track_id"], b["track_id"], reason])
    return {
        "session_id": state["session_id"],
        "nodes": len(rows),
        "by_class": dict(Counter(t["class_name"] for t in rows)),
        "same_frame_verified": len(rows),
        "representative_reselected": sum(
            t["best_frame"] != t["evidence_quality"].get("previous_frame") for t in rows
        ),
        "groups": groups,
        "grouped_nodes": len(used),
        "shared_group_observations": {
            eid: sorted(row["track_id"] for row in members)
            for eid, members in identities.items() if len(members) > 1
        },
        "contested_departures": len(state.get("contested_departures", [])),
        "remaining_shared_boxes": overlap,
        "deferred_by_reason": dict(
            Counter(t["reason"] for d in decisions for t in d.get("deferred", []))
        ),
    }


def compare_observations(old, current):
    """Geometric overlap, not a claim that the old mixed track is one identity."""
    index = defaultdict(list)
    for row in current:
        for view in row["observations"]:
            index[view["frame_idx"]].append((row["track_id"], view["box"]))
    result = []
    for prior in old:
        hits = Counter()
        for view in prior["observations"]:
            box = view["box"]
            for tid, candidate in index[view["frame_idx"]]:
                area = _overlap(box, candidate)
                if area > 0 and area >= 0.45 * (_area(box) + _area(candidate) - area):
                    hits[tid] += 1
        result.append(
            {
                "previous_id": prior["track_id"],
                "class": prior["class_name"],
                "previous_frame": prior["best_frame"],
                "shared_frames_iou45": {
                    str(k): n for k, n in hits.most_common() if n >= 2
                },
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("live", type=Path)
    parser.add_argument(
        "--compare", type=Path, help="Earlier live directory from the same recording"
    )
    args = parser.parse_args()
    state = read(args.live / "live_map.json")
    rows = read(args.live / "tracks.json")
    report = audit_instances(rows, state, read(args.live / "window_decisions.json"),
                             ledger=args.live / "memory.sqlite3")
    if args.compare:
        if read(args.compare / "live_map.json")["session_id"] != state[
            "session_id"
        ] or read(args.live / "timestamps.json") != read(
            args.compare / "timestamps.json"
        ):
            raise ValueError("Comparisons require the same recording and frame clock")
        report["previous_nodes"] = compare_observations(
            read(args.compare / "tracks.json"), rows
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
