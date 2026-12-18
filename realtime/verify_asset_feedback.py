"""Read-only scoring of the user-reported 08-27 examples against the 417-track release.

Never imported by mapping. A displayed ID can be reassigned or split. Follow
the measured source frame and box, including alternates and attached parts.
"""

import argparse
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
GROUPS = (
    (652, 654, 10000005, 666, 668, 667),
    (606, 607, 610, 613, 614),
    (264, 258),
    (114, 117, 130, 129),
    (940, 955, 936),
    (842, 846, 852),
    (969, 957),
    (640, 647),
    (623, 621),
    (567, 581),
    (235, 238, 248, 260),
    (951, 965),
    (1117, 1133),
    (168, 169),
    (1107, 1112, 1115),
)
FEEDBACK = (
    950,
    1195,
    970,
    938,
    904,
    954,
    944,
    245,
    239,
    234,
    252,
    209,
    217,
    267,
    246,
    1125,
    1129,
    1109,
    216,
    28,
    224,
    960,
    108,
    109,
    94,
    90,
    670,
    129,
    1112,
    1127,
    1005,
)


def read(folder, name):
    return json.loads((folder / f"{name}.json").read_bytes())


def key(t, o):
    # The row reconstructor assigns fresh source IDs. Its measured boxes
    # distinguish adjacent cones even when they share the same raw detectors.
    source = None if t.get("row_instance") else o.get("source_track_id", t["track_id"])
    return source, o["source"], o["frame_idx"], tuple(o["box"])


def verify_occlusion(run, previous=None):
    session = read(run, "runtime")["session_id"]
    with closing(sqlite3.connect((run / "memory.sqlite3").resolve().as_uri() + "?mode=ro", uri=True)) as db:
        events = db.execute(
            "SELECT session_id,entity_id,details_json FROM events WHERE change_type='occluded'"
        ).fetchall()
        if len(events) != 1:
            raise ValueError("Expected exactly the 08-27 cabinet event in this recording history")
        sid, entity, details = events[0]
        row = db.execute("SELECT class_name,status FROM entities WHERE entity_id=?", (entity,)).fetchone()
    if sid != "20260827_151638" or row != ("fire_cabinet", "live") or (previous and entity != previous):
        raise ValueError("Incorrect cabinet history or state")
    views = json.loads(details)["query_views"]
    frames = sorted({v["frame_idx"] for v in views})
    matches = [t for t in read(run, "tracks") if t.get("matched_entity_id") == entity]
    if len(matches) != 1 or matches[0]["class_name"] != "fire_cabinet" or len(frames) < 2:
        raise ValueError("Missing multi-view evidence or unique identity")
    return dict(
        session=session, entity=entity, track=matches[0]["track_id"], event_session=sid, frames=frames
    )


def observation_owners(folder):
    # Detector replay may issue different source track IDs. Compare the
    # detector, original pixel box and source frame independently of IDs.
    destinations = defaultdict(list)

    def collect(owner, track):
        for obs in track.get("observations", []) + track.get("duplicate_observations", []):
            destinations[key(track, obs)[1:]].append(owner)
        for part in track.get("parts", []):
            collect(owner, part)

    current = {t["track_id"]: t for t in read(folder, "tracks")}
    for owner, row in current.items():
        collect(owner, row)
    return current, destinations


def verify_redetected(folder, old, groups):
    current, destinations = observation_owners(folder)
    owners = []
    for group in groups:
        hits = {
            tuple(destinations[key(old[i], obs)[1:]])
            for i in group["baseline"]
            for obs in old[i]["observations"]
        }
        if len(hits) != 1 or len(next(iter(hits))) != 1:
            raise ValueError(f"Missing or ambiguous redetection for {group['baseline']}")
        tid = next(iter(hits))[0]
        if tid in owners or current[tid]["class_name"] != group["class"]:
            raise ValueError(f"Redetection combined distinct objects or changed class for {tid}")
        owners.append(tid)
    return owners


def verify(baseline, run, redetected=None, next_run=None):
    session = read(run, "runtime")["session_id"]
    if session != "20260827_151638" or session != read(baseline, "runtime")["session_id"]:
        raise ValueError("This regression compares two releases of the 08-27 recording only")
    original = read(baseline, "tracks")
    old = {t["track_id"]: t for t in original}
    tracks = read(run, "tracks")
    new = {t["track_id"]: t for t in tracks}
    if len(original) != 417 or len(old) != 417 or len(tracks) != len(new) or not new:
        raise ValueError("Expected the original 417 tracks and unique current IDs")
    evidence = defaultdict(list)

    def index(owner, row):
        for view in row.get("observations", []) + row.get("duplicate_observations", []):
            evidence[key(row, view)].append(owner)
        for child in row.get("parts", []):
            index(owner, child)

    for tid, t in new.items():
        index(tid, t)
    held = {
        key(item, o)
        for asset in read(run, "asset_audit").values()
        for item in asset.get("held", [])
        for o in item["observations"]
    }
    raw_reviews = read(run, "semantic_audit")["rows"]
    reviews = {r["track_id"]: r for r in raw_reviews + read(run, "category_audit")["rows"]}

    def counts(tid):
        return Counter(owner for o in old[tid]["observations"] for owner in evidence[key(old[tid], o)])

    def owner(tid):
        t = old[tid]
        targets = {tuple(evidence[key(t, o)]) for o in t["observations"]}
        if len(targets) != 1 or len(next(iter(targets))) != 1:
            raise ValueError(f"#{tid} has missing, duplicated or split evidence: {counts(tid)}")
        return next(iter(targets))[0]

    splits = read(run, "instance_fusion")["splits"]
    split_ids = {r["track_id"]: r["new_track_id"] for r in splits}
    members = read(run, "row_audit")["members"]
    generated = sorted([r["new_track_id"] for r in splits] + [m["track_id"] for m in members])
    if (
        not generated
        or generated[0] <= max(r["track_id"] for r in raw_reviews)
        or any(type(i) is not int or i <= 0 for i in new)
        or max(new) >= 10_000_000
        or max(new) > generated[-1]
        or generated != list(range(generated[0], generated[0] + len(generated)))
    ):
        raise ValueError("Unexpected ID range or duplicate allocation")
    remap = {}
    for tid, t in old.items():
        if tid < 10_000_000:
            continue
        dest = owner(tid)
        assigned = split_ids[t["split_from"]] if "split_from" in t else dest
        if (
            assigned not in generated
            or assigned not in new[dest].get("fragment_track_ids", [dest])
            or t.get("subtype") != new[dest].get("subtype")
        ):
            raise ValueError(f"Unverified ID lineage: #{tid} -> #{dest}")
        remap[tid] = {"assigned": assigned, "instance": dest, "observations": len(t["observations"])}
    if len({r["assigned"] for r in remap.values()}) != len(remap):
        raise ValueError("Reused generated ID")

    groups = []
    for group in GROUPS:
        destinations = {owner(i) for i in group}
        if len(destinations) != 1:
            raise ValueError(f"Unmerged group {group}: {destinations}")
        tid = destinations.pop()
        t = new[tid]
        contributors = t.get("fragment_track_ids", [])
        expected = {remap[i]["assigned"] if i in remap else i for i in group}
        if not expected.issubset(contributors):
            raise ValueError(f"Missing member lineage on #{tid}")
        groups.append(
            {
                "baseline": group,
                "instance": tid,
                "class": t["class_name"],
                "contributors": contributors,
                "parts": t.get("part_track_ids", []),
                "best_frame": t["best_frame"],
                "best_box": t["best_box"],
            }
        )
    if len({g["instance"] for g in groups}) != len(groups):
        raise ValueError("Two distinct reported objects collapsed to the same instance")
    bike = new[owner(951)]
    if bike["class_name"] != "motorcycle" or (bike.get("appearance") or {}).get("color") != "粉色":
        raise ValueError("Missing pink motorcycle appearance")

    feedback = []
    for i in FEEDBACK:
        if i not in old:
            feedback.append({"old_id": i, "status": "absent_from_baseline"})
            continue
        t, review = old[i], reviews.get(i, {})
        best = next(o for o in t["observations"] if o["frame_idx"] == t["best_frame"])
        outcomes = [
            {
                "instance": j,
                "class": new[j]["class_name"],
                "observations": n,
                "part": i in new[j].get("part_track_ids", []),
                "best_frame": new[j]["best_frame"],
                "best_box": new[j]["best_box"],
            }
            for j, n in sorted(counts(i).items())
        ]
        feedback.append(
            {
                "old_id": i,
                "old_class": t["class_name"],
                "old_best_frame": t["best_frame"],
                "old_best_box": t["best_box"],
                "old_observations": len(t["observations"]),
                "old_best_held_by_asset_review": key(t, best) in held,
                "asset_held": sum(key(t, o) in held for o in t["observations"]),
                "review": review.get("action"),
                "reason": review.get("reason"),
                "outcomes": outcomes,
            }
        )
    cabinet = verify_occlusion(run)
    checks = {"cabinet": cabinet}
    if redetected:
        checks["redetected"] = dict(
            groups=verify_redetected(redetected, old, groups),
            cabinet=verify_occlusion(redetected, cabinet["entity"]),
        )
    if next_run:
        checks["next_cabinet"] = verify_occlusion(next_run, cabinet["entity"])
    return {
        **checks,
        "session": session,
        "baseline": baseline.name,
        "run": run.name,
        "old_tracks": len(old),
        "new_tracks": len(new),
        "verified_groups": len(groups),
        "groups": groups,
        "motorcycle": bike["appearance"],
        "id_range": [min(new), max(new)],
        "generated_range": [generated[0], generated[-1]],
        "old_long_ids": remap,
        "feedback": feedback,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=RUNS / "full-0827-v41-instances-reviewed")
    parser.add_argument("--run", type=Path, default=RUNS / "full-0827-v41-assets")
    parser.add_argument("--redetected", type=Path)
    parser.add_argument("--next-run", type=Path)
    print(json.dumps(verify(**vars(parser.parse_args())), ensure_ascii=False, indent=2, allow_nan=False))
