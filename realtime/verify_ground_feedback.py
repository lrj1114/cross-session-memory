"""Read-only 08-27 ground-object regression. Match measured pixels across detector runs."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
PRIMARY = 1251
PART = 1274


def _read(folder, name):
    return json.loads((folder / f"{name}.json").read_bytes())


def _key(o):
    return o["source"], o["frame_idx"], tuple(o["box"])


def _views(row, part=False):
    for key, role in (("observations", "main"), ("duplicate_observations", "alternate")):
        for o in row.get(key, []):
            yield row["track_id"], "part" if part else role, o
    for child in row.get("parts", []):
        yield from _views(child, True)


def _tracks(folder):
    rows = _read(folder, "tracks")
    tracks = {t["track_id"]: t for t in rows}
    if len(rows) != len(tracks) or _read(folder, "runtime")["session_id"] != "20260827_151638":
        raise ValueError(f"Expected unique tracks for the 08-27 recording in {folder}")
    return tracks


def _source(folder):
    source = Path(_read(folder, "replay")["source"]).resolve()
    if _read(source, "runtime")["session_id"] != _read(folder, "runtime")["session_id"]:
        raise ValueError("Detector and replay must use the same recording")
    return source


def _check(folder, old, *, fresh):
    current = _tracks(folder)
    source = _source(folder)
    expected = {}
    for tid, t in old.items():
        if t["class_name"] != "drain_grate":
            continue
        for _, role, o in _views(t):
            k = _key(o)
            if k in expected:
                raise ValueError(f"Ambiguous baseline detection {k}")
            expected[k] = (tid, role, o)

    # Each run has its own detector track numbers. The raw detector name,
    # frame and original box identify the same measurement across runs.
    raw = defaultdict(list)
    for name in ("tracks", "tentative_tracks"):
        for t in _read(source, name):
            for o in t["observations"]:
                if _key(o) in expected:
                    raw[_key(o)].append((t["track_id"], o))
    found = defaultdict(list)
    for owner, t in current.items():
        for carrier, role, o in _views(t):
            k = _key(o)
            if k in expected:
                found[k].append((owner, carrier, role, o))
            elif t["class_name"] == "drain_grate":
                raise ValueError(f"Unexpected measurement on ground object #{owner}: {k}")

    assignments = defaultdict(set)
    roles = defaultdict(Counter)
    parts = set()
    for key, (tid, old_role, before) in expected.items():
        if len(raw[key]) != 1 or len(found[key]) != 1:
            raise ValueError(f"#{tid} has missing or repeated detector evidence {key}")
        raw_id, original = raw[key][0]
        owner, carrier, role, after = found[key][0]
        if raw_id != after["source_track_id"] or (not fresh and raw_id != before["source_track_id"]):
            raise ValueError(f"Changed detector source ID for {key}")
        if any(
            before[field] != after[field] or original[field] != after[field]
            for field in ("depth_m", "position_m")
        ):
            raise ValueError(f"Changed measured geometry for {key}")
        if role != ("part" if tid == PART else old_role):
            raise ValueError(f"Changed voting role for #{tid} at {key}")
        assignments[tid].add(owner)
        roles[tid][role] += 1
        if tid == PART:
            parts.add(carrier)
    if any(len(ids) != 1 for ids in assignments.values()) or len(parts) != 1:
        raise ValueError("A baseline track was split or its source part is missing")
    owners = {tid: next(iter(ids)) for tid, ids in assignments.items()}
    parent = owners[PRIMARY]
    child = parts.pop()
    if parent != owners[PART] or child in current or (not fresh and (parent, child) != (PRIMARY, PART)):
        raise ValueError("The complete grate must own the part, which cannot remain a separate node")
    if len(set(owners.values())) != len(owners) - 1 or owners[885] == owners[895]:
        raise ValueError("Other ground objects were combined")
    for tid, owner in owners.items():
        t = current[owner]
        if (
            t["class_name"] != "drain_grate"
            or t["category_review"]["shape"] != old[tid]["category_review"]["shape"]
        ):
            raise ValueError(f"Ground class or shape changed for #{tid}")
    t = current[parent]
    for key in ("best_frame", "best_box", "frames", "num_obs", "position_m", "dimensions_m"):
        if t[key] != old[PRIMARY][key]:
            raise ValueError(f"The part changed the complete grate's {key}")
    best = next(v for v in old[PRIMARY]["instance_views"] if v["frame_idx"] == t["best_frame"])
    if not any(
        all(v[k] == best[k] for k in ("frame_idx", "box", "component_boxes"))
        for v in t.get("instance_views", [])
    ):
        raise ValueError("Missing the original complete same-frame enclosure")
    if child not in t["part_track_ids"] or child not in t["fragment_track_ids"]:
        raise ValueError("Missing source part lineage")
    links = [
        e
        for m in _read(folder, "fragment_audit")["merges"]
        if m["track_id"] == parent
        for e in m["evidence"]
        if e.get("reason") == "ground_part" and e.get("context_id") == child
    ]
    if len(links) != 1 or len(set(links[0]["visual_frames"])) < 2:
        raise ValueError("Missing repeated physical evidence")
    proof = links[0]
    return {
        "run": folder.name,
        "detector": source.name,
        "objects": len(current),
        "source_keys_checked": len(expected),
        "baseline_to_owner": dict(sorted(owners.items())),
        "ground_objects": len(set(owners.values())),
        "primary": parent,
        "source_part": child,
        "primary_roles": dict(roles[PRIMARY]),
        "part_roles": dict(roles[PART]),
        "part_is_node": child in current,
        "best_frame": t["best_frame"],
        "best_box": t["best_box"],
        "component_boxes": best["component_boxes"],
        "nested_frames": proof["frames"],
        "visual_frames": proof["visual_frames"],
        "separate_covers": [owners[885], owners[895]],
    }


def verify(run, redetected=None, baseline=RUNS / "full-0827-v41-views"):
    old = _tracks(baseline)
    if len(old) != 279:
        raise ValueError("Expected the 279-track views release as the baseline")
    report = {"baseline": baseline.name, "current": _check(run, old, fresh=False)}
    if redetected:
        if _source(run) == _source(redetected):
            raise ValueError("Expected an independent detector input for redetection")
        report["redetected"] = _check(redetected, old, fresh=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=RUNS / "full-0827-v41-views")
    parser.add_argument("--run", type=Path, default=RUNS / "full-0827-v41-ground")
    parser.add_argument("--redetected", type=Path)
    print(json.dumps(verify(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
