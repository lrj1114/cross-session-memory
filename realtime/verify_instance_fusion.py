"""Check a reviewed run against its source frames without rerunning detection."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median


def verify_members(run):
    """Check independent coordinates, evidence and durable links on the final ledger."""
    import math
    import sqlite3
    from contextlib import closing

    tracks = json.loads((run / "tracks.json").read_bytes())
    groups = json.loads((run / "groups.json").read_bytes())
    rows = json.loads((run / "row_audit.json").read_bytes())
    by_id = {t["track_id"]: t for t in tracks}
    counts = Counter(final_tracks=len(tracks), final_groups=len(groups))
    if len(tracks) != len(by_id):
        raise ValueError("Duplicate final track IDs")
    with (run / "poses.ndjson").open() as fh:
        located = {
            r["frame_idx"] for r in map(json.loads, fh) if r["status"] == "localized"
        }
    for t in tracks:
        tid = t["track_id"]
        views = t.get("instance_views") or t["observations"]
        if not any(
            v["frame_idx"] == t["best_frame"] and v["box"] == t["best_box"]
            for v in views
        ):
            raise ValueError(f"Missing measured crop on #{tid}")
        if not set(t["frames"]) <= located or t["best_frame"] not in located:
            raise ValueError(f"Missing pose for #{tid}")
        if len(t["position_m"]) != 3 or not all(map(math.isfinite, t["position_m"])):
            raise ValueError(f"Missing 3D coordinates for #{tid}")
        if t.get("row_instance"):
            if t.get("group_observation") or not t.get("matched_entity_id"):
                raise ValueError(f"No individual identity on #{tid}")
            counts["row_instances"] += 1
            x1, y1, x2, y2 = t["best_box"]
            if t["class_name"] == "traffic_cone" and x2 - x1 > 1.12 * (y2 - y1):
                raise ValueError(f"A cone retained a wide crop #{tid}")
    owners = {}
    with closing(
        sqlite3.connect(
            (run / "memory.sqlite3").resolve().as_uri() + "?mode=ro", uri=True
        )
    ) as con:
        if con.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("Broken ledger")
        links = set(
            con.execute("""SELECT src_id,dst_id FROM graph_edges JOIN entities ON entity_id=src_id
                                JOIN sessions USING(session_id) WHERE edge_type='IN_GROUP' AND entity_kind='object'
                                AND seq_no=(SELECT max(seq_no) FROM sessions)""")
        )
        for g in groups:
            gid = g["group_entity_id"]
            if [m["track_id"] for m in g["members"]] != g["member_track_ids"]:
                raise ValueError(f"Missing member data for {gid}")
            for member in g["members"]:
                tid = member["track_id"]
                t = by_id[tid]
                if (
                    tid in owners
                    or t["group_entity_id"] != gid
                    or t["matched_entity_id"] != member["entity_id"]
                    or (member["entity_id"], gid) not in links
                    or math.dist(member["position_m"], t["position_m"]) > 0.0001
                ):
                    raise ValueError(f"Duplicate or inconsistent member #{tid}")
                owners[tid] = gid
            for a, b, d in zip(g["members"], g["members"][1:], g.get("gaps_m", [])):
                if (
                    abs(math.dist(a["position_m"][:2], b["position_m"][:2]) - d)
                    > 0.00051
                ):
                    raise ValueError(f"Wrong measured gap for {gid}")
    counts["linked_members"] = len(owners)
    for layout in rows["groups"]:
        if len({owners[i] for i in layout["track_ids"]}) != 1:
            raise ValueError("Split physical row")
    return counts


def verify(input_dir: Path, reviewed_dir: Path) -> dict:
    """Compare each admitted source frame and its raw evidence with exactly one output."""

    def load(folder, file):
        return json.loads((folder / file).read_bytes())

    semantic = load(reviewed_dir, "semantic_audit.json")
    fusion = load(reviewed_dir, "instance_fusion.json")
    source = load(input_dir, "tracks.json") + load(input_dir, "tentative_tracks.json")
    staged = (reviewed_dir / "base_instances.json").is_file()
    outputs = load(reviewed_dir, "base_instances.json" if staged else "tracks.json")
    furniture = {row["track_id"]: row for row in fusion.get("furniture_instances", [])}
    if len(furniture) != len(fusion.get("furniture_instances", [])):
        raise ValueError("Duplicate furniture reconstruction audit entry")
    located = None
    poses = input_dir / "poses.ndjson"
    if furniture and poses.is_file():
        with poses.open() as lines:
            located = {
                r["frame_idx"]
                for r in map(json.loads, lines)
                if r["status"] == "localized"
            }
    decision = {row["track_id"]: row["action"] for row in semantic["rows"]}
    source_ids = {t["track_id"] for t in source}
    if (
        len(source_ids) != len(source)
        or len(decision) != len(semantic["rows"])
        or not decision.keys() <= source_ids
    ):
        raise ValueError("Duplicate or unknown source track")
    admitted = {tid for tid, action in decision.items() if action != "hold"}
    expected = {}
    for row in source:
        tid = row["track_id"]
        if tid not in admitted:
            continue
        for o in row["observations"]:
            key = (tid, o["frame_idx"])
            if key in expected:
                raise ValueError(f"Source observation is not unique: {key}")
            expected[key] = o
    counts = Counter(
        source_observations=len(expected),
        input_tracks=len(admitted),
        instances=len(outputs),
    )

    def consume(row, obs, kind):
        for o in obs:
            key = (o.get("source_track_id", row["track_id"]), o["frame_idx"])
            original = expected.pop(key, None)
            if original is None:
                raise ValueError(f"Duplicated or unknown observation: {key}")
            if any(
                field not in o or o[field] != value for field, value in original.items()
            ):
                raise ValueError(f"Modified source observation: {key}")
            counts[kind] += 1
            if kind in {"main", "alternate"}:
                counts["embedded_on_instances"] += len(o.get("parts", []))

    ids = set()
    for t in outputs:
        tid = t["track_id"]
        frames = [o["frame_idx"] for o in t["observations"]]
        if t.get("furniture_reconstructed"):
            item = furniture.pop(tid, None)
            views = t.get("instance_views", [])
            refined_frames = [v["frame_idx"] for v in views]
            if (
                not item
                or not frames
                or len(refined_frames) < 3
                or sorted(set(refined_frames)) != refined_frames
                or item["refined_frames"] != refined_frames
                or item["instance_type"] != t["instance_type"]
                or (located is not None and not set(refined_frames) <= located)
            ):
                raise ValueError(f"Invalid furniture view support: {tid}")
            best = max(views, key=lambda o: o["quality"])
            best_valid = (
                best["frame_idx"] == t["best_frame"]
                and best["box"] == t["best_box"]
                and best["quality"] == t["best_score"]
                and best.get("truncated", False) == t["best_truncated"]
                and t["first_frame"] == min(frames + refined_frames)
                and t["last_frame"] == max(frames + refined_frames)
            )
            for field in ("position_m", "dimensions_m"):
                if len(t[field]) != 3 or any(
                    abs(t[field][i] - median(v[field][i] for v in views)) > 0.000051
                    for i in range(3)
                ):
                    raise ValueError(f"Invalid furniture instance geometry: {tid}")
            counts["refined_furniture_views"] += len(views)
        else:
            best_valid = any(
                o["frame_idx"] == t["best_frame"] and o["box"] == t["best_box"]
                for o in t["observations"]
            )
        if (
            tid in ids
            or t.get("part_of_class")
            or frames != sorted(set(frames))
            or t["frames"] != frames
            or len(frames) != t["num_obs"]
            or not best_valid
        ):
            raise ValueError(f"Invalid final instance: {tid}")
        ids.add(tid)
        consume(t, t["observations"], "main")
        consume(t, t.get("duplicate_observations", []), "alternate")
        for part in t["parts"]:
            consume(part, part["observations"], "attached_part")
    if furniture:
        raise ValueError(f"Missing furniture instance: {min(furniture)}")
    for kind in ("unresolved_parts", "held_motion", "held_furniture"):
        for row in fusion.get(kind, []):
            consume(row, row["observations"], kind)
    for row in semantic.get("window_views", []):
        if row["track_id"] in admitted:
            consume(row, row["observations"], "window_views")
    if expected:
        raise ValueError(
            f"{len(expected)} missing source observations, starting with {next(iter(expected))}"
        )
    for key in ("input_tracks", "instances"):
        if counts[key] != fusion["summary"][key]:
            raise ValueError(f"Wrong fusion summary for {key}")
    if staged:
        counts.update(verify_members(reviewed_dir))
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--reviewed-dir", required=True, type=Path)
    print(json.dumps(verify(**vars(parser.parse_args())), indent=2))
