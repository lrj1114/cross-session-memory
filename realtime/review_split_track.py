#!/usr/bin/env python3
"""Project a reviewed fixed-object track split into a new append-only ledger.

The first segment keeps the original observation and tracker ID. Other
segments become reviewed observations of existing objects, with the source
track retained only in their audit trail. Never allocate a new object.
"""

import argparse
import json
import math
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from workspace_paths import PROJECT


def _project(db, sid, sample, camera):
    """Use measured camera depth and the replayed pose, ignoring old world coordinates."""
    f = sample["frame_idx"]
    row = db.execute(
        "SELECT pose FROM original.session_poses WHERE session_id=? AND frame_idx=? AND status='localized'",
        (sid, f),
    ).fetchone()
    if not row or not 0 < sample["depth_m"] < 65:
        raise ValueError(f"Missing pose or depth at frame {f}")
    pose = np.array(json.loads(row[0]))
    x, y, u, v = sample["box"]
    ray = np.linalg.solve(camera, [(x + u) / 2, (y + v) / 2, 1])
    xyz = pose[:3, 3] + (pose[:3, :3] @ ray) * sample["depth_m"]
    return xyz.round(4).tolist(), pose.tolist()


def _split(db, review):
    sid, tid, oid = review["session_id"], review["track_id"], review["obs_id"]
    row = db.execute(
        """SELECT * FROM original.entity_observations
           WHERE obs_id=? AND session_id=? AND observation_kind='seen' AND status_after='live'""",
        (oid, sid),
    ).fetchone()
    if not row:
        raise ValueError(f"Missing original observation {oid}")
    info = json.loads(row["evidence_json"])
    path = Path(row["source_frame_path"])
    segments = review["segments"]
    targets = [s["entity_id"] for s in segments]
    if (
        len(set(targets)) != len(segments)
        or len(targets) < 2
        or targets[0] != row["entity_id"]
        or info.get("track_id") != tid
        or path.name != f"{review['original_frame']:06d}.png"
        or json.loads(row["bbox_2d"]) != review["original_box"]
        or not review["reason"].strip()
    ):
        raise ValueError(f"Review does not match original track {oid}")
    tracks = json.loads((PROJECT / review["tracks"]).read_bytes())
    (track,) = [r for r in tracks if r["track_id"] == tid]
    samples = {o["frame_idx"]: o for o in track["observations"]}
    if (
        track["class_name"] != review["class_name"]
        or track["matched_entity_id"] != row["entity_id"]
        or track["best_frame"] != review["original_frame"]
        or track["best_box"] != review["original_box"]
        or sorted(samples) != info["frames_sampled"]
        or len(samples) != len(track["observations"])
        or [min(samples), max(samples)] != json.loads(row["valid_interval"])
    ):
        raise ValueError(f"Track file disagrees with {oid}")
    seq = db.execute(
        "SELECT seq_no FROM original.sessions WHERE session_id=?", (sid,)
    ).fetchone()[0]
    originals = {}
    for target in targets:
        entity = db.execute(
            """SELECT * FROM original.entities WHERE entity_id=? AND class_name=?
               AND mobility='immovable' AND status='live' AND entity_kind='object' AND first_seen_seq<?""",
            (target, review["class_name"], seq),
        ).fetchone()
        if (
            not entity
            or db.execute(
                "SELECT 1 FROM original.entity_observations WHERE session_id=? AND entity_id=? AND obs_id<>?",
                (sid, target, oid),
            ).fetchone()
        ):
            raise ValueError(f"Missing, ineligible or already observed target {target}")
        originals[target] = dict(entity)

    observations, assigned = [], []
    for segment in segments:
        target, frame, box = segment["entity_id"], segment["frame"], segment["box"]
        first, last = segment["interval"]
        frames = sorted(f for f in samples if first <= f <= last)
        if (
            frame not in frames
            or [frames[0], frames[-1]] != segment["interval"]
            or samples[frame]["box"] != box
        ):
            raise ValueError(f"Invalid reviewed interval or box at {frame}")
        assigned.extend(frames)
        image = path.with_name(f"{frame:06d}.png")
        x, y, u, v = box
        with Image.open(PROJECT / image) as im:
            if not (0 <= x < u <= im.width and 0 <= y < v <= im.height):
                raise ValueError(f"Box outside image at {frame}")
        for f in frames:
            xyz, pose = _project(db, sid, samples[f], info["camera_k"])
            # Require a unique existing anchor within two metres for every sampled frame.
            matches = [
                eid
                for eid, e in originals.items()
                if math.dist(xyz, json.loads(e["position_m"])) <= 2.0
            ]
            if matches != [target]:
                raise ValueError(f"Ambiguous or inconsistent position at {f}")
            if f == frame:
                position, camera_pose = xyz, pose
        primary = target == row["entity_id"]
        evidence = {
            "mode": "reviewed_frame",
            "track_id": tid if primary else None,
            "frames_sampled": frames,
            "camera_k": info["camera_k"],
            "camera_pose": camera_pose,
            "sources": info.get("sources", []),
            "position_review": {
                "original_position": json.loads(row["position_m"]),
                "original_observation": oid,
                "original_entity": row["entity_id"],
                "original_track_id": tid,
                "reason": review["reason"],
            },
        }
        observations.append(
            dict(
                dict(row),
                obs_id=oid if primary else f"review:{sid}:{frame:06d}:{target}",
                entity_id=target,
                source_frame_path=str(image),
                bbox_2d=json.dumps(box),
                valid_interval=json.dumps([first, last]),
                evidence_json=json.dumps(evidence, ensure_ascii=False),
                position_m=json.dumps(position),
                vlm_verdict=None,
                native_dsg_id=None,
            )
        )
    if assigned != sorted(samples):
        raise ValueError("Every original sample must be assigned exactly once in order")
    for obs in observations:
        ent = originals[obs["entity_id"]]
        if ent["last_seen_seq"] <= seq:
            ent.update(last_seen_seq=seq, position_m=obs["position_m"])
    return list(originals.values()), observations


def _insert(db, table, rows):
    fields = [r[1] for r in db.execute(f"PRAGMA table_info({table})")]
    db.executemany(
        f"INSERT INTO {table} VALUES (" + ",".join(":" + k for k in fields) + ")", rows
    )


def project(source: Path, out: Path, review: dict):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as work:
        temp = Path(work) / "ledger.sqlite3"
        with closing(sqlite3.connect(temp, uri=True)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys=ON")
            db.execute(
                "ATTACH DATABASE ? AS original",
                (source.resolve().as_uri() + "?mode=ro",),
            )
            db.execute("BEGIN")
            tables = {
                "sessions",
                "entities",
                "entity_observations",
                "events",
                "graph_edges",
                "session_poses",
                "online_map",
            }
            for kind, name, sql in db.execute(
                "SELECT type,name,sql FROM original.sqlite_master WHERE sql IS NOT NULL ORDER BY rowid"
            ):
                if kind == "table" and name not in tables:
                    raise ValueError(f"Unsupported ledger table {name}")
                db.execute(sql)
            entities, observations = _split(db, review)
            db.execute("INSERT INTO sessions SELECT * FROM original.sessions")
            marks = ",".join("?" for _ in entities)
            db.execute(
                f"INSERT INTO entities SELECT * FROM original.entities WHERE entity_id NOT IN ({marks})",
                [e["entity_id"] for e in entities],
            )
            _insert(db, "entities", entities)
            db.execute(
                "INSERT INTO entity_observations SELECT * FROM original.entity_observations WHERE obs_id<>?",
                (review["obs_id"],),
            )
            _insert(db, "entity_observations", observations)
            for table in ("events", "graph_edges", "session_poses"):
                db.execute(f"INSERT INTO {table} SELECT * FROM original.{table}")

            key = review["session_id"], str(review["track_id"])
            match = "session_id=? AND kind='track' AND item_id=?"
            db.execute(
                f"INSERT INTO online_map SELECT * FROM original.online_map WHERE NOT ({match})",
                key,
            )
            item = db.execute(
                f"SELECT * FROM original.online_map WHERE {match}", key
            ).fetchone()
            if item:
                payload = json.loads(item["payload"])
                if (
                    payload["matched_entity_id"] != observations[0]["entity_id"]
                    or payload["best_frame"] != review["original_frame"]
                    or payload["best_box"] != review["original_box"]
                ):
                    raise ValueError("Stale online track")
                segment = review["segments"][0]
                payload.update(
                    position_m=json.loads(observations[0]["position_m"]),
                    best_frame=segment["frame"],
                    best_box=segment["box"],
                    last_frame=segment["interval"][1],
                    num_obs=len(
                        json.loads(observations[0]["evidence_json"])["frames_sampled"]
                    ),
                    part_track_ids=[],
                )
                _insert(
                    db, "online_map", [dict(dict(item), payload=json.dumps(payload))]
                )
            if (
                db.execute("PRAGMA foreign_key_check").fetchone()
                or db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
            ):
                raise ValueError("Invalid output ledger")
        os.link(temp, out)  # Publish atomically, without replacing any existing file.
    return [o["obs_id"] for o in observations]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(project(args.source, args.out, json.loads(args.review.read_bytes())))
    )
