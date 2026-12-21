"""Persist accepted map extensions separately from revisable person/vehicle episodes."""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import closing
from hashlib import sha256
from pathlib import Path


def _json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def save_session_poses(
    con: sqlite3.Connection,
    session_id: str,
    poses,
    timestamps,
    dataset: Path,
    *,
    observation_source="online",
    map_revision=None,
    parent_revision=None,
    map_index_dir=None,
    poses_path=None,
) -> dict:
    """Save a complete final trajectory without changing the coordinate system of historical observations."""
    data = con.execute("SELECT metadata_json FROM sessions WHERE session_id=?", (session_id,)).fetchone()
    if not data or not len(timestamps):
        raise ValueError(f"Missing session or timestamps for {session_id}")
    metadata = json.loads(data[0])
    if "localization_replay" in metadata:
        raise ValueError(f"Trajectory already exists for {session_id}")
    rows = []
    localized = 0
    previous = -math.inf
    for idx, (rec, t) in enumerate(zip(poses, timestamps, strict=True)):
        mat = rec["pose"]
        if rec["frame_idx"] != idx or not math.isfinite(t) or t <= previous:
            raise ValueError(f"Out-of-order trajectory for {session_id} frame {idx}")
        previous = t
        if mat is not None:
            if (
                len(mat) != 4
                or any(len(axis) != 4 or not all(math.isfinite(v) for v in axis) for axis in mat)
                or list(mat[3]) != [0, 0, 0, 1]
            ):
                raise ValueError(f"Invalid pose for {session_id} frame {idx}")
            localized += 1
        if (rec["status"] == "localized") != (mat is not None):
            raise ValueError(f"Pose/status mismatch for {session_id} frame {idx}")
        rows.append(
            (
                session_id,
                idx,
                float(t),
                rec["status"],
                rec.get("method"),
                None if mat is None else _json(mat),
            )
        )
    replay = {
        "dataset": str(Path(dataset).resolve()),
        "frames": len(rows),
        "localized": localized,
        "observation_source": observation_source,
        "map_revision": map_revision,
        "parent_revision": parent_revision,
    }
    if map_index_dir is not None:
        replay["map_index_dir"] = str(Path(map_index_dir).resolve())
    if poses_path is not None:
        path = Path(poses_path).resolve()
        replay.update(poses_path=str(path), poses_sha256=sha256(path.read_bytes()).hexdigest())
    con.executemany("INSERT INTO session_poses VALUES (?,?,?,?,?,?)", rows)
    metadata["localization_replay"] = replay
    con.execute(
        "UPDATE sessions SET metadata_json=? WHERE session_id=?",
        (_json(metadata), session_id),
    )
    return replay


def save_area_events(con: sqlite3.Connection, session_id: str, events: list[dict]) -> int:
    """Insert immutable area events in the caller's transaction. Same-payload retries are safe."""
    ids = set()
    inserted = 0
    for event in events:
        key = event["event_id"]
        meta = event["metadata"]
        frames = [meta["frame_start"], meta["frame_end"], meta["confirmed_at_frame"]]
        pos = event["position_m"]
        refs = event["evidence_paths"]
        if (
            event["event_type"] != "new_area"
            or event["session_id"] != session_id
            or not key.startswith(f"new_area:{session_id}:")
            or key in ids
            or meta.get("status") not in ("confirmed", "revisit")
            or not meta.get("area_id")
            or not meta.get("map_revision")
            or any(type(n) is not int for n in frames)
            or not 0 <= frames[0] <= frames[1] <= frames[2]
            or type(meta.get("frame_idx")) is not int
            or not frames[0] <= meta["frame_idx"] <= frames[1]
            or len(pos) != 3
            or not all(math.isfinite(x) for x in pos)
            or not math.isfinite(event["event_time_s"])
            or not isinstance(refs, list)
            or not refs
            or not all(isinstance(p, str) and p for p in refs)
        ):
            raise ValueError(f"Invalid area event {key}")
        ids.add(key)
        values = (
            key,
            session_id,
            "new_area",
            _json(pos),
            event["summary_zh"],
            _json(refs),
            event.get("confidence"),
            event["human_review"],
            event["event_time_s"],
            _json(meta),
        )
        cursor = con.execute(
            """INSERT INTO events(event_id,session_id,event_type,position_m,summary_zh,evidence_paths,
                                  confidence,human_review,event_time_s,details_json)
               VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(event_id) DO NOTHING""",
            values,
        )
        if cursor.rowcount:
            inserted += 1
            continue
        saved = con.execute(
            """SELECT event_id,session_id,event_type,position_m,summary_zh,evidence_paths,
                      confidence,human_review,event_time_s,details_json FROM events WHERE event_id=?""",
            (key,),
        ).fetchone()
        # Human review may have advanced since the event was written.
        if tuple(saved[:7]) + tuple(saved[8:]) != values[:7] + values[8:]:
            raise ValueError(f"Conflicting area event {key}")
    return inserted


def persist_area_events(db_path: Path, session_id: str, events: list[dict]) -> int:
    """Append after the live updater has committed the current session."""
    with (
        closing(sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=rw", uri=True)) as con,
        con,
    ):
        con.execute("PRAGMA foreign_keys=ON")
        return save_area_events(con, session_id, events)
