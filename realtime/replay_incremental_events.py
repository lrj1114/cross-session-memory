"""Rebuild activity and vehicle evidence in a separate copy of a completed patrol.

The static map, streaming poses, person detections, VLM windows and original
timing logs are retained. Reuse a vehicle detector log only from this recording.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

from activity.common import read_json, rgb_path
from activity_episodes import merge_activity_events
from evaluate_realtime import evaluate_incremental
from incremental_map import sync_events, write_atomic
from online_updater import LEDGER_SCHEMA
from online_vehicles import VehicleWorker
from rgbd_io import load_color
from vehicle_passages import VEHICLE_EVENTS
from workspace_paths import PROJECT


def scan(sid, live, dataset, detections, device):
    cam = read_json(dataset / "camera_info.json")
    times = read_json(live / "timestamps.json")
    if times != read_json(dataset / "timestamps.json"):
        raise ValueError("Capture timestamps differ")
    with (
        (live / "poses_live.ndjson").open() as poses,
        VehicleWorker(
            sid,
            dataset,
            np.asarray(cam["intrinsics"]),
            cam["width"],
            cam["height"],
            device,
            live / "activity",
            detector=(lambda boxes: boxes) if detections else None,
        ) as worker,
    ):

        def inputs():
            if detections:
                with detections.open() as f:
                    for line in f:
                        row = json.loads(line)
                        if row.get("session_id", sid) != sid:
                            raise ValueError("Vehicle recording mismatch")
                        yield row["frame_index"], row["vehicles"]
            else:
                for i in range(len(times)):
                    yield i, load_color(rgb_path(dataset, i))[0]

        for i, (ts, line, (frame, value)) in enumerate(
            zip(times, poses, inputs(), strict=True)
        ):
            pose = json.loads(line)
            if not i == frame == pose["frame_idx"]:
                raise ValueError(f"Out of order at frame {i}")
            worker.submit(i, ts, pose["pose"], value)
    return worker


def update_ledger(path, sid, old, new, current):
    with closing(sqlite3.connect(path)) as db:
        schema = db.execute(
            "SELECT sql FROM sqlite_master WHERE name='events'"
        ).fetchone()[0]
        if "vehicle_sighting" not in schema:
            # Only migrate the private copy. The source ledger stays read-only.
            db.executescript(
                "BEGIN; ALTER TABLE events RENAME TO prior_events; DROP INDEX events_timeline;\n"
                + LEDGER_SCHEMA.read_text()
                + "\nINSERT INTO events SELECT * FROM prior_events; DROP TABLE prior_events; COMMIT;"
            )
        db.execute("PRAGMA foreign_keys=ON")
        with db:
            updated = sync_events(
                db, sid, {e["event_id"]: e for e in old}, new, current
            )
            saved = {
                key: json.loads(value)
                for key, value in db.execute(
                    "SELECT event_id,details_json FROM events WHERE session_id=? "
                    "AND event_type NOT IN ('object_change','new_area')",
                    (sid,),
                )
            }
            if (
                saved != {k: e["metadata"] for k, e in updated.items()}
                or db.execute("PRAGMA foreign_key_check").fetchone()
                or db.execute("PRAGMA integrity_check").fetchone()[0] != "ok"
            ):
                raise RuntimeError("Ledger differs from published activity")


def replay(source, out, detections, device):
    source, out = source.resolve(), out.resolve()
    if out.is_relative_to(source) or (out.exists() and any(out.iterdir())):
        raise ValueError("Use a separate empty output directory")
    original, live = source / "live", out / "live"
    state = read_json(original / "live_map.json")
    sid = state["session_id"]
    activity = read_json(original / "activity/events.json")
    if (
        state["stage"] != "finished"
        or activity["events"] != state["events"]
        or activity["session_id"] != sid
        or activity["source"] != "online"
    ):
        raise ValueError("Inconsistent source run")
    dataset = (PROJECT / activity["dataset"]).resolve(strict=True)
    windows = original / "activity/person-windows.json"
    raw = read_json(windows)["events"] if windows.exists() else state["events"]
    if any(
        e["session_id"] != sid
        or e["event_type"] in VEHICLE_EVENTS
        or e["metadata"].get("episode_kind")
        for e in raw
    ):
        raise ValueError("Need original person observations")
    shutil.copytree(
        original,
        live,
        ignore=shutil.ignore_patterns("showcase-assets", "memory.sqlite3*"),
    )
    with (
        closing(
            sqlite3.connect(
                (original / "memory.sqlite3").as_uri() + "?mode=ro", uri=True
            )
        ) as src,
        closing(sqlite3.connect(live / "memory.sqlite3")) as dst,
    ):
        src.backup(dst)
    if (source / "input").exists():
        (out / "input").symlink_to((source / "input").resolve())
    for name in (
        "frame_metrics.csv",
        "gpu.csv",
        "performance.json",
        "metrics.json",
        "optimization.json",
        "node_audit.json",
        "original_evidence_audit.json",
        "audit.json",
    ):
        if (source / name).is_file():
            shutil.copy2(source / name, out / name)

    worker = scan(sid, live, dataset, detections, device)
    with (live / "activity/humans-detected.jsonl").open() as f:
        people = {row["frame_index"]: row["humans"] for row in map(json.loads, f)}
    excluded = []
    episodes = merge_activity_events(
        raw, people, vehicles=worker.detections, excluded=excluded
    )
    events = sorted(episodes + worker.events, key=lambda e: e["event_time_s"])
    update_ledger(live / "memory.sqlite3", sid, state["events"], events, state["frame"])
    state.update(events=events, event_replay=True)
    state["stats"].update(
        raw_person_events=len(raw),
        person_events=len(episodes),
        vehicle_events=len(worker.events),
    )
    activity.update(
        events=events,
        event_replay=True,
        counts=dict(Counter(e["event_type"] for e in events)),
    )
    write_atomic(
        live / "activity/person-windows.json",
        {"session_id": sid, "events": raw, "excluded": excluded},
    )
    write_atomic(live / "activity/events.json", activity)
    write_atomic(live / "live_map.json", state)
    audit = {
        "session_id": sid,
        "source": str(source),
        "original_performance": True,
        "cached_detections": str(detections.resolve()) if detections else None,
        "detector": worker.stats,
        "original_activities": len(raw),
        "excluded": excluded,
        "episodes": dict(
            Counter(e["metadata"].get("episode_kind", "individual") for e in episodes)
        ),
        "vehicles": [
            {
                "start": e["metadata"]["frame_start"],
                "end": e["metadata"]["frame_end"],
                "tag": e["metadata"]["activity_tag"],
            }
            for e in worker.events
        ],
        "verified": evaluate_incremental(live),
    }
    write_atomic(out / "event_replay.json", audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--detections", type=Path)
    parser.add_argument("--device", default="cuda:0")
    replay(**vars(parser.parse_args()))
