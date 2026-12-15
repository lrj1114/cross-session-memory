#!/usr/bin/env python3
"""Reconcile finalized online tracks in a new run. Never read query reference poses.

The original live timings stay separate from this optional post-pass. Do not
interpret its retrospective assignment or queue drain as streaming latency.
"""

from __future__ import annotations

import argparse
import json
import shutil
import threading
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from online_updater import OnlineMemoryUpdater, init_phase1_only_db
from perception_tracker import OnlineTrack, is_truncated
from slow_worker import AsyncSlowWorker
from workspace_paths import HERE, PROJECT


def restore_track(row: dict, width: int, height: int) -> OnlineTrack:
    return OnlineTrack(
        track_id=row["track_id"],
        cls=row["class_name"],
        mobility=row["mobility"],
        first_frame=row["first_frame"],
        last_frame=row["last_frame"],
        positions=[np.asarray(row["position_m"], dtype=float)],
        dims_list=[np.asarray(row["dimensions_m"], dtype=float)],
        frames=row.get("frames") or sorted({row["first_frame"], row["best_frame"], row["last_frame"]}),
        best_frame=row["best_frame"],
        best_box=row["best_box"],
        best_score=row.get("best_score", -1.0),
        best_truncated=row.get("best_truncated", is_truncated(row["best_box"], width, height)),
        sources=set(row.get("sources") or []),
    )


def replay(input_dir, out, dataset, phase1, reviewed_db, max_vlm_calls, no_vlm, consolidate=False):
    start = time.perf_counter()
    out, input_dir = out.resolve(), input_dir.resolve()
    tracks = json.loads((input_dir / "tracks.json").read_text())
    source_count = len(tracks)
    if consolidate:
        from perception_tracker import consolidate_tracks

        tracks = consolidate_tracks(tracks)
    alerts = json.loads((input_dir / "alerts.json").read_text())
    runtime = json.loads((input_dir / "runtime.json").read_text()) if (input_dir / "runtime.json").exists() else {}
    sid = runtime.get("session_id") or dataset.name
    timestamp = json.loads((dataset / "timestamps.json").read_text())[0]
    captured = datetime.fromtimestamp(float(timestamp), timezone.utc).isoformat()
    # A --session-id alias need not be the data directory name. Match the
    # actual acquisition timestamp when the live run recorded it.
    if runtime.get("captured_at") and datetime.fromisoformat(
        runtime["captured_at"].replace("Z", "+00:00")
    ) != datetime.fromisoformat(captured):
        raise ValueError(f"Capture timestamp mismatch for {sid} and dataset {dataset}")
    cam = json.loads((dataset / "camera_info.json").read_text())
    k = np.asarray(cam["intrinsics"], dtype=float)
    w, h = int(cam["width"]), int(cam["height"])
    restored = [restore_track(t, w, h) for t in tracks]
    if len({tr.track_id for tr in restored}) != len(tracks):
        raise ValueError("Duplicate track id")
    # Fail closed on a wrong directory or an accidental overwrite of a baseline.
    out.mkdir(parents=True, exist_ok=False)
    for name in [
        "poses.ndjson", "timings.json", "poses_live.ndjson", "runtime.json",
        "tentative_tracks.json", "trim.json",
    ]:
        if (input_dir / name).is_file():
            shutil.copy2(input_dir / name, out / name)

    con = init_phase1_only_db(reviewed_db, out / "memory.sqlite3", sid, captured)
    lock = threading.Lock()
    slow = AsyncSlowWorker(con, lock, sid, out, enable_vlm=not no_vlm, max_vlm_calls=max_vlm_calls)
    updater = OnlineMemoryUpdater(con, sid, dataset, phase1, k, w, h, slow)
    with (input_dir / "poses.ndjson").open() as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["status"] == "localized":
                updater.query_poses[rec["frame_idx"]] = np.asarray(rec["pose"], dtype=float)
    if any(frame not in updater.query_poses for tr in restored for frame in tr.frames):
        raise ValueError("Track contains observations without localization")

    # Live correction can have been made before the final best crop was
    # available. Preserve that decision and its original vote in the replay.
    for row in tracks:
        original = row.get("original_class_name", row["class_name"])
        if original != row["class_name"] and row["class_name"] == "temporary_sign":
            updater.corrected_posts[row["track_id"]] = original
    updater.assign_tracks(restored)
    actions = Counter()
    for t, tr in sorted(zip(tracks, restored), key=lambda pair: pair[1].last_frame):
        res = updater.update_from_track(tr, tr.last_frame)
        actions[res["action"]] += 1
        t["association"] = res
        t["matched_entity_id"] = tr.matched_entity_id
        if tr.track_id in updater.corrected_posts:
            t["original_class_name"] = updater.corrected_posts[tr.track_id]
            t["class_name"], t["mobility"] = tr.cls, tr.mobility
            t["class_correction"] = "reflective_red_white_post"

    # Live probes have full per-frame detections, including intermittent tracks.
    # A v3 archive does not contain these probes. Do not invent departures.
    departures = alerts.get("departure_candidates", [])
    for cand in departures:
        eid = cand["entity_id"]
        if eid not in updater.entities or eid in updater.seen_entities:
            continue
        ent = updater.entities[eid]
        if any(
            np.linalg.norm(t.center[:2] - ent["pos"][:2]) < 3.5 for t in restored if t.cls == ent["class_name"]
        ):
            continue
        slow.put({**cand, "enqueued_at": time.perf_counter()})
    con.commit()
    prepared = time.perf_counter()
    print(f"[replay] tracks={len(tracks)} actions={dict(actions)} candidates={len(slow.all_candidates)}")
    slow.start()
    slow.stop_and_drain(timeout_s=max(180.0, 30.0 * max_vlm_calls))
    if len(slow.all_candidates) != len(slow.confirmed_alerts) + len(slow.rejected_candidates):
        raise RuntimeError("VLM queue did not drain, refusing to publish a partial run")
    fk = con.execute("PRAGMA foreign_key_check").fetchall()
    if fk:
        raise RuntimeError("Broken ledger references")
    by_tid = {t["track_id"]: t for t in tracks}
    for row in con.execute(
        """SELECT entity_id,json_extract(evidence_json, '$.track_id') AS tid FROM entity_observations
           WHERE session_id=? AND observation_kind='seen'""",
        (sid,),
    ):
        if row["tid"] in by_tid:
            by_tid[row["tid"]]["matched_entity_id"] = row["entity_id"]
    con.close()
    results = {
        "tier1_alerts": updater.tier1_alerts,
        "tier2_confirmed": slow.confirmed_alerts,
        "rejected_or_pending": slow.rejected_candidates,
        "departure_candidates": departures,
        "vlm_calls": slow.vlm_calls,
        "vlm_latencies_s": [round(x, 3) for x in slow.vlm_latencies_s],
        "lost_frames": alerts["lost_frames"],
        "lost_pollution": alerts["lost_pollution"],
        "mode": "finalized_track_replay",
    }
    report = {
        "source": str(input_dir),
        "mode": "finalized_track_replay",
        "tracks": len(tracks),
        "source_tracks": source_count,
        "consolidate": consolidate,
        "actions": dict(actions),
        "post_corrections": updater.corrected_posts,
        "departure_probes_available": "departure_candidates" in alerts,
        "departure_probes": len(departures),
        "candidate_count": len(slow.all_candidates),
        "vlm_enabled": not no_vlm,
        "vlm_calls": slow.vlm_calls,
        "confirmed": len(slow.confirmed_alerts),
        "pending_or_rejected": len(slow.rejected_candidates),
        "preparation_s": round(prepared - start, 3),
        "review_queue_s": round(time.perf_counter() - prepared, 3),
    }
    for name, data in [("tracks", tracks), ("alerts", results), ("replay", report)]:
        (out / f"{name}.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path, help="Must be a new directory")
    p.add_argument(
        "--dataset", type=Path, default=PROJECT / "daaam-runtime/multi-session-20261031/datasets/20260827_151638"
    )
    p.add_argument("--phase1", type=Path, default=PROJECT / "new-system/261130/dataset-1280x720")
    p.add_argument("--reviewed-db", type=Path, default=HERE / "backup/master_memory-reviewed.sqlite3")
    p.add_argument("--max-vlm-calls", type=int, default=80)
    p.add_argument("--no-vlm", action="store_true")
    p.add_argument("--consolidate", action="store_true", help="Merge compatible non-overlapping track fragments")
    replay(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
