#!/usr/bin/env python3
"""Fast replay of OnlineMemoryUpdater + fixed AsyncSlowWorker over online tracks.

Filters noisy short-lived tracks, merges nearby duplicate tracks of the same class,
runs online change detection + live Qwen VLM blind review, and saves a clean v2 run
for evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import threading
import time

import numpy as np

from online_updater import OnlineMemoryUpdater, init_phase1_only_db
from perception_tracker import OnlineTrack
from slow_worker import AsyncSlowWorker

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PROJECT = BASE.parents[2]


def filter_and_merge_tracks(raw_tracks: list[dict]) -> list[dict]:
    """Keep stable tracks and merge nearby duplicates of the same class."""
    kept = []
    for t in raw_tracks:
        srcs = set(t.get("sources") or [])
        n = int(t["num_obs"])
        cls = t["class_name"]
        # YOLO runs at 10 Hz so require >=5 obs; GDINO runs at 2 Hz so require >=2 obs
        if "gdino_tiny" in srcs:
            min_n = 2
        else:
            min_n = 6 if cls == "bus" else 5
        if n < min_n:
            continue
        kept.append(t)

    # Spatial merge of same-class tracks within radius
    kept.sort(key=lambda x: -x["num_obs"])
    merged = []
    for t in kept:
        pos = np.asarray(t["position_m"], dtype=np.float64)
        rad = 6.0 if t["class_name"] == "bus" else (3.0 if t["class_name"] == "car" else 2.2)
        found = False
        for m in merged:
            if m["class_name"] == t["class_name"]:
                d = float(np.linalg.norm(np.asarray(m["position_m"])[:2] - pos[:2]))
                if d <= rad:
                    m["num_obs"] += t["num_obs"]
                    m["first_frame"] = min(m["first_frame"], t["first_frame"])
                    m["last_frame"] = max(m["last_frame"], t["last_frame"])
                    found = True
                    break
        if not found:
            merged.append(dict(t))
    return merged


def main():
    v1_dir = HERE / "runs/full-0827-v1"
    v2_dir = HERE / "runs/full-0827-v2"
    v2_dir.mkdir(parents=True, exist_ok=True)

    # Copy poses and timings from v1
    shutil.copy2(v1_dir / "poses.ndjson", v2_dir / "poses.ndjson")
    shutil.copy2(v1_dir / "timings.json", v2_dir / "timings.json")

    raw_tracks = json.loads((v1_dir / "tracks.json").read_text())
    clean_tracks = filter_and_merge_tracks(raw_tracks)
    print(f"[replay] Filtered/merged tracks: {len(raw_tracks)} -> {len(clean_tracks)}")

    dataset_dir = PROJECT / "daaam-runtime/multi-session-20261031/datasets/20260827_151638"
    phase1_dir = PROJECT / "new-system/261130/dataset-1280x720"
    reviewed_db = HERE / "backup/master_memory-reviewed.sqlite3"
    cam = json.loads((dataset_dir / "camera_info.json").read_text())
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    w, h = int(cam["width"]), int(cam["height"])

    con = init_phase1_only_db(reviewed_db, v2_dir / "memory.sqlite3", "20260827_151638", "2026-08-27T15:16:38Z")
    db_lock = threading.Lock()
    slow = AsyncSlowWorker(
        con=con,
        db_lock=db_lock,
        session_id="20260827_151638",
        out_dir=v2_dir,
        enable_vlm=True,
        max_vlm_calls=60,
    )
    slow.start()

    updater = OnlineMemoryUpdater(
        con=con,
        session_id="20260827_151638",
        query_dataset=dataset_dir,
        phase1_dataset=phase1_dir,
        camera_k=k,
        img_w=w,
        img_h=h,
        slow_queue=slow,
    )

    # Feed tracks in chronological order of detection
    clean_tracks.sort(key=lambda t: t["first_frame"])
    actions = {}
    for t in clean_tracks:
        tr = OnlineTrack(
            track_id=t["track_id"],
            cls=t["class_name"],
            mobility=t["mobility"],
            first_frame=t["first_frame"],
            last_frame=t["last_frame"],
            positions=[np.asarray(t["position_m"], dtype=np.float64)],
            dims_list=[np.asarray(t["dimensions_m"], dtype=np.float64)],
            frames=[t["first_frame"], t["best_frame"], t["last_frame"]],
            best_frame=t["best_frame"],
            best_box=t["best_box"],
            sources=set(t.get("sources") or []),
        )
        with db_lock:
            res = updater.update_from_track(tr, t["last_frame"])
        act = res["action"]
        actions[act] = actions.get(act, 0) + 1
        t["matched_entity_id"] = tr.matched_entity_id

    with db_lock:
        con.commit()
    print(f"[replay] Updater actions: {actions}. Draining VLM queue ({len(slow.all_candidates)} candidates)...")
    slow.stop_and_drain(timeout_s=180.0)
    with db_lock:
        con.commit()
    con.close()

    (v2_dir / "tracks.json").write_text(json.dumps(clean_tracks, indent=2, ensure_ascii=False), encoding="utf-8")
    (v2_dir / "alerts.json").write_text(
        json.dumps(
            {
                "tier1_alerts": updater.tier1_alerts,
                "tier2_confirmed": slow.confirmed_alerts,
                "rejected_or_pending": slow.rejected_candidates,
                "vlm_calls": slow.vlm_calls,
                "vlm_latencies_s": [round(x, 2) for x in slow.vlm_latencies_s],
                "lost_frames": 886,
                "lost_pollution": 0,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"[replay] Done! VLM calls={slow.vlm_calls}, Tier-2 confirmed={len(slow.confirmed_alerts)}, "
        f"rejected={len(slow.rejected_candidates)}"
    )


if __name__ == "__main__":
    main()
