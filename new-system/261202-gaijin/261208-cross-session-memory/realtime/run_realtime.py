#!/usr/bin/env python3
"""Step 5a: End-to-end 10 FPS online relocalization + perception + change detection runner.

Writes ONLY into an isolated run directory under realtime/runs/<run_id>/ so the
reviewed master ledger is never modified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from online_updater import OnlineMemoryUpdater, init_phase1_only_db
from perception_tracker import HybridPerceptionTracker
from relocalizer import OnlineRelocalizer
from slow_worker import AsyncSlowWorker

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PROJECT = BASE.parents[2]


def run_pipeline(
    dataset_dir: Path,
    phase1_dir: Path,
    map_index_dir: Path,
    reviewed_db: Path,
    out_dir: Path,
    session_id: str = "20260827_151638",
    device_str: str = "cuda:0",
    gdino_interval: int = 5,
    reuse_poses: Path | None = None,
    enable_vlm: bool = True,
    max_vlm_calls: int = 40,
    start: int = 0,
    limit: int | None = None,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    cam = json.loads((dataset_dir / "camera_info.json").read_text())
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    w, h = int(cam["width"]), int(cam["height"])
    timestamps = json.loads((dataset_dir / "timestamps.json").read_text())
    end = len(timestamps) if limit is None else min(len(timestamps), start + limit)

    # 1. Load or initialize online relocalizer
    pre_poses: dict[int, dict] | None = None
    reloc = None
    if reuse_poses is not None and reuse_poses.is_file():
        pre_poses = {}
        with reuse_poses.open("r", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                pre_poses[int(rec["frame_idx"])] = rec
        print(f"[realtime] Loaded {len(pre_poses)} online relocalized poses from {reuse_poses}")
    else:
        reloc = OnlineRelocalizer(map_index_dir, device_str=device_str)

    # 2. Initialize isolated Phase-1-only SQLite copy
    db_path = out_dir / "memory.sqlite3"
    con = init_phase1_only_db(reviewed_db, db_path, session_id=session_id, captured_at="2026-08-27T15:16:38Z")
    db_lock = threading.Lock()

    # 3. Start async SlowWorker (VLM + Chinese archiving + Tier-2 alerts)
    slow = AsyncSlowWorker(
        con=con,
        db_lock=db_lock,
        session_id=session_id,
        out_dir=out_dir,
        enable_vlm=enable_vlm,
        max_vlm_calls=max_vlm_calls,
    )
    slow.start()

    # 4. Initialize Mid-channel perception + online updater
    tracker = HybridPerceptionTracker(
        camera_k=k, img_w=w, img_h=h, device_str=device_str, gdino_interval=gdino_interval
    )
    updater = OnlineMemoryUpdater(
        con=con,
        session_id=session_id,
        query_dataset=dataset_dir,
        phase1_dataset=phase1_dir,
        camera_k=k,
        img_w=w,
        img_h=h,
        slow_queue=slow,
    )

    poses_out_path = out_dir / "poses.ndjson"
    timings = []
    localized_frames = 0
    lost_frames = 0
    lost_pollution = 0

    t_wall0 = time.perf_counter()
    with poses_out_path.open("w", encoding="utf-8") as pfh:
        for fidx in range(start, end):
            bgr = cv2.imread(str(dataset_dir / "rgb" / f"{fidx:06d}.png"), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            depth = np.load(dataset_dir / "depth" / f"{fidx:06d}.npy")

            # Fast channel: online relocalization
            if pre_poses is not None:
                rec = pre_poses[fidx]
            else:
                rec = reloc.localize_frame(fidx, rgb, depth)
            pfh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            reloc_ms = float(rec["elapsed_ms"])

            perc_ms = 0.0
            upd_ms = 0.0
            if rec["status"] == "localized":
                localized_frames += 1
                pose = np.asarray(rec["pose"], dtype=np.float64)

                # Mid channel: hybrid perception + 3D AABB tracking
                pres = tracker.process_frame(fidx, bgr, rgb, depth, pose)
                perc_ms = float(pres["elapsed_ms"])

                # Mid channel: online incremental SQLite update + active frustum check
                t_u0 = time.perf_counter()
                with db_lock:
                    for tr in tracker.ready_tracks(fidx, min_obs=2):
                        updater.update_from_track(tr, fidx)
                    if localized_frames % 10 == 0:
                        updater.active_frustum_check(fidx, pose, depth, pres["obs"])
                    if localized_frames % 50 == 0:
                        con.commit()
                upd_ms = (time.perf_counter() - t_u0) * 1000.0
            else:
                lost_frames += 1

            timings.append(
                {
                    "frame_idx": fidx,
                    "status": rec["status"],
                    "reloc_ms": round(reloc_ms, 2),
                    "perc_ms": round(perc_ms, 2),
                    "upd_ms": round(upd_ms, 2),
                    "seq_total_ms": round(reloc_ms + perc_ms + upd_ms, 2),
                    "pipe_total_ms": round(max(reloc_ms, perc_ms + upd_ms), 2),
                }
            )

            done = len(timings)
            if done % 500 == 0 or fidx + 1 == end:
                wall_fps = done / max(1e-3, time.perf_counter() - t_wall0)
                print(
                    f"[realtime] {done}/{end - start} frames | loc={localized_frames} | "
                    f"tracks={len(tracker.tracks)} | vlm_ok={len(slow.confirmed_alerts)} | "
                    f"vlm_rej={len(slow.rejected_candidates)} | wall_fps={wall_fps:.1f}"
                )

    with db_lock:
        con.commit()
    print("[realtime] Draining async SlowWorker queue...")
    slow.stop_and_drain(timeout_s=180.0)
    with db_lock:
        con.commit()
    con.close()

    # Export online tracks for evaluation
    tracks_dump = []
    for tr in tracker.tracks.values():
        if len(tr.frames) < 2:
            continue
        tracks_dump.append(
            {
                "track_id": tr.track_id,
                "class_name": tr.cls,
                "mobility": tr.mobility,
                "num_obs": len(tr.frames),
                "first_frame": tr.first_frame,
                "last_frame": tr.last_frame,
                "best_frame": tr.best_frame,
                "best_box": tr.best_box,
                "position_m": [round(float(x), 4) for x in tr.center],
                "dimensions_m": [round(float(x), 3) for x in tr.dimensions],
                "sources": sorted(tr.sources),
                "matched_entity_id": tr.matched_entity_id,
            }
        )

    (out_dir / "tracks.json").write_text(json.dumps(tracks_dump, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "timings.json").write_text(json.dumps(timings, separators=(",", ":")), encoding="utf-8")
    (out_dir / "alerts.json").write_text(
        json.dumps(
            {
                "tier1_alerts": updater.tier1_alerts,
                "tier2_confirmed": slow.confirmed_alerts,
                "rejected_or_pending": slow.rejected_candidates,
                "vlm_calls": slow.vlm_calls,
                "vlm_latencies_s": [round(x, 2) for x in slow.vlm_latencies_s],
                "lost_frames": lost_frames,
                "lost_pollution": lost_pollution,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        f"[realtime] Finished! Tracks(>=2 obs): {len(tracks_dump)}, "
        f"Tier-1 alerts: {len(updater.tier1_alerts)}, Tier-2 confirmed: {len(slow.confirmed_alerts)}"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT / "daaam-runtime/multi-session-20261031/datasets/20260827_151638",
    )
    p.add_argument("--phase1", type=Path, default=PROJECT / "new-system/261130/dataset-1280x720")
    p.add_argument("--map-index", type=Path, default=HERE / "map_index")
    p.add_argument("--reviewed-db", type=Path, default=HERE / "backup/master_memory-reviewed.sqlite3")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gdino-interval", type=int, default=5)
    p.add_argument("--reuse-poses", type=Path, default=None)
    p.add_argument("--no-vlm", action="store_true")
    p.add_argument("--max-vlm-calls", type=int, default=40)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    run_pipeline(
        dataset_dir=args.dataset,
        phase1_dir=args.phase1,
        map_index_dir=args.map_index,
        reviewed_db=args.reviewed_db,
        out_dir=args.out,
        device_str=args.device,
        gdino_interval=args.gdino_interval,
        reuse_poses=args.reuse_poses,
        enable_vlm=not args.no_vlm,
        max_vlm_calls=args.max_vlm_calls,
        start=args.start,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
