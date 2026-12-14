#!/usr/bin/env python3
"""Step 5a: End-to-end 10 FPS online relocalization + perception + change detection runner.

Writes ONLY into an isolated run directory under realtime/runs/<run_id>/ so the
reviewed master ledger is never modified.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from online_updater import OnlineMemoryUpdater, init_phase1_only_db
from perception_tracker import HybridPerceptionTracker
from relocalizer import OnlineRelocalizer
from slow_worker import AsyncSlowWorker
from workspace_paths import HERE, PROJECT


def load_frame(dataset_dir: Path, idx: int):
    rgb_path = dataset_dir / "rgb" / f"{idx:06d}.png"
    bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"missing RGB frame: {rgb_path}")
    return bgr, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), np.load(dataset_dir / "depth" / f"{idx:06d}.npy")


def iter_frames(dataset_dir: Path, start: int, end: int):
    """One-frame disk prefetch. No future images reach inference until their turn."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(load_frame, dataset_dir, start)
        for idx in range(start, end):
            frame = job.result()
            if idx + 1 < end:
                job = pool.submit(load_frame, dataset_dir, idx + 1)
            yield idx, frame


def run_pipeline(
    dataset_dir: Path,
    phase1_dir: Path,
    map_index_dir: Path,
    reviewed_db: Path,
    out_dir: Path,
    session_id: str | None = None,
    device_str: str = "cuda:0",
    gdino_interval: int = 0,
    reuse_poses: Path | None = None,
    enable_vlm: bool = True,
    max_vlm_calls: int = 60,
    start: int = 0,
    limit: int | None = None,
    cache_lost_detections: bool = False,
):
    session_id = session_id or dataset_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    cam = json.loads((dataset_dir / "camera_info.json").read_text())
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    w, h = int(cam["width"]), int(cam["height"])
    timestamps = json.loads((dataset_dir / "timestamps.json").read_text())
    end = len(timestamps) if limit is None else min(len(timestamps), start + limit)

    if not 0 <= start < end:
        raise ValueError("requested frame range is empty or outside the dataset")
    if reuse_poses is not None and not reuse_poses.is_file():
        raise FileNotFoundError(reuse_poses)

    if cache_lost_detections and gdino_interval:
        raise ValueError("lost detection cache is only available for per-frame YOLO")

    # 1. Load or initialize online relocalizer
    pre_poses: dict[int, dict] | None = None
    reloc = None
    if reuse_poses is not None and reuse_poses.is_file():
        pre_poses = {}
        with reuse_poses.open("r", encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                pre_poses[int(rec["frame_idx"])] = rec
        # A replay of a v4 log must not use recovered poses before the
        # relocalizer actually produced them. Older files lack recovery times.
        for idx, item in list(pre_poses.items()):
            recovered_at = item.get("recovered_at_frame")
            if recovered_at is not None:
                if recovered_at <= idx:
                    raise ValueError(f"invalid recovery time for frame {idx}")
                if start <= idx < recovered_at < end:
                    pre_poses[recovered_at].setdefault("backfilled", []).append(item)
                pre_poses[idx] = {
                    "status": "unlocalized",
                    "pose": None,
                    "frame_idx": idx,
                    "elapsed_ms": item["elapsed_ms"],
                    "method": "unlocalized",
                }
        print(f"[realtime] Loaded {len(pre_poses)} online relocalized poses from {reuse_poses}")
    else:
        reloc = OnlineRelocalizer(map_index_dir, device_str=device_str)

    # 2. Initialize isolated Phase-1-only SQLite copy
    db_path = out_dir / "memory.sqlite3"
    captured_at = datetime.fromtimestamp(float(timestamps[0]), timezone.utc).isoformat()
    con = init_phase1_only_db(reviewed_db, db_path, session_id=session_id, captured_at=captured_at)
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

    slow.start()
    poses_out_path = out_dir / "poses.ndjson"
    timings = []
    records = {}
    localized_frames = live_frames = backfilled = 0
    min_track_obs = 4 if gdino_interval == 0 else 2
    departure_candidates = []
    cached = {}

    t_wall0 = t_previous = time.perf_counter()
    with (out_dir / "poses_live.ndjson").open("w", encoding="utf-8") as pfh:
        for fidx, frame in iter_frames(dataset_dir, start, end):
            _bgr, rgb, depth = frame
            rec = pre_poses[fidx] if pre_poses is not None else reloc.localize_frame(fidx, rgb, depth)
            recovered = rec.pop("backfilled", [])
            records[fidx] = rec
            pfh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            reloc_ms = 0.0 if pre_poses is not None else float(rec["elapsed_ms"])
            perc_ms = upd_ms = 0.0
            if rec["status"] == "localized":
                live_frames += 1
            elif cache_lost_detections and len(cached) < 200:
                t_p = time.perf_counter()
                cached[fidx] = tracker.prepare_detections(*frame)
                perc_ms = (time.perf_counter() - t_p) * 1000.0
            for item in [*recovered, rec]:
                if item["status"] != "localized":
                    continue
                idx = int(item["frame_idx"])
                pose = np.asarray(item["pose"], dtype=np.float64)
                if idx != fidx:
                    if records[idx]["status"] == "localized" or idx >= fidx:
                        raise ValueError("invalid backfill")
                    item["elapsed_ms"] = records[idx]["elapsed_ms"]
                    records[idx] = item
                    backfilled += 1
                t_p = time.perf_counter()
                if idx in cached:
                    pres = tracker.track_prepared(idx, pose, cached.pop(idx))
                else:
                    images = frame if idx == fidx else load_frame(dataset_dir, idx)
                    pres = tracker.process_frame(idx, *images, pose)
                t_u = time.perf_counter()
                perc_ms += (t_u - t_p) * 1000.0
                localized_frames += 1
                with db_lock:
                    updater.query_poses[idx] = pose
                    for tr in tracker.ready_tracks(idx, min_obs=min_track_obs):
                        updater.update_from_track(tr, fidx)
                    if localized_frames % 10 == 0 and idx == fidx:
                        departure_candidates.extend(updater.active_frustum_check(idx, pose, depth, pres["obs"]))
                    if localized_frames % 50 == 0:
                        con.commit()
                upd_ms += (time.perf_counter() - t_u) * 1000.0

            if rec["status"] == "localized":
                cached.clear()
            now = time.perf_counter()
            timings.append(
                {
                    "frame_idx": fidx,
                    "status": rec["status"],
                    "reloc_ms": round(reloc_ms, 2),
                    "perc_ms": round(perc_ms, 2),
                    "upd_ms": round(upd_ms, 2),
                    "seq_total_ms": round(reloc_ms + perc_ms + upd_ms, 2),
                    "pipe_total_ms": round(max(reloc_ms, perc_ms + upd_ms), 2),
                    "wall_ms": round((now - t_previous) * 1000.0, 3),
                    "backfilled": len(recovered),
                }
            )
            t_previous = now
            done = len(timings)
            if done % 500 == 0 or fidx + 1 == end:
                wall_fps = done / max(1e-3, time.perf_counter() - t_wall0)
                print(
                    f"[realtime] {done}/{end - start} frames | loc={localized_frames} | "
                    f"tracks={len(tracker.tracks)} | vlm_ok={len(slow.confirmed_alerts)} | "
                    f"vlm_rej={len(slow.rejected_candidates)} | wall_fps={wall_fps:.1f}"
                )

    with db_lock:
        if hasattr(updater, "finalize_departures"):
            updater.finalize_departures()
        con.commit()
    wall_s = time.perf_counter() - t_wall0
    wall_times = np.asarray([t["wall_ms"] for t in timings])
    lost = {i for i, item in records.items() if item["status"] != "localized"}
    lost_frames = len(lost)
    lost_pollution = len(lost.intersection(i for tr in tracker.tracks.values() for i in tr.frames))
    with poses_out_path.open("w", encoding="utf-8") as fh:
        for item in records.values():
            fh.write(json.dumps(item, separators=(",", ":")) + "\n")
    runtime = {
        "frames": len(records),
        "session_id": session_id,
        "captured_at": captured_at,
        "cache_lost_detections": cache_lost_detections,
        "reused_poses": pre_poses is not None,
        "vlm_enabled": enable_vlm,
        "live_localized_frames": live_frames,
        "backfilled_frames": backfilled,
        "localized_frames": localized_frames,
        "lost_frames": lost_frames,
        "lost_pollution": lost_pollution,
        "wall_s": round(wall_s, 3),
        "wall_fps": round(len(records) / wall_s, 2),
        "wall_ms_p50": round(float(np.percentile(wall_times, 50)), 2),
        "wall_ms_p95": round(float(np.percentile(wall_times, 95)), 2),
        "wall_ms_max": round(float(wall_times.max()), 2),
        "over_100ms": int((wall_times > 100).sum()),
    }
    print("[realtime] Draining async SlowWorker queue...")
    slow.stop_and_drain(timeout_s=max(180., 30. * max_vlm_calls))
    for review in [*slow.confirmed_alerts, *slow.rejected_candidates]:
        track = tracker.tracks.get(review.get("track_id"))
        linked = review.get("new_entity_id") or review.get("continued_entity_id")
        if track is not None and linked:
            track.matched_entity_id = linked
    runtime["wall_with_drain_s"] = round(time.perf_counter() - t_wall0, 3)
    runtime["wall_with_drain_fps"] = round(len(records) / max(runtime["wall_with_drain_s"], .001), 2)
    (out_dir / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    with db_lock:
        con.commit()
    con.close()

    # Export online tracks for evaluation
    tracks_dump = []
    candidates = []
    for tr in tracker.tracks.values():
        if len(tr.frames) < 2:
            continue
        target = tracks_dump if tr.committed else candidates
        target.append(
            {
                "track_id": tr.track_id,
                "class_name": tr.cls,
                "original_class_name": updater.corrected_posts.get(tr.track_id, tr.cls),
                "mobility": tr.mobility,
                "num_obs": len(tr.frames),
                "first_frame": tr.first_frame,
                "last_frame": tr.last_frame,
                "best_frame": tr.best_frame,
                "best_box": tr.best_box,
                "frames": tr.frames,
                "best_truncated": tr.best_truncated,
                "best_score": round(tr.best_score, 5),
                "class_votes": {c: round(v, 5) for c, v in tr.class_votes.items()},
                "max_conf": round(tr.max_conf, 5),
                "mean_conf": round(tr.sum_conf / len(tr.frames), 5),
                "position_m": [round(float(x), 4) for x in tr.center],
                "dimensions_m": [round(float(x), 3) for x in tr.dimensions],
                "sources": sorted(tr.sources),
                "matched_entity_id": tr.matched_entity_id,
            }
        )

    (out_dir / "tentative_tracks.json").write_text(json.dumps(candidates, ensure_ascii=False), encoding="utf-8")
    (out_dir / "tracks.json").write_text(json.dumps(tracks_dump, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "timings.json").write_text(json.dumps(timings, separators=(",", ":")), encoding="utf-8")
    (out_dir / "alerts.json").write_text(
        json.dumps(
            {
                "tier1_alerts": updater.tier1_alerts,
                "departure_candidates": departure_candidates,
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
        f"[realtime] Finished! Stable tracks: {len(tracks_dump)}, "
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
    p.add_argument("--session-id", default=None)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--gdino-interval", type=int, default=0)
    p.add_argument(
        "--cache-lost-detections",
        action="store_true",
        help="Spread YOLO over lost frames, cache up to 200 frames of camera-space points",
    )
    p.add_argument("--reuse-poses", type=Path, default=None)
    p.add_argument("--no-vlm", action="store_true")
    p.add_argument("--max-vlm-calls", type=int, default=60)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    run_pipeline(
        dataset_dir=args.dataset,
        session_id=args.session_id,
        phase1_dir=args.phase1,
        map_index_dir=args.map_index,
        reviewed_db=args.reviewed_db,
        out_dir=args.out,
        device_str=args.device,
        gdino_interval=args.gdino_interval,
        reuse_poses=args.reuse_poses,
        cache_lost_detections=args.cache_lost_detections,
        enable_vlm=not args.no_vlm,
        max_vlm_calls=args.max_vlm_calls,
        start=args.start,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
