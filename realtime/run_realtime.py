#!/usr/bin/env python3
"""Step 5a: End-to-end 10 FPS online relocalization + perception + change detection runner.

Writes ONLY into an isolated run directory under realtime/runs/<run_id>/ so the
reviewed master ledger is never modified.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from activity_people import write_person_frame
from live_geometry import LiveGeometry
from online_updater import OnlineMemoryUpdater, init_memory_db
from perception_tracker import HybridPerceptionTracker
from relocalizer import OnlineRelocalizer
from slow_worker import AsyncSlowWorker
from workspace_paths import HERE, PROJECT, history_ledger


def load_frame(dataset_dir: Path, idx: int):
    rgb_path = dataset_dir / "rgb" / f"{idx:06d}.png"
    bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"missing RGB frame: {rgb_path}")
    return (
        bgr,
        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
        np.load(dataset_dir / "depth" / f"{idx:06d}.npy"),
    )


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
    collect_activity: bool = False,
    semantic_gate: bool = True,
    prior_seq: int = 1,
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
        print(
            f"[realtime] Loaded {len(pre_poses)} online relocalized poses from {reuse_poses}"
        )
    else:
        reloc = OnlineRelocalizer(
            map_index_dir, device_str=device_str, query_camera=cam
        )

    # 2. Initialize isolated SQLite history
    db_path = out_dir / "memory.sqlite3"
    captured_at = datetime.fromtimestamp(float(timestamps[0]), timezone.utc).isoformat()
    con = init_memory_db(
        reviewed_db, db_path, session_id=session_id, captured_at=captured_at, prior_seq=prior_seq
    )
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
        camera_k=k,
        img_w=w,
        img_h=h,
        device_str=device_str,
        gdino_interval=gdino_interval,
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

    geometry = LiveGeometry(k)
    from dynamic_tracker import DynamicObjectTracker
    from local_window_settler import LocalWindowSettler
    from scene_zone_events import AsyncSceneZoneWorker

    dynamic_tracker = DynamicObjectTracker(session_id=session_id)
    settled_dynamic_tracks = []
    zone_worker = AsyncSceneZoneWorker(
        session_id=session_id,
        camera_k=k,
        device=device_str,
        use_vlm=enable_vlm,
        keyframe_dist_m=4.0,
    )
    local_settler = LocalWindowSettler(
        dataset=dataset_dir,
        poses=updater.query_poses,
        camera_k=k,
        settle_frames=25,
        settle_dist_m=8.0,
        min_obs=min_track_obs if "min_track_obs" in locals() else (4 if gdino_interval == 0 else 2),
        async_worker=True,
    )
    gate = None
    if semantic_gate:
        from semantic_gate import SemanticGate

        gate = SemanticGate(dataset_dir, device_str)
        gate.load_calibration()
    slow.start()
    poses_out_path = out_dir / "poses.ndjson"
    timings = []
    records = {}
    localized_frames = live_frames = backfilled = 0
    min_track_obs = 4 if gdino_interval == 0 else 2
    departure_candidates = []
    cached = {}
    activity_dir = out_dir / "activity"
    mask_dir = out_dir / "static_masks"
    mask_dir.mkdir(exist_ok=True)
    mask_stats = Counter()
    people_log = activity_dir / "humans-detected.jsonl"
    people_temp = people_log.with_suffix(".tmp")
    if collect_activity:
        activity_dir.mkdir(exist_ok=True)

    t_wall0 = t_previous = time.perf_counter()
    with (
        (out_dir / "static_evidence.jsonl").open("w", encoding="utf-8") as evidence_log,
        (out_dir / "poses_live.ndjson").open("w", encoding="utf-8") as pfh,
        (
            people_temp.open("w", encoding="utf-8")
            if collect_activity
            else nullcontext()
        ) as people_stream,
    ):
        for fidx, frame in iter_frames(dataset_dir, start, end):
            bgr, rgb, depth = frame
            if gate:
                gate.remember(fidx,bgr)
            rec = (
                pre_poses[fidx]
                if pre_poses is not None
                else reloc.localize_frame(fidx, rgb, depth)
            )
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
            if people_stream is not None and rec["status"] != "localized":
                t_p = time.perf_counter()
                people = (
                    cached[fidx]["people"]
                    if fidx in cached
                    else tracker.detect_people(bgr)
                )
                write_person_frame(people_stream, fidx, people)
                perc_ms += (time.perf_counter() - t_p) * 1000.0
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
                mask = pres.get("static_mask")
                if isinstance(mask, np.ndarray):
                    path = None
                    if np.any(mask):
                        path = f"static_masks/{idx:06d}.png"
                        if not cv2.imwrite(str(out_dir / path), mask):
                            raise OSError(f"Cannot write static exclusion mask {path}")
                        mask_stats["frames_with_mask"] += 1
                        mask_stats["frames_with_people"] += int(np.any(mask & 1))
                        mask_stats["frames_with_motion"] += int(np.any(mask & 2))
                    rejected = pres.get("rejected", [])
                    mask_stats.update(d["reason"] for d in rejected)
                    if path or rejected or pres["people"]:
                        evidence_log.write(json.dumps({
                            "frame_idx": idx, "mask": path, "rejected": rejected,
                            "people": pres["people"],
                        }, separators=(",",":")) + "\n")
                if people_stream is not None and idx == fidx:
                    write_person_frame(people_stream, idx, pres["people"])
                t_u = time.perf_counter()
                perc_ms += (t_u - t_p) * 1000.0
                localized_frames += 1
                for tid in pres.get("updated_track_ids", []):
                    geometry.rank(tracker.tracks[tid])
                ready = [tr for tr in tracker.ready_tracks(idx, min_obs=min_track_obs) if geometry.accept(tr)]
                if gate and ready:
                    ready = gate.filter_live(ready)
                with db_lock:
                    updater.query_poses[idx] = pose
                    for tr in ready:
                        if gate:
                            decision = gate.checks[tr.track_id][-1]
                            if decision["action"] == "correct":
                                tr.detector_class = tr.cls
                                tr.cls = decision["target"]
                                from perception_tracker import class_mobility
                                tr.mobility = class_mobility(tr.cls)
                        # Also check simultaneous candidates against earlier commits in this frame.
                        if geometry.accept(tr):
                            updater.update_from_track(tr, fidx, defer_groups=True)
                            geometry.record(tr)
                    if localized_frames % 10 == 0 and idx == fidx:
                        departure_candidates.extend(
                            updater.active_frustum_check(idx, pose, depth, pres["obs"])
                        )
                        cam_xy = (float(pose[0, 3]), float(pose[1, 3]))
                        local_settler.poll(tracker.tracks, idx, cam_xy)
                    # Within-session MOT for movable objects (carts/vehicles)
                    dyn_dets = [
                        {
                            "class_name": o.get("class_name") or o.get("cls"),
                            "position_m": o.get("position_m") or o.get("pos"),
                            "conf": o.get("conf", 0.5),
                            "bbox_xyxy": o.get("bbox_xyxy") or o.get("box"),
                        }
                        for o in pres.get("obs", [])
                    ]
                    if dyn_dets and idx == fidx:
                        ts_val = float(timestamps[idx]) if idx < len(timestamps) else float(idx) * 0.1
                        dynamic_tracker.update(idx, ts_val, dyn_dets, bgr=bgr)
                        if localized_frames % 10 == 0:
                            settled_dynamic_tracks.extend(dynamic_tracker.pop_settled(ts_val))
                    if idx == fidx:
                        ts_val = float(timestamps[idx]) if idx < len(timestamps) else float(idx) * 0.1
                        zone_worker.submit(idx, ts_val, rgb, pose)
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
        updater.finalize_group_matching()
        if hasattr(updater, "finalize_departures"):
            updater.finalize_departures()
        con.commit()
    settled_local_tracks = local_settler.flush(tracker.tracks, end - 1)
    settled_dynamic_tracks.extend(dynamic_tracker.flush_all())
    zone_events = zone_worker.flush()
    (out_dir / "local_window_tracks.json").write_text(
        json.dumps(settled_local_tracks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "dynamic_tracks.json").write_text(
        json.dumps(settled_dynamic_tracks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    activity_dir.mkdir(exist_ok=True)
    (activity_dir / "zone_events.json").write_text(
        json.dumps(zone_events, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if collect_activity:
        people_temp.replace(people_log)
    wall_s = time.perf_counter() - t_wall0
    wall_times = np.asarray([t["wall_ms"] for t in timings])
    lost = {i for i, item in records.items() if item["status"] != "localized"}
    lost_frames = len(lost)
    lost_pollution = len(
        lost.intersection(i for tr in tracker.tracks.values() for i in tr.frames)
    )
    with poses_out_path.open("w", encoding="utf-8") as fh:
        for item in records.values():
            fh.write(json.dumps(item, separators=(",", ":")) + "\n")
    runtime = {
        "frames": len(records),
        "prior_seq": prior_seq,
        "semantic_gate": bool(gate),
        "semantic_checks": sum(map(len,gate.checks.values())) if gate else 0,
        "source_frames": len(timestamps),
        "first_processed_frame": start,
        "end_processed_frame_exclusive": end,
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
        "static_filter": dict(mask_stats),
        "geometry_partial_views": dict(geometry.counts),
        "geometry_deferred": dict(Counter(geometry.reason.values())),
        "local_window_settle": local_settler.summary(),
        "dynamic_tracks_count": len(settled_dynamic_tracks),
        "zone_events_count": len(zone_events),
        "zone_keyframes_scanned": zone_worker.scanned_keyframes,
        "wall_s": round(wall_s, 3),
        "wall_fps": round(len(records) / wall_s, 2),
        "wall_ms_p50": round(float(np.percentile(wall_times, 50)), 2),
        "wall_ms_p95": round(float(np.percentile(wall_times, 95)), 2),
        "wall_ms_max": round(float(wall_times.max()), 2),
        "over_100ms": int((wall_times > 100).sum()),
    }
    print("[realtime] Draining async SlowWorker queue...")
    slow.stop_and_drain(timeout_s=max(180.0, 30.0 * max_vlm_calls))
    for review in [*slow.confirmed_alerts, *slow.rejected_candidates]:
        track = tracker.tracks.get(review.get("track_id"))
        linked = review.get("new_entity_id") or review.get("continued_entity_id")
        if track is not None and linked:
            track.matched_entity_id = linked
    runtime["wall_with_drain_s"] = round(time.perf_counter() - t_wall0, 3)
    runtime["wall_with_drain_fps"] = round(
        len(records) / max(runtime["wall_with_drain_s"], 0.001), 2
    )
    (out_dir / "runtime.json").write_text(
        json.dumps(runtime, indent=2), encoding="utf-8"
    )
    with db_lock:
        groups = updater.record_groups(tr for tr in tracker.tracks.values() if tr.committed)
        con.commit()
    con.close()
    (out_dir / "groups.json").write_text(json.dumps(groups, ensure_ascii=False, indent=2), encoding="utf-8")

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
                "original_class_name": getattr(tr, "detector_class", updater.corrected_posts.get(tr.track_id, tr.cls)),
                "semantic": gate.checks.get(tr.track_id, []) if gate else [],
                "geometry_hold": geometry.reason.get(tr.track_id),
                "instance_type": getattr(tr, "instance_type", None),
                "mobility": tr.mobility,
                "num_obs": len(tr.frames),
                "first_frame": tr.first_frame,
                "last_frame": tr.last_frame,
                "best_frame": tr.best_frame,
                "best_box": tr.best_box,
                "frames": tr.frames,
                "observations": tr.observations,
                "motion_state": tr.motion_state,
                "best_truncated": tr.best_truncated,
                "best_score": round(tr.best_score, 5),
                "class_votes": {c: round(v, 5) for c, v in tr.class_votes.items()},
                "max_conf": round(tr.max_conf, 5),
                "mean_conf": round(tr.sum_conf / len(tr.frames), 5),
                "position_m": [round(float(x), 4) for x in tr.center],
                "dimensions_m": [round(float(x), 3) for x in tr.dimensions],
                "sources": sorted(tr.sources),
                "matched_entity_id": tr.matched_entity_id,
                **updater.group_metadata(tr.track_id),
            }
        )

    (out_dir / "tentative_tracks.json").write_text(
        json.dumps(candidates, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "tracks.json").write_text(
        json.dumps(tracks_dump, separators=(",",":"), ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "timings.json").write_text(
        json.dumps(timings, separators=(",", ":")), encoding="utf-8"
    )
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


def replay_activity(dataset: Path, out_dir: Path, session_id: str, device: str) -> dict:
    """Complete activity classification and mask evidence for a full recording."""
    started = time.perf_counter()
    activity = out_dir / "activity"
    motion = activity / "motion-gates"
    motion_cmd = [
        sys.executable,
        "-u",
        str(PROJECT / "mapping/scripts/prepare_fullres_motion.py"),
        "--dataset",
        str(dataset),
        "--v4-poses",
        str(out_dir / "poses.ndjson"),
        "--output",
        str(motion),
    ]
    print(
        "[activity] Replaying person, interaction and dynamic vehicle events",
        flush=True,
    )
    with subprocess.Popen(motion_cmd) as motion_process:
        event_started = time.perf_counter()
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(HERE / "run_activity_events.py"),
                "--run-dir",
                str(out_dir),
                "--dataset",
                str(dataset),
                "--session-id",
                session_id,
                "--device",
                device,
            ],
            check=True,
        )
        event_s = time.perf_counter() - event_started
        code = motion_process.wait()
        if code:
            raise subprocess.CalledProcessError(code, motion_cmd)
    mask_started = time.perf_counter()
    subprocess.run(
        [
            sys.executable,
            "-u",
            str(HERE / "activity_masks.py"),
            "--dataset",
            str(dataset),
            "--events",
            str(activity / "events.json"),
            "--human-review",
            str(activity / "human-review.json"),
            "--humans-log",
            str(activity / "humans-detected.jsonl"),
            "--vehicle-review",
            str(activity / "vehicle-events.json"),
            "--motion-masks",
            str(motion),
            "--output",
            str(activity / "activity-masks"),
            "--device",
            device,
        ],
        check=True,
    )
    finished = time.perf_counter()
    motion_report = json.loads((motion / "report.json").read_text(encoding="utf-8"))
    return {
        "wall_s": round(finished - started, 3),
        "event_branches_wall_s": round(event_s, 3),
        "motion_compute_s": round(motion_report["elapsed_s"], 3),
        "evidence_masks_wall_s": round(finished - mask_started, 3),
    }


def plan_frames(args, timestamps):
    frame_count = len(timestamps)
    requested_end = (
        frame_count if args.limit is None else min(frame_count, args.start + args.limit)
    )
    if not 0 <= args.start < requested_end <= frame_count:
        raise ValueError("Requested frame range is empty or outside the dataset")
    complete = args.start == 0 and requested_end == frame_count
    if args.outdoor_range is not None:
        start, end = args.outdoor_range
        if not 0 <= start < end <= frame_count:
            raise ValueError("Outdoor range is empty or outside the dataset")
        plan = {"mode": "manual", "start_frame": start, "end_frame_exclusive": end}
    elif complete and getattr(args, "auto_trim_indoor", False):
        from indoor_trim import detect_outdoor_range

        plan = detect_outdoor_range(args.dataset, timestamps, args.device)
        plan["mode"] = "auto"
    else:
        plan = {
            "mode": "off" if complete else "explicit_window",
            "start_frame": args.start,
            "end_frame_exclusive": requested_end,
        }
    start, end = plan["start_frame"], plan["end_frame_exclusive"]
    if not args.start <= start < end <= requested_end:
        raise ValueError(
            "Outdoor selection returned a range outside the requested frames"
        )
    plan.update(
        source_frames=frame_count,
        requested_start_frame=args.start,
        requested_end_frame_exclusive=requested_end,
        processed_frames=end - start,
        removed_head_frames=start - args.start,
        removed_tail_frames=requested_end - end,
        first_frame_time_s=round(timestamps[start] - timestamps[0], 3),
        last_frame_time_s=round(timestamps[end - 1] - timestamps[0], 3),
    )
    return plan, complete


def finalize_instances(args):
    """Reuse the actual processed poses and ledger cut, isolated from frame timings."""
    import gc

    gc.collect()
    if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
        sys.modules["torch"].cuda.empty_cache()
    cmd = [
        sys.executable, "-u", str(HERE / "replay_updater_vlm.py"),
        "--input-dir", str(args.out), "--out", str(args.out / "instances"),
        "--dataset", str(args.dataset), "--phase1", str(args.phase1),
        "--reviewed-db", str(args.reviewed_db), "--prior-seq", str(args.prior_seq),
        "--device", args.device, "--max-vlm-calls", str(args.max_vlm_calls), "--consolidate",
    ]
    if args.no_vlm:
        cmd.append("--no-vlm")
    print(f"[instances] Finalizing recorded observations in {args.out / 'instances'}", flush=True)
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--dataset",
        type=Path,
        default=PROJECT
        / "daaam-runtime/multi-session-20261031/datasets/20260827_151638",
    )
    p.add_argument(
        "--phase1", type=Path, default=PROJECT / "new-system/261130/dataset-1280x720"
    )
    p.add_argument("--map-index", type=Path, default=HERE / "map_index")
    p.add_argument(
        "--reviewed-db",
        type=Path,
        help="Override the isolated first session or the consolidated historical ledger",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--finalize-instances", action=argparse.BooleanOptionalAction, default=None,
                   help="Reconcile in OUT/instances after streaming (default for full recordings with semantic checks)")
    p.add_argument("--prior-seq", type=int, default=1, help="Include completed ledger history through this sequence")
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
    p.add_argument("--no-semantic-gate", action="store_true", help="Ablation without visual proposal validation")
    p.add_argument(
        "--skip-activity",
        action="store_true",
        help="Skip the full-recording activity and mask replay",
    )
    p.add_argument("--max-vlm-calls", type=int, default=60)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    trim = p.add_mutually_exclusive_group()
    trim.add_argument(
        "--keep-indoor",
        action="store_true",
        help="Retain indoor frames (default, kept for backward compatibility)",
    )
    trim.add_argument(
        "--auto-trim-indoor",
        action="store_true",
        help="Explicitly limit a full recording to the inferred outdoor interval",
    )
    trim.add_argument(
        "--outdoor-range",
        nargs=2,
        type=int,
        metavar=("START", "END_EXCLUSIVE"),
        help="Select the outdoor interval explicitly, by original frame index",
    )
    p.add_argument(
        "--trim-only",
        action="store_true",
        help="Plan the frame interval and write trim.json without running perception",
    )
    args = p.parse_args()
    if args.reviewed_db is None:
        args.reviewed_db = history_ledger(phase1=args.prior_seq == 1)
    if (args.auto_trim_indoor or args.outdoor_range is not None) and (args.start != 0 or args.limit is not None):
        p.error("Outdoor selection cannot be combined with --start or --limit")
    started = time.perf_counter()
    timestamps = json.loads(
        (args.dataset / "timestamps.json").read_text(encoding="utf-8")
    )
    plan, complete = plan_frames(args, timestamps)
    start, end = plan["start_frame"], plan["end_frame_exclusive"]
    args.out.mkdir(parents=True, exist_ok=True)
    report = args.out / "trim.json"
    temporary = report.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(report)
    decision = f" ({plan['status']})" if "status" in plan else ""
    print(
        f"[trim] {plan['mode']}{decision}: keeping source frames [{start}, {end}) "
        f"of {len(timestamps)}; details in {report}",
        flush=True,
    )
    if args.trim_only:
        return
    activity_enabled = not args.skip_activity and not args.no_vlm and complete

    front_started = time.perf_counter()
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
        start=start,
        limit=end - start,
        collect_activity=activity_enabled,
        semantic_gate=not args.no_semantic_gate,
        prior_seq=args.prior_seq,
    )
    if activity_enabled:
        front_s = time.perf_counter() - front_started
        timing = replay_activity(
            args.dataset, args.out, args.session_id or args.dataset.name, args.device
        )
        timing.update(
            front_with_startup_and_drain_wall_s=round(front_s, 3),
            input_planning_wall_s=round(front_started - started, 3),
            full_run_wall_s=round(time.perf_counter() - started, 3),
        )
        target = args.out / "activity/timing.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
        temporary.replace(target)

    finalize = args.finalize_instances
    if finalize is None:
        finalize = complete and not args.no_semantic_gate
    if finalize:
        finalize_instances(args)


if __name__ == "__main__":
    main()
