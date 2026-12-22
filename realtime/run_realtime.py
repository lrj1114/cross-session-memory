#!/usr/bin/env python3
"""Step 5a: End-to-end 10 FPS online relocalization + perception + change detection runner.

Writes ONLY into an isolated run directory under realtime/runs/<run_id>/ so the
reviewed master ledger is never modified.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from queue import SimpleQueue

import cv2
import numpy as np
from activity_people import person_boxes, write_person_frame
from dynamic_occlusion import DynamicBoxFilter
from live_geometry import LiveGeometry
from online_updater import OnlineMemoryUpdater, init_memory_db
from perception_tracker import HybridPerceptionTracker
from relocalizer import OnlineRelocalizer
from rgbd_io import load_color
from slow_worker import AsyncSlowWorker
from workspace_paths import CURRENT_PATROL, HERE, PROJECT, history_from_qa, history_ledger


def history_map_index(ledger: Path, prior_seq: int) -> Path:
    """Follow the most recent published map at or before the ledger cut."""
    if prior_seq > 1:
        with closing(sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for (raw,) in db.execute(
                "SELECT metadata_json FROM sessions WHERE seq_no<=? ORDER BY seq_no DESC",
                (prior_seq,),
            ):
                location = json.loads(raw or "{}").get("localization_replay", {})
                if not location.get("map_index_dir"):
                    continue
                index = Path(location["map_index_dir"])
                manifest = json.loads((index / "manifest.json").read_bytes())
                if manifest.get("map_revision", manifest["map_version"]) != location["map_revision"]:
                    raise ValueError(f"Ledger and map index disagree: {index}")
                return index
    return HERE / "map_index"


def review_issues(runtime: dict, enable_vlm: bool) -> list[str]:
    """Report unavailable work separately from valid negative visual checks."""
    issues = []
    if not enable_vlm:
        issues.append("vlm_disabled")
    stats = runtime["zone_review"]
    if not stats.get("scanned") or stats.get("failed") or stats.get("dropped"):
        issues.append("scene_frames")
    if any(v for k, v in stats.get("outcomes", {}).items() if k.endswith("_failed")):
        issues.extend(stats.get("failed_categories") or ["scene_inference"])
    if "zone_persistence_error" in runtime:
        issues.append("scene_persistence")
    if "cart_review_error" in runtime or runtime.get("cart_review_failures"):
        issues.append("cart_tracks")
    if "landmark_diff_error" in runtime or any(
        n for key, n in runtime.get("landmark_diff", {}).items() if key.endswith("_errors")
    ):
        issues.append("landmarks")
    for worker in ("online_activity", "online_vehicles"):
        if any(runtime.get(worker, {}).get(k) for k in ("failed", "dropped")):
            issues.append(worker)
    return issues


def load_frame(dataset_dir: Path, idx: int):
    bgr, rgb = load_color(dataset_dir / "rgb" / f"{idx:06d}.png")
    return bgr, rgb, np.load(dataset_dir / "depth" / f"{idx:06d}.npy")


def iter_frames(dataset_dir: Path, start: int, end: int):
    """One-frame disk prefetch. No future images reach inference until their turn."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        job = pool.submit(load_frame, dataset_dir, start)
        for idx in range(start, end):
            frame = job.result()
            if idx + 1 < end:
                job = pool.submit(load_frame, dataset_dir, idx + 1)
            yield idx, frame


def frame_notifications(lines):
    """One flushed line per complete RGB/depth pair. EOF is the end of the patrol."""
    previous = -np.inf
    for expected, line in enumerate(lines):
        record = json.loads(line)
        if not isinstance(record, dict) or record.get("frame_idx") != expected:
            raise ValueError(f"Expected notification for frame {expected}")
        ts = record.get("timestamp")
        if type(ts) not in (int, float) or not np.isfinite(ts) or ts < previous:
            raise ValueError(f"Invalid timestamp for frame {expected}")
        previous = ts
        yield float(ts)


def iter_arrivals(dataset_dir, timestamps, remaining):
    """Overlap the next notified RGB-D read with the current frame's inference.

    One outstanding request bounds memory. Only the consumer advances the
    timeline. A slow upstream or open stdin must not delay the current frame.
    """
    yield 0, load_frame(dataset_dir, 0)
    remaining = iter(remaining)
    request = threading.Event()
    closed = threading.Event()
    results = SimpleQueue()

    def reader():
        idx = 1
        while True:
            request.wait()
            request.clear()
            if closed.is_set():
                return
            try:
                ts = next(remaining, None)
                if ts is None:
                    results.put(None)
                    return
                if closed.is_set():
                    return
                results.put((idx, ts, load_frame(dataset_dir, idx)))
                idx += 1
            except Exception as exc:
                results.put(exc)
                return

    # The next notification can block indefinitely if a camera disconnects.
    # On errors, never make the inference thread wait for a new notification.
    worker = threading.Thread(target=reader, name="rgbd-reader", daemon=True)
    worker.start()
    try:
        request.set()
        while (item := results.get()) is not None:
            if isinstance(item, Exception):
                raise item
            idx, ts, frame = item
            timestamps.append(ts)
            request.set()
            yield idx, frame
    finally:
        closed.set()
        request.set()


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
    stream_snapshot: bool = False,
    incremental: bool = True,
    online_activity: bool = True,
    activity_interval_s: float = 2.5,
    frame_stream=None,
    dynamic_filter: bool = False,
    exploration: bool = False,
):
    session_id = session_id or dataset_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    cam = json.loads((dataset_dir / "camera_info.json").read_text())
    k = np.asarray(cam["intrinsics"], dtype=np.float64)
    w, h = int(cam["width"]), int(cam["height"])
    collect_activity = collect_activity or incremental
    if frame_stream is None:
        timestamps = json.loads((dataset_dir / "timestamps.json").read_text())
        end = len(timestamps) if limit is None else min(len(timestamps), start + limit)
        if not 0 <= start < end:
            raise ValueError("requested frame range is empty or outside the dataset")
        frames = iter_frames(dataset_dir, start, end)
    else:
        if not incremental or start or limit is not None or reuse_poses is not None:
            raise ValueError("Live input needs incremental localization from frame zero")
        incoming = frame_notifications(frame_stream)
        first = next(incoming, None)
        if first is None:
            raise ValueError("No frame notifications received")
        timestamps, end = [first], None
        frames = iter_arrivals(dataset_dir, timestamps, incoming)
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

    # Logged poses already have their own tracking history. Do not relabel
    # them as newly measured poses, or expand the map from them a second time.
    dynamic_filter = bool(dynamic_filter and incremental and reloc is not None)
    select_boxes = DynamicBoxFilter() if dynamic_filter else None
    explorer = None
    if exploration and incremental and reloc is not None:
        from exploration import ExplorationTracker
        explorer = ExplorationTracker(reloc, out_dir, session_id, map_index_dir)

    # 2. Initialize isolated SQLite history
    db_path = out_dir / "memory.sqlite3"
    captured_at = datetime.fromtimestamp(float(timestamps[0]), timezone.utc).isoformat()
    con = init_memory_db(
        reviewed_db, db_path, session_id=session_id, captured_at=captured_at, prior_seq=prior_seq
    )
    clock_dir = out_dir if frame_stream is not None else dataset_dir
    con.execute(
        """UPDATE sessions SET metadata_json=json_set(metadata_json, '$.timestamps_path', ?, '$.rgb_dir', ?)
           WHERE session_id=?""",
        (str((clock_dir / "timestamps.json").resolve()), str((dataset_dir / "rgb").resolve()), session_id)
    )
    con.commit()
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
    k_inv = np.linalg.inv(k.astype(np.float64))
    from dynamic_tracker import (
        DynamicObjectTracker,
        detect_person_anchored_blue_carts,
        project_dynamic_box_3d,
    )
    from incremental_map import IncrementalMap
    from local_window_settler import LocalWindowSettler
    from online_activity import OnlineActivityWorker
    from online_vehicles import VehicleWorker
    from scene_zone_events import (
        AsyncSceneZoneWorker,
        clip_footprint_from_traversable_path,
    )

    live = IncrementalMap(updater, slow, out_dir, start, end) if incremental else None
    actor = None
    if live and online_activity and enable_vlm:
        actor = OnlineActivityWorker(session_id=session_id, dataset=dataset_dir, camera_k=k,
                                     on_event=live.actions.put, interval_s=activity_interval_s)

    dynamic_tracker = DynamicObjectTracker(session_id=session_id)
    settled_dynamic_tracks = []
    zone_worker = AsyncSceneZoneWorker(
        session_id=session_id,
        camera_k=k,
        device=device_str,
        use_vlm=enable_vlm,
        keyframe_dist_m=4.0,
        rgb_dir=dataset_dir / "rgb",
        timestamps=timestamps,
        max_interval_s=1.5,
    )
    min_track_obs = 4 if gdino_interval == 0 else 2
    local_settler = LocalWindowSettler(
        dataset=dataset_dir,
        poses=updater.query_poses,
        camera_k=k,
        settle_frames=25,
        settle_dist_m=8.0,
        min_obs=min_track_obs,
        committed_only=incremental,
        on_settled=live.on_window if live else None,
        async_worker=True,
    )
    gate = None
    if semantic_gate:
        from semantic_gate import SemanticGate

        gate = SemanticGate(dataset_dir, device_str)
        gate.load_calibration()
    if live:
        # Supply immutable history and the already loaded visual encoder to
        # the worker before any window is submitted.
        updater.require_current_layout = True
        local_settler.anchors = (updater.groups, updater.entities)
        local_settler.visual_gate = gate
    slow.start()
    poses_out_path = out_dir / "poses.ndjson"
    timings = []
    records = {}
    localized_frames = live_frames = backfilled = 0
    masked_frames = exploration_backfills = 0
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
        (
            VehicleWorker(session_id, dataset_dir, k, w, h, device_str, activity_dir, activity_interval_s)
            if live and online_activity else nullcontext()
        ) as vehicle_worker,
    ):
        if live:
            live.vehicles = vehicle_worker
        for fidx, frame in frames:
            bgr, rgb, depth = frame
            if gate:
                gate.remember(fidx,bgr)
            ts = float(timestamps[fidx])
            perc_ms = upd_ms = explore_ms = 0.0
            foreground = vehicle_job = boxes = None
            if dynamic_filter:
                t_p = time.perf_counter()
                if vehicle_worker:
                    vehicle_job = vehicle_worker.prepare(bgr)
                foreground = tracker.detect_foreground(bgr)
                vehicles = vehicle_job.result() if vehicle_job else [
                    {"class_name": d["cls"], "bbox_xyxy": d["box"], "confidence": d["conf"]}
                    for d in foreground if d["cls"] != "person"
                ]
                boxes = select_boxes(person_boxes(foreground), vehicles, w, h,
                                     depth=depth, frame_idx=fidx, timestamp=ts)
                masked_frames += bool(boxes)
                perc_ms = (time.perf_counter() - t_p) * 1000.0
            if pre_poses is not None:
                rec = pre_poses[fidx]
            else:
                rec = reloc.localize_frame(fidx, rgb, depth, timestamp=ts, dynamic_boxes=boxes)
            if explorer is not None:
                t_e = time.perf_counter()
                explorer.observe(rec, rgb, depth, ts, dynamic_boxes=boxes)
                live.area_events = list(explorer.events)
                explore_ms = (time.perf_counter() - t_e) * 1000.0
            recovered = rec.pop("backfilled", [])
            records[fidx] = rec
            if vehicle_worker:
                vehicle_worker.submit(fidx, ts, rec.get("pose"), bgr, prepared=vehicle_job)
            pfh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            reloc_ms = 0.0 if pre_poses is not None else float(rec["elapsed_ms"])
            reloc_ms += explore_ms
            if rec["status"] == "localized":
                live_frames += 1
            elif cache_lost_detections and len(cached) < 200:
                t_p = time.perf_counter()
                cached[fidx] = tracker.prepare_detections(*frame, foreground=foreground)
                perc_ms += (time.perf_counter() - t_p) * 1000.0
            if people_stream is not None and rec["status"] != "localized":
                t_p = time.perf_counter()
                people = (
                    cached[fidx]["people"]
                    if fidx in cached
                    else person_boxes(foreground) if foreground is not None else tracker.detect_people(bgr)
                )
                write_person_frame(people_stream, fidx, people)
                if live and people:
                    live.people[fidx] = people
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
                    # A submap may close hundreds of frames later. Preserve its
                    # trajectory, but never put old observations into current MOT.
                    if item.get("method") == "exploration_backfill":
                        with db_lock:
                            updater.query_poses[idx] = pose
                            if live:
                                live.path[idx] = pose[:2, 3].round(3).tolist()
                        cached.pop(idx, None)
                        localized_frames += 1
                        exploration_backfills += 1
                        continue
                t_p = time.perf_counter()
                if idx in cached:
                    pres = tracker.track_prepared(idx, pose, cached.pop(idx))
                elif idx == fidx and foreground is not None:
                    prepared = tracker.prepare_detections(*frame, foreground=foreground)
                    pres = tracker.track_prepared(idx, pose, prepared)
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
                    if live and pres["people"]:
                        live.people[idx] = pres["people"]
                if actor and idx == fidx:
                    actor.submit(idx, timestamps[idx], rgb, depth, pose, pres["people"])
                t_u = time.perf_counter()
                perc_ms += (t_u - t_p) * 1000.0
                localized_frames += 1
                for tid in pres.get("updated_track_ids", []):
                    geometry.rank(tracker.tracks[tid])
                    if live:
                        live.revisit(tracker.tracks[tid])
                ready = [tr for tr in tracker.ready_tracks(idx, min_obs=min_track_obs) if geometry.accept(tr)]
                if gate and ready:
                    ready = gate.filter_live(ready)
                with db_lock:
                    updater.query_poses[idx] = pose
                    if live:
                        live.path[idx] = pose[:2, 3].round(3).tolist()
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
                            if live:
                                live.accept(tr)
                            else:
                                updater.update_from_track(tr, fidx, defer_groups=True)
                            geometry.record(tr)
                    if localized_frames % 10 == 0 and idx == fidx:
                        departure_candidates.extend(
                            updater.active_frustum_check(idx, pose, depth, pres["obs"])
                        )
                        cam_xy = (float(pose[0, 3]), float(pose[1, 3]))
                        if not live:
                            local_settler.poll(tracker.tracks, idx, cam_xy)
                    # Within-session MOT for movable objects (carts/vehicles)
                    dyn_dets = []
                    for o in pres.get("obs", []):
                        cls_n = o.get("class_name") or o.get("cls")
                        box = o.get("bbox_xyxy") or o.get("box")
                        # Reject tall thin streetlight-pole false positives misclassified as cart
                        if cls_n == "cart" and box and len(box) >= 4:
                            bw = max(1.0, float(box[2]) - float(box[0]))
                            bh = max(1.0, float(box[3]) - float(box[1]))
                            if (bh / bw) > 1.7 or float(box[3]) < h * 0.28:
                                continue
                        dyn_dets.append(
                            {
                                "class_name": cls_n,
                                "position_m": o.get("position_m") or o.get("pos"),
                                "conf": o.get("conf", 0.5),
                                "bbox_xyxy": box,
                            }
                        )
                    # Person-anchored vivid-blue cart detection every 3rd localized frame (reuses live person boxes)
                    if idx == fidx and localized_frames % 3 == 0 and pres.get("people"):
                        pboxes = [
                            p["bbox_xyxy"]
                            for p in pres["people"]
                            if isinstance(p, dict) and p.get("bbox_xyxy")
                        ]
                        for cb in detect_person_anchored_blue_carts(bgr, pboxes):
                            p3 = project_dynamic_box_3d(cb[:4], depth, k_inv, pose)
                            if p3 is not None:
                                dyn_dets.append(
                                    {
                                        "class_name": "cart",
                                        "position_m": p3,
                                        "conf": 0.85,
                                        "bbox_xyxy": cb[:4],
                                    }
                                )
                    if dyn_dets and idx == fidx:
                        ts_val = float(timestamps[idx]) if idx < len(timestamps) else float(idx) * 0.1
                        dynamic_tracker.update(idx, ts_val, dyn_dets, bgr=bgr)
                        if localized_frames % 10 == 0:
                            settled_dynamic_tracks.extend(dynamic_tracker.pop_settled(ts_val))
                    if idx == fidx:
                        ts_val = float(timestamps[idx]) if idx < len(timestamps) else float(idx) * 0.1
                        zone_worker.submit(idx, ts_val, rgb, pose, people=pres.get("people", ()))
                    if localized_frames % 50 == 0:
                        con.commit()
                upd_ms += (time.perf_counter() - t_u) * 1000.0

            if rec["status"] == "localized":
                cached.clear()
            if live:
                tick = (fidx - start) % 10 == 0 or fidx + 1 == end
                cam_xy = live.path.get(fidx) if tick else None
                if cam_xy is not None:
                    local_settler.poll(live.pending, fidx, cam_xy)
                if tick or not live.windows.empty() or not live.actions.empty():
                    with db_lock:
                        changed = live.advance(fidx, cam_xy)
                        if tick or changed:
                            live.publish(fidx, zone_worker.snapshot())
            now = time.perf_counter()
            timings.append(
                {
                    "frame_idx": fidx,
                    "status": rec["status"],
                    "reloc_ms": round(reloc_ms, 2),
                    "explore_ms": round(explore_ms, 2),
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
                    f"[realtime] {done}/{end - start if end is not None else '?'} frames | loc={localized_frames} | "
                    f"tracks={len(tracker.tracks)} | vlm_ok={len(slow.confirmed_alerts)} | "
                    f"vlm_rej={len(slow.rejected_candidates)} | wall_fps={wall_fps:.1f}"
                )

    if end is None:
        end = live.end = len(timestamps)
    if frame_stream is not None or explorer is not None or dynamic_filter:
        (out_dir / "timestamps.json").write_text(json.dumps(timestamps), encoding="utf-8")
    if stream_snapshot or live:
        # Freeze the last input frame before resolving remaining groups or draining jobs.
        snapshot = {
            "frames": len(timings),
            "frame_loop_s": round(t_previous - t_wall0, 3),
            "tier2_confirmed": list(slow.confirmed_alerts),
            "rejected_or_pending": list(slow.rejected_candidates),
            "tier1_alerts": updater.tier1_alerts,
            "submitted_candidates": len(slow.all_candidates),
            "pending_group_ids": sorted(updater.held_group_tracks),
            "settled_dynamic_tracks": len(settled_dynamic_tracks),
            "zone_keyframes_scanned": zone_worker.scanned_keyframes,
            "local_window_settle": local_settler.summary(),
            "tracks": [
                {"track_id": tr.track_id, "class_name": tr.cls,
                 "position_m": [round(float(x), 4) for x in tr.center],
                 "matched_entity_id": tr.matched_entity_id}
                for tr in tracker.tracks.values() if tr.committed and len(tr.frames) >= 2
            ],
        }
        if live:
            snapshot.update(tracks=list(live.map_tracks()), activity_events=live.stats["person_events"],
                            vehicle_events=live.stats["vehicle_events"],
                            contested_departures=updater.contested_departures,
                            activity_worker=actor.stats if actor else {}, online_groups=len(live.groups),
                            online_windows=dict(live.stats), zone_events=len(zone_worker.snapshot()))
            snapshot["pending_group_ids"] = [t["track_id"] for t in snapshot["tracks"]
                                             if t["phase"] == "group_pending"]
            snapshot["tracking_ids"] = sorted(live.pending)
        (out_dir / "stream_snapshot.json").write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
    if live:
        with db_lock:
            live.publish(end - 1, zone_worker.snapshot(), stage="finalizing")
        settled_local_tracks = local_settler.flush(live.pending, end - 1)
        if actor:
            actor.flush()
    else:
        settled_local_tracks = local_settler.flush(tracker.tracks, end - 1)
    with db_lock:
        if live:
            live.advance(end - 1, final=True)
            settled_local_tracks = list(live.rows.values())
            (out_dir / "window_decisions.json").write_text(
                json.dumps(local_settler.batch_stats, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        else:
            updater.finalize_group_matching()
            if hasattr(updater, "finalize_departures"):
                updater.finalize_departures()
        con.commit()
    settled_dynamic_tracks.extend(dynamic_tracker.flush_all())
    zone_events = zone_worker.flush(actor.transfer_candidates if actor else ())
    cam_xy_path = [
        (float(p[0, 3]), float(p[1, 3]))
        for _, p in sorted(updater.query_poses.items())
        if p is not None and np.isfinite(p).all()
    ]
    if cam_xy_path:
        for z in zone_events:
            fp = z.get("footprint_xy")
            if isinstance(fp, list) and len(fp) >= 3:
                clipped, new_area, ctr = clip_footprint_from_traversable_path(fp, cam_xy_path)
                z["footprint_xy"] = clipped
                z["area_m2"] = new_area
                if ctr is not None and isinstance(z.get("position"), list) and len(z["position"]) >= 3:
                    z["position"] = [ctr[0], ctr[1], z["position"][2]]
                z["label"] = f"区域施工场景（约 {round(new_area)} m²）"
    (out_dir / "local_window_tracks.json").write_text(
        json.dumps(settled_local_tracks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "dynamic_tracks.json").write_text(
        json.dumps(settled_dynamic_tracks, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    activity_dir.mkdir(exist_ok=True)
    zone_review = zone_worker.review_report()
    (activity_dir / "zone_review.json").write_text(
        json.dumps(zone_review, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (activity_dir / "zone_events.json").write_text(
        json.dumps(zone_events, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if collect_activity:
        people_temp.replace(people_log)
    exploration_summary = explorer.finish() if explorer is not None else {}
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
        "stream_snapshot": stream_snapshot or incremental,
        "incremental": incremental,
        "live_input": frame_stream is not None,
        "online_activity": actor.stats if actor else {},
        "zone_review": zone_review["stats"],
        "online_vehicles": vehicle_worker.stats if vehicle_worker else {},
        "activity_interval_s": activity_interval_s if actor else None,
        "online_map": dict(live.stats) if live else {},
        "prior_seq": prior_seq,
        "semantic_gate": bool(gate),
        "semantic_checks": sum(map(len,gate.checks.values())) if gate else 0,
        "source_frames": len(timestamps),
        "first_processed_frame": start,
        "end_processed_frame_exclusive": end,
        "session_id": session_id,
        "dataset": str(dataset_dir.resolve()),
        "map_index": str(map_index_dir.resolve()),
        "dynamic_filter": dynamic_filter,
        "masked_frames": masked_frames,
        "exploration": exploration_summary,
        "exploration_backfilled_frames": exploration_backfills,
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
    with db_lock:
        if live:
            live.finish()
            if explorer is not None or dynamic_filter:
                from area_events import save_area_events, save_session_poses
                if explorer is not None:
                    live.area_events = list(explorer.events)
                    runtime["new_area_events"] = save_area_events(con, session_id, live.area_events)
                if start == 0 and end == len(timestamps):
                    manifest = json.loads((map_index_dir / "manifest.json").read_bytes())
                    parent = manifest.get("map_revision", manifest["map_version"])
                    save_session_poses(
                        con, session_id, records.values(), timestamps, dataset_dir,
                        parent_revision=parent,
                        map_revision=exploration_summary.get("revision", parent),
                        map_index_dir=exploration_summary.get("map_index_dir", map_index_dir),
                        poses_path=poses_out_path,
                    )
            groups = live.groups
            runtime["online_map"] = dict(live.stats)
        else:
            groups = updater.record_groups(tr for tr in tracker.tracks.values() if tr.committed)
        if enable_vlm:
            try:
                from cart_review import save_cart_tracks
                runtime["cart_review_failures"] = []
                runtime["cart_events_persisted"] = save_cart_tracks(
                    con, session_id, dataset_dir, settled_dynamic_tracks, failures=runtime["cart_review_failures"]
                )
            except Exception as exc:
                runtime["cart_review_error"] = str(exc)
        try:
            from landmark_diff import save_zone_events_to_ledger
            runtime["zone_events_persisted"] = save_zone_events_to_ledger(con, session_id, dataset_dir, zone_events)
        except Exception as exc:
            runtime["zone_persistence_error"] = str(exc)
        try:
            from landmark_diff import save_landmark_and_facility_events
            runtime["landmark_diff"] = save_landmark_and_facility_events(
                con, session_id, dataset_dir, timestamps, records, enable_vlm=enable_vlm
            )
        except Exception as exc:
            runtime["landmark_diff_error"] = str(exc)
        # The QA snapshot must distinguish failed/disabled review from an empty result.
        issues = review_issues(runtime, enable_vlm)
        runtime["review_issues"] = issues
        if issues:
            con.execute(
                """UPDATE sessions SET metadata_json=json_set(metadata_json, '$.scene_review_incomplete', 1,
                   '$.scene_review_issues', json(?)) WHERE session_id=?""", (json.dumps(issues), session_id)
            )
        if live and vehicle_worker and start == 0 and end == len(timestamps):
            from two_wheeler_parking import save_parking

            # Reuse the vehicle worker's completed detections. Do not feed groups
            # back to the individual vehicle change detector.
            parking = []
            if vehicle_worker.detections:
                frames = ({"frame_index": i, "vehicles": boxes}
                          for i, boxes in vehicle_worker.detections.items())
                parking = save_parking(con, session_id, list(live.rows.values()), frames)
            runtime["two_wheeler_parking"] = len(parking)
        con.commit()
        if live:
            live.publish(end - 1, zone_events, stage="finished")
    con.close()
    runtime["wall_with_drain_s"] = round(time.perf_counter() - t_wall0, 3)
    runtime["wall_with_drain_fps"] = round(
        len(records) / max(runtime["wall_with_drain_s"], 0.001), 2
    )
    (out_dir / "runtime.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")
    (out_dir / "groups.json").write_text(json.dumps(groups, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export online tracks for evaluation
    tracks_dump = list(live.rows.values()) if live else []
    for row in tracks_dump:
        row["semantic"] = gate.checks.get(row["track_id"], []) if gate else []
        row["geometry_hold"] = geometry.reason.get(row["track_id"])
    candidates = []
    for tr in tracker.tracks.values():
        if len(tr.frames) < 2 or (live and tr.committed):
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
                "contested_departures": updater.contested_departures if live else [],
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
    p.add_argument("--map-index", type=Path,
                   help="Override the latest localization index recorded in the selected history")
    p.add_argument(
        "--reviewed-db",
        type=Path,
        help="Override the isolated first session or the consolidated historical ledger",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--continue-qa", type=Path, metavar="INDEX",
                   help="Inherit the ledger, last sequence and map, refresh QA and sync the public map for the active index")
    p.add_argument("--qa-index", type=Path,
                   help="After capture, atomically refresh this cumulative QA index, retaining embedded reviews")
    p.add_argument("--incremental", action=argparse.BooleanOptionalAction, default=True,
                   help="Publish local objects, groups and activities during capture (default)")
    p.add_argument("--dynamic-filter", action=argparse.BooleanOptionalAction, default=True,
                   help="Exclude detected foreground from fresh incremental localization")
    p.add_argument("--exploration", action=argparse.BooleanOptionalAction, default=True,
                   help="Track unknown areas and export verified extensions in OUT/exploration")
    p.add_argument("--follow", action="store_true",
                   help="Read frame_idx and timestamp as JSON lines on stdin after each RGB-D pair is saved. EOF ends capture.")
    p.add_argument("--activity-interval", type=float, default=2.5,
                   help="Online person review interval in seconds (default 2.5)")
    p.add_argument("--finalize-instances", action=argparse.BooleanOptionalAction, default=None,
                   help="Opt into a separate full instance replay under OUT/instances")
    p.add_argument("--prior-seq", type=int, help="Include completed ledger history through this sequence")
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
        help="Disable online activity classification or legacy activity replay",
    )
    p.add_argument("--max-vlm-calls", type=int, default=60)
    p.add_argument("--stream-snapshot", action="store_true",
                   help="Keep per-frame person detections and a pre-finalization snapshot for evaluation")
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
    if args.continue_qa:
        if any((args.reviewed_db, args.prior_seq is not None, args.qa_index, args.map_index)):
            p.error("--continue-qa supplies --reviewed-db, --prior-seq, --map-index and --qa-index")
        if args.continue_qa.is_symlink() or args.continue_qa.resolve() == (args.out / "memory.sqlite3").resolve():
            p.error("The QA index must be a separate, regular file outside the output ledger")
        args.reviewed_db, args.prior_seq = history_from_qa(args.continue_qa)
        args.qa_index = args.continue_qa
    elif args.prior_seq is None:
        args.prior_seq = 1
    if args.reviewed_db is None:
        args.reviewed_db = history_ledger(phase1=args.prior_seq == 1)
    if args.map_index is None:
        args.map_index = history_map_index(args.reviewed_db, args.prior_seq)
    if (args.auto_trim_indoor or args.outdoor_range is not None) and (args.start != 0 or args.limit is not None):
        p.error("Outdoor selection cannot be combined with --start or --limit")
    if not np.isfinite(args.activity_interval) or args.activity_interval <= 0:
        p.error("--activity-interval must be positive")
    started = time.perf_counter()
    if args.follow:
        if (not args.incremental or args.start or args.limit is not None or args.reuse_poses
                or args.trim_only or args.auto_trim_indoor or args.outdoor_range or args.finalize_instances):
            p.error("--follow requires incremental capture without recording ranges, trimming or replay")
        start, end, complete = 0, None, False
        print("[live] Waiting for frame notifications on stdin", flush=True)
    else:
        timestamps = json.loads((args.dataset / "timestamps.json").read_text(encoding="utf-8"))
        plan, complete = plan_frames(args, timestamps)
        start, end = plan["start_frame"], plan["end_frame_exclusive"]
        args.out.mkdir(parents=True, exist_ok=True)
        report = args.out / "trim.json"
        temporary = report.with_suffix(".tmp")
        temporary.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(report)
        decision = f" ({plan['status']})" if "status" in plan else ""
        print(
            f"[trim] {plan['mode']}{decision}: keeping source frames [{start}, {end}) "
            f"of {len(timestamps)}; details in {report}",
            flush=True,
        )
        if args.trim_only:
            return
    activity_enabled = not args.skip_activity and not args.no_vlm and (args.incremental or complete)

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
        limit=end - start if end is not None else None,
        frame_stream=sys.stdin if args.follow else None,
        incremental=args.incremental,
        dynamic_filter=args.dynamic_filter,
        exploration=args.exploration,
        online_activity=not args.skip_activity if args.incremental else activity_enabled,
        activity_interval_s=args.activity_interval,
        collect_activity=args.incremental or activity_enabled or args.stream_snapshot,
        stream_snapshot=args.stream_snapshot,
        semantic_gate=not args.no_semantic_gate,
        prior_seq=args.prior_seq,
    )
    if activity_enabled and not args.incremental:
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
        finalize = not args.incremental and complete and not args.no_semantic_gate
    if finalize:
        finalize_instances(args)
    if args.qa_index:
        from build_multi_memory import build_multi
        build_multi(args.out / "memory.sqlite3", args.qa_index)
        if args.continue_qa and args.continue_qa.resolve() == (CURRENT_PATROL / "memory.sqlite3").resolve():
            command = [sys.executable, str(HERE / "sync_current_showcase.py")]
            try:
                subprocess.run(command, check=True)
            except (OSError, subprocess.CalledProcessError) as error:
                raise RuntimeError(
                    f"问答索引已更新，巡检总览同步失败。无需重跑建图，可单独重试 {' '.join(command)}"
                ) from error


if __name__ == "__main__":
    main()
