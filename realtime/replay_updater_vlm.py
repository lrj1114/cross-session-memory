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
from itertools import count
from pathlib import Path

import numpy as np

from online_updater import OnlineMemoryUpdater, init_memory_db
from perception_tracker import OnlineTrack, is_truncated
from slow_worker import AsyncSlowWorker
from workspace_paths import PROJECT, history_ledger


def restore_track(row: dict, width: int, height: int) -> OnlineTrack:
    return OnlineTrack(
        track_id=row["track_id"],
        cls=row["class_name"],
        instance_type=row.get("instance_type"),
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
        observations=row.get("observations", []),
    )


def replay(
    input_dir, out, dataset, phase1, reviewed_db, max_vlm_calls, no_vlm,
    consolidate=False, prior_seq=None, furniture_review=None,
    no_instance_refinement=False, device="cuda:0",
):
    start = time.perf_counter()
    out, input_dir = out.resolve(), input_dir.resolve()
    tracks = json.loads((input_dir / "tracks.json").read_text())
    source_count = len(tracks)
    alerts = json.loads((input_dir / "alerts.json").read_text())
    runtime = json.loads((input_dir / "runtime.json").read_text()) if (input_dir / "runtime.json").exists() else {}
    prior_seq = runtime.get("prior_seq", 1) if prior_seq is None else prior_seq
    if reviewed_db is None:
        reviewed_db = history_ledger(phase1=prior_seq == 1)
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
    poses = {}
    with (input_dir / "poses.ndjson").open() as fh:
        for line in fh:
            rec = json.loads(line)
            if rec["status"] == "localized":
                poses[rec["frame_idx"]] = np.asarray(rec["pose"], dtype=float)
    if any(frame not in poses for t in tracks for frame in t.get("frames", [])):
        raise ValueError("Track contains observations without localization")
    semantic_audit = fusion_audit = None
    category_audit = fragment_audit = asset_audit = railing_audit = None
    occlusions = []
    # Reserve even tentative and held IDs. Share the counter across all
    # reconstruction passes, including segments retired before the next pass.
    raw_tracks = list(tracks)
    if (input_dir / "tentative_tracks.json").exists():
        raw_tracks.extend(json.loads((input_dir / "tentative_tracks.json").read_text()))
    track_ids = count(max((t["track_id"] for t in raw_tracks), default=0) + 1)
    automatic = bool(runtime.get("semantic_gate") or consolidate) and not no_instance_refinement
    automatic = automatic and furniture_review is None and any(t.get("observations") for t in tracks)
    if automatic:
        tracks = json.loads((input_dir / "tracks.json").read_text())
    if runtime.get("semantic_gate"):
        from semantic_gate import prepare_fusion

        tracks, semantic_audit = prepare_fusion(tracks, input_dir, dataset, review_deferred=automatic)
    resolver = None
    if furniture_review is not None:
        from furniture_review import FurnitureReview

        resolver = FurnitureReview.from_file(furniture_review, dataset, poses, k, session_id=sid)
    elif automatic:
        from auto_furniture import AutoFurniture

        resolver = AutoFurniture(dataset, poses, k, device=device)
        tracks = resolver.include_candidates(tracks, input_dir, semantic_audit)
    if consolidate or semantic_audit is not None or resolver is not None:
        if resolver is not None or semantic_audit is not None or any(
            t.get("observations") or t.get("part_of_class") for t in tracks
        ):
            from instance_fusion import fuse_instances

            tracks, fusion_audit = fuse_instances(tracks, poses=poses, camera_k=k,
                                                  furniture_resolver=resolver, track_ids=track_ids)
        else:
            from perception_tracker import consolidate_tracks

            tracks = consolidate_tracks(tracks)
    structure_audit = row_audit = base_snapshot = None
    if automatic:
        from row_instances import reconstruct_rows
        from structure_fusion import fuse_structures

        resolver.annotate(tracks)
        fusion_audit["auto_furniture"] = resolver.audit
        base_snapshot = json.dumps(tracks, ensure_ascii=False)
        common = dict(raw_tracks=raw_tracks, dataset=dataset, poses=poses, camera_k=k)
        tracks, structure_audit = fuse_structures(tracks, **common)
        tracks, row_audit = reconstruct_rows(tracks, track_ids=track_ids, **common)
    # Load history exclusively from the requested ledger cut, before any
    # observations of this session have been written.
    out.mkdir(parents=True, exist_ok=False)
    con = init_memory_db(reviewed_db, out / "memory.sqlite3", sid, captured, prior_seq=prior_seq)
    lock = threading.Lock()
    slow = AsyncSlowWorker(con, lock, sid, out, enable_vlm=not no_vlm, max_vlm_calls=max_vlm_calls)
    updater = OnlineMemoryUpdater(con, sid, dataset, phase1, k, w, h, slow)
    updater.query_poses.update(poses)
    updater.layouts = (row_audit or {}).get("groups", [])
    if automatic:
        from category_review import review_categories
        from fragment_fusion import fuse_fragments
        from railing_review import review_railings
        from safety_assets import review_cabinets

        tracks, occlusions, asset_audit = review_cabinets(tracks, updater)
        tracks, railing_audit = review_railings(
            tracks, dataset=dataset, poses=poses, camera_k=k, device=device
        )
        tracks, category_audit = review_categories(tracks, **common, device=device)
        tracks, fragment_audit = fuse_fragments(tracks, poses=poses, camera_k=k, dataset=dataset)
        for cand in occlusions:
            slow.put({**cand, "enqueued_at": time.perf_counter()})
            updater.tier1_alerts.append(dict(cand, tier=1, stage="finalized_track_replay"))
    restored = [restore_track(t, w, h) for t in tracks]
    for row, tr in zip(tracks, restored):
        tr.subtype = row.get("subtype")
        tr.facade_geometry = row.get("facade_geometry")
        tr.appearance = row.get("appearance")
        tr.asset_evidence = row.get("asset_evidence")
    if len({tr.track_id for tr in restored}) != len(tracks):
        raise ValueError("Duplicate track id")
    if base_snapshot is not None:
        (out / "base_instances.json").write_text(base_snapshot, encoding="utf-8")
    for name, audit in [("semantic_audit", semantic_audit), ("instance_fusion", fusion_audit),
                        ("structure_audit", structure_audit), ("row_audit", row_audit),
                        ("asset_audit", asset_audit), ("railing_audit", railing_audit),
                        ("category_audit", category_audit),
                        ("fragment_audit", fragment_audit)]:
        if audit is not None:
            (out / f"{name}.json").write_text(json.dumps(audit, ensure_ascii=False), encoding="utf-8")
    for name in [
        "poses.ndjson", "timings.json", "poses_live.ndjson", "runtime.json",
        "tentative_tracks.json", "trim.json",
    ]:
        if (input_dir / name).is_file():
            shutil.copy2(input_dir / name, out / name)

    if any(frame not in updater.query_poses for tr in restored for frame in tr.frames):
        raise ValueError("Track contains observations without localization")

    # Live correction can have been made before the final best crop was
    # available. Preserve that decision and its original vote in the replay.
    for row in tracks:
        original = row.get("original_class_name", row["class_name"])
        if (original != row["class_name"] and row["class_name"] == "temporary_sign"
                and row.get("subtype") in (None, "reflective_post")):
            updater.corrected_posts[row["track_id"]] = original
    reviewed = updater.record_reviewed_furniture([
        (row, track) for row, track in zip(tracks, restored) if row.get("furniture_review")
    ])
    updater.assign_tracks([tr for tr in restored if tr.track_id not in reviewed], exclude_seen=bool(reviewed))
    actions = Counter()
    for t, tr in sorted(zip(tracks, restored), key=lambda pair: pair[1].last_frame):
        res = reviewed.get(tr.track_id)
        if res is None:
            res = updater.update_from_track(tr, tr.last_frame)
        t["association"] = res
        t["matched_entity_id"] = tr.matched_entity_id
        if tr.track_id in updater.corrected_posts:
            t["original_class_name"] = updater.corrected_posts[tr.track_id]
            t["class_name"], t["mobility"] = tr.cls, tr.mobility
            t["class_correction"] = "reflective_red_white_post"

    # Live probes have full per-frame detections, including intermittent tracks.
    # A v3 archive does not contain these probes. Do not invent departures.
    departures = alerts.get("departure_candidates", [])
    contested = []
    for cand in departures:
        eid = cand["entity_id"]
        if eid not in updater.entities or eid in updater.seen_entities:
            continue
        ent = updater.entities[eid]
        if automatic:
            from physical_memory import contested_slot
            conflict = contested_slot(ent, restored)
            if conflict:
                contested.append(dict(entity_id=eid,**conflict))
                continue
        radius = .65 if eid in updater.group_members else 3.5
        if any(np.linalg.norm(t.center[:2] - ent["pos"][:2]) < radius for t in restored
               if t.cls == ent["class_name"] and t.track_id not in updater.group_overviews):
            continue
        slow.put({**cand, "enqueued_at": time.perf_counter()})
    con.commit()
    prepared = time.perf_counter()
    print(f"[replay] tracks={len(tracks)} candidates={len(slow.all_candidates)}")
    slow.start()
    slow.stop_and_drain(timeout_s=max(180.0, 30.0 * max_vlm_calls))
    if len(slow.all_candidates) != len(slow.confirmed_alerts) + len(slow.rejected_candidates):
        raise RuntimeError("VLM queue did not drain, refusing to publish a partial run")
    by_tid = {tr.track_id: tr for tr in restored}
    for row in con.execute(
        """SELECT entity_id,json_extract(evidence_json, '$.track_id') AS tid FROM entity_observations
           WHERE session_id=? AND observation_kind='seen'""",
        (sid,),
    ):
        if row["tid"] in by_tid:
            by_tid[row["tid"]].matched_entity_id = row["entity_id"]
    if automatic:
        from physical_memory import register_observations
        register_observations(updater, tracks, restored)
    groups = updater.record_groups(restored)
    for row, tr in zip(tracks, restored):
        row.pop("group_entity_id", None)
        row.pop("group_observation", None)
        row["matched_entity_id"] = tr.matched_entity_id
        row.update(updater.group_metadata(tr.track_id))
        if "group_observation" in row:
            row["association"].update(action="group_observation", entity_id=row["group_entity_id"], distance_m=None)
        actions[row["association"]["action"]] += 1
    if con.execute("PRAGMA foreign_key_check").fetchall():
        raise RuntimeError("Broken ledger references")
    con.commit()
    con.close()
    results = {
        "tier1_alerts": updater.tier1_alerts,
        "tier2_confirmed": slow.confirmed_alerts,
        "rejected_or_pending": slow.rejected_candidates,
        "departure_candidates": departures,
        "contested_departures": contested,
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
        "prior_seq": prior_seq,
        "group_observations": len(groups),
        "source_tracks": source_count,
        "consolidate": consolidate,
        "instance_fusion": fusion_audit["summary"] if fusion_audit is not None else None,
        "automatic_instances": automatic,
        "structures": (structure_audit or {}).get("summary"),
        "rows": (row_audit or {}).get("counts"),
        "occlusion_candidates": len(occlusions),
        "railings": (railing_audit or {}).get("summary"),
        "categories": (category_audit or {}).get("summary"),
        "fragments": (fragment_audit or {}).get("summary"),
        "actions": dict(actions),
        "post_corrections": updater.corrected_posts,
        "departure_probes_available": "departure_candidates" in alerts,
        "departure_probes": len(departures),
        "contested_departures": len(contested),
        "candidate_count": len(slow.all_candidates),
        "vlm_enabled": not no_vlm,
        "vlm_calls": slow.vlm_calls,
        "confirmed": len(slow.confirmed_alerts),
        "pending_or_rejected": len(slow.rejected_candidates),
        "preparation_s": round(prepared - start, 3),
        "review_queue_s": round(time.perf_counter() - prepared, 3),
    }
    if furniture_review is not None:
        report["furniture_review"] = {"source": str(furniture_review), "observed_instances": len(reviewed)}
    for name, data in [("tracks", tracks), ("groups", groups), ("alerts", results), ("replay", report)]:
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
    p.add_argument("--reviewed-db", type=Path)
    p.add_argument("--max-vlm-calls", type=int, default=80)
    p.add_argument("--prior-seq", type=int, help="Include ledger history through this sequence, defaulting to the live run cutoff")
    p.add_argument("--no-vlm", action="store_true")
    p.add_argument("--consolidate", action="store_true", help="Fuse compatible tracks using recorded frame evidence")
    p.add_argument("--device", default="cuda:0", help="Device for automatic furniture masks")
    p.add_argument("--no-instance-refinement", action="store_true", help="Replay legacy fusion without physical refinements")
    p.add_argument("--furniture-review", type=Path, help="Apply reviewed furniture instance masks and identity links")
    replay(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
