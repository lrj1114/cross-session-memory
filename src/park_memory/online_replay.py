"""Prepare timestamp-gated DAAAM endpoint evidence for the online memory service.

The saved DAAAM runs do not contain a complete per-frame semantic stream. We
therefore reconstruct only the saved last RGB-D endpoint of each semantic track,
validate its depth against that frame, and gate the final caption by its last
recorded correction completion. Never replay a whole-session fused centroid as
an observation in an earlier frame. Camera poses remain explicitly offline
replay inputs; this is not a benchmark of live relocalization or DAAAM latency.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image


REPLAY_SESSION = "20260914_111154"


def _read(path):
    return json.loads(Path(path).read_text())


def _hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _yaml(path):
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("Preparing existing DAAAM exports requires PyYAML") from exc
    return yaml.load(Path(path).read_text(), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))


def _category(description):
    text = description.lower()
    terms = (
        ("person", r"^(?:a |an |the )?(?:person|man|woman|girl|boy|individual|people|pedestrian)\b"),
        ("fire_extinguisher", r"fire extinguisher"), ("vehicle", r"\b(?:car|truck|van|vehicle|bus)\b"),
        ("bicycle", r"\b(?:bicycle|bike)\b"), ("sign", r"\b(?:signboard|sign|signage)\b"),
        ("planter", r"\b(?:flowerpot|planter|plant pot)\b"), ("plant", r"\b(?:plant|tree|leaves|shrub|bush)\b"),
        ("bench", r"\bbench\b"), ("chair", r"\bchair\b"), ("bin", r"\b(?:bin|trash|garbage)\b"),
        ("pillar", r"\b(?:pillar|column)\b"), ("pole", r"\bpole\b"), ("pipe", r"\bpipe\b"),
        ("door", r"\bdoor\b"), ("window", r"\bwindow\b"), ("light", r"\b(?:light|lamp)\b"),
        ("fence", r"\b(?:fence|railing)\b"), ("wall", r"\bwall\b"), ("vent", r"\bvent\b"),
        ("mat", r"\bmat\b"), ("box", r"\bbox\b"), ("table", r"\btable\b"),
    )
    return next((category for category, pattern in terms if re.search(pattern, text)), "other")


def _scope(description):
    # Keep explicit collections separate from single objects during association.
    return "group" if re.search(r"\b(?:group|cluster|row|collection|set) of\b", description.lower()) else "individual"


def _lifecycle(path):
    requests, last_corrections, correction_counts = {}, {}, Counter()
    for line in Path(path).read_text().splitlines():
        event = json.loads(line)
        if event["event"] == "prompt_submitted":
            requests[event["request_id"]] = event
        elif event["event"] == "correction_stored":
            sid = int(event["semantic_id"])
            last_corrections[sid] = event
            correction_counts[sid] += 1
    results = {}
    for sid, correction in last_corrections.items():
        request = requests.get(correction.get("request_id"))
        if not request or not correction.get("valid"):
            continue
        delay = float(correction["wall_unix_s"]) - float(request["wall_unix_s"])
        if delay < 0:
            continue
        results[sid] = {
            "available_at": float(request["timestamp"]) + delay,
            "request_timestamp": float(request["timestamp"]),
            "request_id": request["request_id"],
            "request_native_frame_id": int(request["frame_id"]),
            "correction_latency_s": delay,
            "correction_count": correction_counts[sid],
            "completion_wall_unix_s": float(correction["wall_unix_s"]),
        }
    return results


def _nearest_frame(times, timestamp):
    i = int(np.searchsorted(times, timestamp))
    choices = [j for j in (i - 1, i) if 0 <= j < len(times)]
    return min(choices, key=lambda j: abs(float(times[j]) - timestamp))


def _project(pixel, depth, intrinsics, pose):
    u, v = pixel
    point = np.array([(u - intrinsics[0, 2]) * depth / intrinsics[0, 0],
                      (v - intrinsics[1, 2]) * depth / intrinsics[1, 1], depth, 1.0])
    return (pose @ point)[:3]


def _surface(dataset, frame, intrinsics, pose, spacing=48):
    """Current-frame sparse surface preview; never a completed multi-date mesh."""
    depth = np.load(dataset / "depth" / f"{frame:06d}.npy")
    rgb = np.asarray(Image.open(dataset / "rgb" / f"{frame:06d}.png").convert("RGB"))
    points = []
    for v in range(spacing // 2, depth.shape[0], spacing):
        for u in range(spacing // 2, depth.shape[1], spacing):
            d = float(depth[v, u])
            if .3 <= d <= 14.0:
                p = _project((u, v), d, intrinsics, pose)
                points.append({"position": p.round(3).tolist(), "color": rgb[v, u].tolist()})
    return points


def _dump_lines(path, rows):
    with Path(path).open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def verify_video(runtime, manifest):
    """Verify the existing video recipe against the currently selected RGB-D."""
    runtime = Path(runtime)
    sid = manifest["session_id"]
    dataset = Path(manifest["dataset"])
    video_dataset = runtime / "multi-session-20261031/datasets" / sid
    current_times = np.asarray(_read(dataset / "timestamps.json"))
    video_times = np.asarray(_read(video_dataset / "timestamps.json"))
    if len(current_times) < len(video_times) or not np.allclose(current_times[:len(video_times)], video_times, rtol=0, atol=1e-6):
        raise ValueError("existing video timestamp recipe differs from selected RGB-D")
    samples = np.unique(np.linspace(0, len(video_times) - 1, 12, dtype=int))
    proof = []
    for frame in samples:
        name = f"{frame:06d}.png"
        a, b = dataset / "rgb" / name, video_dataset / "rgb" / name
        ah, bh = _hash(a), _hash(b)
        if ah != bh:
            raise ValueError("existing video RGB differs from selected source: " + name)
        proof.append({"frame_id": int(frame), "rgb_sha256": ah})
    return {"recipe": str(runtime / "multi-session-20261031/videos" / (sid + ".ffconcat")),
            "video_source_frame_count": len(video_times), "selected_frame_count": len(current_times),
            "timestamps_equal_for_video_prefix": True, "rgb_checksum_samples": proof,
            "tail_not_in_existing_video_s": float(current_times[-1] - video_times[-1]),
            "last_video_source_timestamp": float(video_times[-1])}


def finish_video_audit(runtime, output):
    """Keep every prepared packet within the RGB frames that the video contains."""
    output = Path(output)
    manifest = _read(output / "manifest.json")
    proof = verify_video(runtime, manifest)
    path = output / manifest["replay_file"]
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    kept = [row for row in rows if row["timestamp"] <= proof["last_video_source_timestamp"] + 1e-6]
    proof["excluded_packets_after_video_coverage"] = len(rows) - len(kept)
    proof["excluded_observations_after_video_coverage"] = sum(len(row["observations"]) for row in rows[len(kept):])
    _dump_lines(path, kept)
    manifest.update(video_sync=proof, packet_count=len(kept),
                    replay_observation_count=sum(len(row["observations"]) for row in kept),
                    replay_sha256=_hash(path))
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


def prepare(runtime, output, *, replay_session=REPLAY_SESSION, map_stride=10,
            history_map_frames=40, depth_tolerance_m=.30):
    """Write ``seed.ndjson``, ``replay.ndjson``, and audited replay metadata.

    Earlier sessions are consumed in recording order. Held-out session contents
    never enter ``seed.ndjson``. The source per-session endpoint is a retrospective
    selection: it is not a complete reconstruction of what a live detector knew.
    """
    runtime, output = Path(runtime), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    versions_path = runtime / "pose-repair-20261111/current-versions.json"
    versions = _read(versions_path)
    sessions = sorted(sid for sid in versions if sid <= replay_session)
    if replay_session not in sessions:
        raise ValueError("replay session missing from source versions")
    shared_root = runtime / "unified-registration-road-core-20261113"
    shared_manifest = _read(shared_root / "input-manifest.json")
    pose_fingerprint = hashlib.sha256()
    for sid in sessions:
        pose_fingerprint.update((sid + _hash(shared_root / "joint" / (sid + "-poses.txt"))).encode())
    coordinate_frame = "offline_pose_replay:" + pose_fingerprint.hexdigest()[:16]
    all_stats, rejected = [], []
    seed_path, replay_path = output / "seed.ndjson", output / "replay.ndjson"
    video_path = runtime / "multi-session-20261031/videos" / (replay_session + ".mp4")
    verification = _read(video_path.with_suffix(".verification.json"))
    video_duration = float(verification["format"]["duration"])
    manifest = {
        "schema_version": 1, "session_id": replay_session,
        "seed_sessions": [sid for sid in sessions if sid != replay_session],
        "initial_session": sessions[0], "coordinate_frame": coordinate_frame,
        "duration_s": video_duration, "video": {"path": str(video_path), "url": "/video", "duration_s": video_duration},
        "seed_file": "seed.ndjson", "replay_file": "replay.ndjson",
        "packets_path": str(replay_path.resolve()),
        "localization_mode": "offline_pose_replay",
        "source_versions_path": str(versions_path), "source_versions_sha256": _hash(versions_path),
        "causality": {
            "latest_session_excluded_from_seed": True,
            "no_whole_session_centroids_used": True,
            "no_final_common_mesh_loaded": True,
            "semantic_schedule": "last recorded observation endpoint, after last correction completion",
            "caption_completion_clock": "request sensor timestamp + measured wall latency; conservative replay assumption, not original sensor arrival clock",
            "coordinate_future_leakage": "Frozen poses were optimized offline using all 26 sessions, including held-out session. This replay is NOT causal localization validation.",
            "endpoint_selection": "retrospective saved endpoints; not all original frame detections; final average positions and dimensions excluded",
        },
        "limitations": [
            "相机定位使用26期离线优化位姿，不能作为在线跨期定位已验收的证据。",
            "既有日志未保存完整逐帧语义流；这里只按真实时间回放保存的观测端点。",
            "端点像素来自最后一次有效深度观测；与记录末次时间的对应另做当前深度一致性筛查，未通过者拒绝。",
            "描述在最后一次有效correction完成后才释放；按传感器请求时间加实际处理延迟映射。",
            "地图为已到达RGB-D的稀疏表面预览；它不替代DAAAM内部的TSDF，也不是可通行地图。",
            "自动身份关联是可追溯假设，尚未逐对象真值验收；未观测不等于消失。",
        ],
        "prepared": False,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    with seed_path.open("w") as seed_stream, replay_path.open("w") as replay_stream:
        for sid in sessions:
            print("Preparing DAAAM endpoints", sid, flush=True)
            version = versions[sid]
            dataset, map_root = Path(version["dataset"]), Path(version["map_root"])
            times = np.asarray(_read(dataset / "timestamps.json"), dtype=float)
            k = np.asarray(_read(dataset / "camera_info.json")["intrinsics"], dtype=float)
            target_dataset = Path(shared_manifest["sessions"][sid]["dataset"])
            target_times = np.asarray(_read(target_dataset / "timestamps.json"), dtype=float)
            poses = np.loadtxt(shared_root / "joint" / (sid + "-poses.txt")).reshape(-1, 4, 4)
            if len(poses) != len(target_times):
                raise ValueError("frozen pose count mismatch: " + sid)
            frame_map = np.array([_nearest_frame(target_times, t) for t in times])
            frame_ok = abs(times - target_times[frame_map]) <= 1e-6
            # The source mapping's index is 1-based. Sensor timestamps avoid that
            # long-standing off-by-one bug and also survive dropped-frame repair.
            backgrounds = _yaml(map_root / "background_objects.yaml")["objects"]
            corrections = _lifecycle(map_root / "semantic-lifecycle.jsonl")
            source_hash = _hash(map_root / "background_objects.yaml")
            stats = Counter(background_records=len(backgrounds), frames=len(times))
            groups = defaultdict(list)
            depth_cache, image_cache = {}, {}
            for obj in backgrounds:
                semantic_id = int(obj["semantic_id"])
                label = str(obj.get("label", "")).strip()
                reason = None
                correction = corrections.get(semantic_id)
                endpoint = obj.get("last_observed")
                if label.lower() in ("", "unknown"):
                    reason = "unknown_caption"
                elif correction is None:
                    reason = "missing_valid_correction_completion"
                elif endpoint is None:
                    reason = "missing_endpoint_timestamp"
                if reason:
                    stats[reason] += 1
                    continue
                frame = _nearest_frame(times, float(endpoint))
                available_at = max(float(endpoint), correction["available_at"])
                arrival_frame = int(np.searchsorted(times, available_at, side="left"))
                if abs(float(times[frame]) - float(endpoint)) > 1e-6 or not frame_ok[frame]:
                    reason = "endpoint_timestamp_mismatch"
                elif arrival_frame >= len(times):
                    # Asynchronous captions still pending when video ends do not
                    # get falsely pulled back into an earlier video frame.
                    reason = "caption_arrives_after_recording"
                elif not frame_ok[arrival_frame]:
                    reason = "arrival_pose_unmatched"
                if reason:
                    stats[reason] += 1
                    rejected.append({"session_id": sid, "semantic_id": semantic_id, "reason": reason})
                    continue
                if frame not in depth_cache:
                    depth_cache[frame] = np.load(dataset / "depth" / f"{frame:06d}.npy")
                depth = depth_cache[frame]
                u, v = map(int, obj["centroid_pixel"])
                if not (0 <= v < depth.shape[0] and 0 <= u < depth.shape[1]):
                    stats["invalid_endpoint_pixel"] += 1
                    continue
                patch = depth[max(0, v - 2):v + 3, max(0, u - 2):u + 3]
                values = patch[np.isfinite(patch) & (patch > 0)]
                native_depth = float(obj["median_depth"])
                current_depth = float(np.median(values)) if len(values) else 0.0
                error = abs(current_depth - native_depth)
                if not (.3 <= native_depth <= 14.0 and current_depth > 0 and error <= depth_tolerance_m):
                    stats["endpoint_depth_mismatch"] += 1
                    rejected.append({"session_id": sid, "semantic_id": semantic_id, "reason": "endpoint_depth_mismatch", "frame_id": frame, "depth_error_m": round(error, 4)})
                    continue
                # Use current measured depth after the agreement check, not the
                # object's final whole-session average world/camera position.
                point = _project((u, v), current_depth, k, poses[frame_map[frame]])
                evidence = {
                    "kind": "daaam_endpoint_reconstruction", "source": str(map_root / "background_objects.yaml"),
                    "source_sha256": source_hash, "semantic_id": semantic_id,
                    "frame_id": frame, "native_frame_index_convention": "1-based; mapped by sensor timestamp",
                    "observed_at": float(times[frame]), "available_at": available_at,
                    "rgb_path": str(dataset / "rgb" / f"{frame:06d}.png"),
                    "depth_path": str(dataset / "depth" / f"{frame:06d}.npy"),
                    "pixel": [u, v], "native_median_depth_m": native_depth,
                    "current_patch_depth_m": current_depth, "depth_agreement_m": error,
                    "position_method": "current_frame_depth_patch_unprojection_at_saved_endpoint_pixel",
                    "endpoint_timestamp_status": "inferred_from_last_observed_with_depth_agreement; exact_last_valid_position_timestamp_not_exported",
                    "caption": correction,
                    "identity_confirmed": False,
                    "position_uncertainty_m": max(.3, error),
                }
                groups[arrival_frame].append({
                    "track_id": "semantic-" + str(semantic_id), "category": _category(label),
                    "description": label, "position": point.round(5).tolist(),
                    "entity_scope": _scope(label), "evidence": evidence,
                    "attributes": {"visibility": "observed", "semantic_status": "model_caption_unverified"},
                })
                stats["observations"] += 1
            map_frames = set(range(0, len(times), map_stride)) if sid == replay_session else set(np.linspace(0, len(times) - 1, history_map_frames, dtype=int).tolist())
            frame_ids = sorted(set(groups) | map_frames | {0, len(times) - 1})
            stream = replay_stream if sid == replay_session else seed_stream
            for frame in frame_ids:
                if not frame_ok[frame]:
                    stats["unmatched_preview_frames"] += 1
                    continue
                pose = poses[frame_map[frame]]
                packet = {
                    "session_id": sid, "frame_id": int(frame), "timestamp": float(times[frame]),
                    "offset_s": round(float(times[frame] - times[0]), 6),
                    "coordinate_frame": coordinate_frame,
                    "localization": {"status": "localized", "version": coordinate_frame,
                                     "method": "offline_pose_replay", "accuracy_accepted": False},
                    "camera_position": pose[:3, 3].round(5).tolist(),
                    "observations": groups.get(frame, []),
                }
                if frame in map_frames:
                    packet["map_points"] = _surface(dataset, frame, k, pose)
                    stats["map_points"] += len(packet["map_points"])
                stream.write(json.dumps(packet, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
                stats["packets"] += 1
            row = {"session_id": sid, "dataset": str(dataset), "map_root": str(map_root),
                   "start_timestamp": float(times[0]), "end_timestamp": float(times[-1]),
                   "source_sha256": source_hash, **stats}
            all_stats.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if sid == replay_session:
                manifest.update(start_timestamp=float(times[0]), end_timestamp=float(times[-1]),
                                frame_count=len(times), dataset=str(dataset), packet_count=stats["packets"],
                                replay_observation_count=stats["observations"])
    manifest.update(prepared=True, sessions=all_stats,
                    seed_packet_count=sum(x["packets"] for x in all_stats if x["session_id"] != replay_session),
                    seed_observation_count=sum(x["observations"] for x in all_stats if x["session_id"] != replay_session),
                    seed_sha256=_hash(seed_path), replay_sha256=_hash(replay_path))
    manifest["causality"]["endpoint_depth_tolerance_m"] = depth_tolerance_m
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    (output / "replay-audit.json").write_text(json.dumps({"sessions": all_stats, "rejected": rejected, "causality": manifest["causality"]}, ensure_ascii=False, indent=2))
    return finish_video_audit(runtime, output)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay-session", default=REPLAY_SESSION)
    args = parser.parse_args()
    prepare(args.runtime, args.output, replay_session=args.replay_session)
