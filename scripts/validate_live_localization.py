#!/usr/bin/env python3
"""Exercise persistent RGB-D localization without any later-session poses.

Only the first session's independent dataset poses become landmarks. Queries
use RGB + intrinsics, including held-out first-session images as controls. This
is a geometric acceptance/latency test, not an independent accuracy evaluation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from park_memory.live_bridge import KeyframeLocalizer


REFERENCE = "20260813_152548"
QUERY = "20260914_111154"


def read(path):
    return json.loads(Path(path).read_text())


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def image(dataset, frame):
    with Image.open(dataset / "rgb" / f"{frame:06d}.png") as rgb:
        return np.asarray(rgb.convert("RGB"))


def selected_frames(length, count):
    return sorted(set(np.linspace(0, length - 1, min(count, length)).astype(int).tolist()))


def summarize(results):
    accepted = [r for r in results if r["result"]["status"] == "localized"]
    latencies = [r["wall_processing_ms"] for r in results]
    return {
        "query_count": len(results), "localized": len(accepted),
        "unlocalized": len(results) - len(accepted),
        "acceptance_fraction": len(accepted) / max(1, len(results)),
        "latency_ms_p50": float(np.percentile(latencies, 50)) if latencies else None,
        "latency_ms_p95": float(np.percentile(latencies, 95)) if latencies else None,
        "latency_includes_image_loading": False,
        "rejection_reasons": dict(Counter(r["result"].get("reason") for r in results if r["result"]["status"] != "localized")),
    }


def validate(runtime, output, *, keyframe_count=96, query_count=30, retrieval_count=10):
    cv2.setNumThreads(1)
    cv2.setRNGSeed(1729)
    runtime, output = Path(runtime), Path(output)
    code = {"validator_sha256": sha256(Path(__file__)),
            "live_bridge_sha256": sha256(Path(__file__).resolve().parents[1] / "src/park_memory/live_bridge.py")}
    output.parent.mkdir(parents=True, exist_ok=True)
    reference = runtime / "all-sessions-20261106" / REFERENCE / "lidar-dataset"
    query = runtime / "all-sessions-20261106" / QUERY / "rgbd"
    manifest_path, pose_path = reference / "manifest.json", reference / "pose/poses.txt"
    manifest = read(manifest_path)
    if manifest.get("cross_date_registered") is not False:
        raise ValueError("reference must declare independent native first-session coordinates")
    if manifest.get("depth_units") != "metres":
        raise ValueError("reference depth units must explicitly be metres")
    reference_times = read(reference / "timestamps.json")
    reference_k = np.asarray(read(reference / "camera_info.json")["intrinsics"], float)
    reference_poses = np.loadtxt(pose_path).reshape(-1, 4, 4)
    if len(reference_times) != len(reference_poses):
        raise ValueError("first-session pose/timestamp count mismatch")
    query_times = read(query / "timestamps.json")
    query_k = np.asarray(read(query / "camera_info.json")["intrinsics"], float)
    # Deliberately never read a query pose or a multi-session registration file.
    reference_frames = selected_frames(len(reference_times), min(100, keyframe_count))
    query_frames = selected_frames(len(query_times), query_count)
    index = output.with_name("localization-reference.sqlite3")
    if index.exists():
        raise FileExistsError("Use a new output directory or explicitly remove the previous test index: " + str(index))
    localizer = KeyframeLocalizer(index, retrieval_count=retrieval_count)
    build_started = time.perf_counter()
    inserted, rejected = [], []
    try:
        for frame in reference_frames:
            rgb = image(reference, frame)
            depth = np.load(reference / "depth" / f"{frame:06d}.npy", allow_pickle=False)
            ok = localizer.add(REFERENCE, frame, reference_times[frame], rgb, depth, reference_k, reference_poses[frame])
            (inserted if ok else rejected).append(frame)
        build_seconds = time.perf_counter() - build_started
        # Close/reopen to prove that retrieval uses the persisted reference map.
        localizer.close()
        localizer = KeyframeLocalizer(index, retrieval_count=retrieval_count)
        results = []
        for index_in_query, frame in enumerate(query_frames):
            rgb = image(query, frame)
            started = time.perf_counter()
            result = localizer.localize(rgb, query_k, exclude_session=QUERY)
            results.append({"session_id": QUERY, "frame_id": frame,
                            "timestamp": query_times[frame], "rgb_path": str(query / "rgb" / f"{frame:06d}.png"),
                            "wall_processing_ms": (time.perf_counter() - started) * 1000,
                            "result": result})
            print(f"query {index_in_query + 1}/{len(query_frames)} frame={frame} {result['status']}", flush=True)
        controls = []
        selected = set(reference_frames)
        # These are adjacent but distinct images, never an image inserted as a landmark.
        for anchor in inserted[::max(1, len(inserted) // 8)][:8]:
            frame = anchor + 2 if anchor + 2 < len(reference_times) else anchor - 2
            if frame in selected:
                continue
            rgb = image(reference, frame)
            started = time.perf_counter()
            result = localizer.localize(rgb, reference_k)
            controls.append({"session_id": REFERENCE, "frame_id": frame, "nearby_reference_frame": anchor,
                             "frame_present_in_index": False, "timestamp": reference_times[frame],
                             "wall_processing_ms": (time.perf_counter() - started) * 1000,
                             "result": result})
        blank = np.full((360, 640, 3), 127, np.uint8)
        started = time.perf_counter()
        blank_result = localizer.localize(blank, query_k, exclude_session=QUERY)
        blank_test = {"input": "constant_gray_640x360", "result": blank_result,
                      "wall_processing_ms": (time.perf_counter() - started) * 1000,
                      "passed": blank_result["status"] == "unlocalized"}
        sessions = [r[0] for r in localizer.db.execute("SELECT DISTINCT session_id FROM visual_keyframes")]
        if sessions != [REFERENCE]:
            raise AssertionError("reference database contains a different session")
        success_refs = [r["result"]["reference_keyframe"] for r in results + controls if r["result"]["status"] == "localized"]
        if not all(r.startswith(REFERENCE + ":") for r in success_refs):
            raise AssertionError("accepted localization used non-reference landmarks")
        report = {
            "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "code": code,
            "purpose": "first-session native RGB-D landmark reuse for later images, without later poses",
            "reference_session": REFERENCE, "query_session": QUERY,
            "reference_dataset": str(reference), "query_dataset": str(query),
            "reference_manifest_sha256": sha256(manifest_path),
            "reference_native_pose_path": str(pose_path), "reference_native_pose_sha256": sha256(pose_path),
            "reference_coordinate_statement": manifest["map_frame"],
            "reference_cross_date_registered": manifest["cross_date_registered"],
            "persistent_reference_index": str(index), "reference_keyframe_count": localizer.count(),
            "reference_keyframes": inserted, "rejected_reference_frames": rejected,
            "reference_build_seconds": build_seconds,
            "reference_sessions_in_index": sessions, "reopened_index_before_query": True,
            "query_pose_files_read": [], "multi_session_pose_files_read": [],
            "latest_session_used_in_reference": False,
            "selection": {"keyframes": "uniform in first-session recording frame index",
                          "query_frames": "uniform in last-session recording frame index; not selected by success"},
            "settings": {"opencv_version": cv2.__version__, "opencv_threads": cv2.getNumThreads(),
                         "random_seed": 1729, "min_inliers": localizer.min_inliers,
                         "retrieval_count": localizer.retrieval_count,
                         "reference_depth_unit": "metres"},
            "later_session_summary": summarize(results),
            "positive_control_summary": summarize(controls),
            "textureless_rejection": blank_test,
            "later_session_queries": results, "held_out_positive_controls": controls,
            "metric_accuracy_validated": False,
            "limitations": [
                "An accepted PnP pose passes internal visual geometry gates; no independent pose ground truth was used.",
                "A 96-keyframe first-session sample may not cover viewpoints seen a month later; failures are retained.",
                "First-session poses are native per-session estimates, not an independently surveyed map.",
                "This test validates restart localization only; it does not run DAAAM segmentation, native TSDF continuation or closed-loop navigation.",
                "No semantic dynamic masks were available in this test; moving objects can contaminate visual landmarks.",
                "Latency covers query feature extraction, retrieval and PnP; excludes disk image loading and upstream perception.",
            ],
        }
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        print(json.dumps({"report": str(output), "later_session": report["later_session_summary"],
                          "positive_controls": report["positive_control_summary"], "textureless_rejected": blank_test["passed"]}, ensure_ascii=False), flush=True)
        return report
    finally:
        localizer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, default=Path("/home/jialianzheng/daaam-runtime"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/online/localization-validation.json"))
    parser.add_argument("--keyframes", type=int, default=96)
    parser.add_argument("--queries", type=int, default=30)
    parser.add_argument("--retrieval-count", type=int, default=10)
    args = parser.parse_args()
    validate(args.runtime, args.output, keyframe_count=args.keyframes, query_count=args.queries,
             retrieval_count=args.retrieval_count)
