#!/usr/bin/env python3
"""Replay the single-session activity branches using a v4 run's map poses."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from activity import common
from workspace_paths import PROJECT

DEFAULT_DATASET = (
    PROJECT / "daaam-runtime/multi-session-20261031/datasets/20260827_151638"
)
DEFAULT_VLM = "http://127.0.0.1:8799/v1/chat/completions"
IDENTITY = np.eye(4)


def read_inputs(dataset, run_dir):
    timestamps = json.loads((dataset / "timestamps.json").read_text(encoding="utf-8"))
    camera = json.loads((dataset / "camera_info.json").read_text(encoding="utf-8"))
    poses_path = run_dir / "poses.ndjson"
    pose_data = poses_path.read_bytes()
    poses = np.full((len(timestamps), 4, 4), np.nan)
    seen = set()
    for line in pose_data.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        frame = row["frame_idx"]
        if type(frame) is not int or not 0 <= frame < len(poses) or frame in seen:
            raise ValueError(f"Invalid or repeated frame {frame} in {poses_path}")
        seen.add(frame)
        if row["status"] != "localized":
            continue
        pose = np.asarray(row["pose"], dtype=float)
        if (
            pose.shape != (4, 4)
            or not np.isfinite(pose).all()
            or not np.allclose(pose[3], IDENTITY[3])
        ):
            raise ValueError(
                f"Invalid localized pose for frame {frame} in {poses_path}"
            )
        poses[frame] = pose
    if not seen:
        raise ValueError(f"No frame records in {poses_path}")

    localized = np.isfinite(poses).all(axis=(1, 2))
    coverage = {
        "dataset_frames": len(timestamps),
        "processed_frames": len(seen),
        "localized_frames": int(localized.sum()),
        "processed_frames_without_pose": len(seen) - int(localized.sum()),
        "pose_sha256": hashlib.sha256(pose_data).hexdigest(),
    }
    first, end = min(seen), max(seen) + 1
    if first or end != len(timestamps):
        coverage.update(processed_frame_start=first, processed_frame_end_exclusive=end)
    dataset_values = (
        timestamps,
        poses,
        np.asarray(camera["intrinsics"], dtype=float),
        camera["width"],
        camera["height"],
    )
    return dataset_values, localized, coverage


def write_localized_humans(
    source, target, localized, *, frame_range=None, scoped_target=None
):
    """Keep original frame numbers and leave the unfiltered observations intact."""
    if source.resolve() == target.resolve():
        raise ValueError(
            "Person observations and filtered log must use different files"
        )
    seen = set()
    retained = []
    in_scope = []
    for line in source.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        frame = row["frame_index"]
        if type(frame) is not int or not 0 <= frame < len(localized) or frame in seen:
            raise ValueError(
                f"Invalid or repeated person observation frame {frame} in {source}"
            )
        seen.add(frame)
        if frame_range is not None and frame not in frame_range:
            continue
        in_scope.append(line)
        if localized[frame]:
            retained.append(line)
    target.write_text("".join(line + "\n" for line in retained), encoding="utf-8")
    counts = {
        "person_observation_frames": len(in_scope),
        "person_observation_frames_without_pose": len(in_scope) - len(retained),
    }
    if len(in_scope) != len(seen):
        if scoped_target is None or scoped_target.resolve() == source.resolve():
            raise ValueError(
                "Scoped and raw person observation logs must use different files"
            )
        scoped_target.write_text(
            "".join(line + "\n" for line in in_scope), encoding="utf-8"
        )
        counts["person_observation_frames_outside_range"] = len(seen) - len(in_scope)
    return counts


@contextmanager
def v4_dataset(module, dataset, values):
    """Inject verified v4 poses into a Stage 4 branch without reading native poses."""
    original_reader = module.read_dataset

    def read_dataset(requested_dataset, transform):
        if requested_dataset.resolve() != dataset or not np.allclose(
            transform, IDENTITY
        ):
            raise ValueError(
                "Single-session replay requires this v4 dataset and an identity map_v1 transform"
            )
        return values

    module.read_dataset = read_dataset
    try:
        yield
    finally:
        module.read_dataset = original_reader


@contextmanager
def guard_vehicle_projection(module):
    original = module.project_vehicle_world

    def project(dataset, frame, box, intrinsics, pose, **kwargs):
        if not np.isfinite(pose).all():
            return None, None
        return original(dataset, frame, box, intrinsics, pose, **kwargs)

    module.project_vehicle_world = project
    try:
        yield
    finally:
        module.project_vehicle_world = original


def record_humans(args, dataset_values, localized, provenance, common):
    from activity import human_events as humans
    source = args.humans_log
    filtered_log = args.output / "humans-localized.jsonl"
    scoped_log = args.output / "humans-in-scope.jsonl"
    counts = write_localized_humans(
        source,
        filtered_log,
        localized,
        frame_range=range(args.frame_start, args.frame_end_exclusive),
        scoped_target=scoped_log,
    )
    if counts.get("person_observation_frames_outside_range"):
        args = argparse.Namespace(**{**vars(args), "humans_log": scoped_log})
    with v4_dataset(humans, args.dataset, dataset_values):
        review = humans.review(args)
        review.update(
            provenance,
            input_humans_log=str(source),
            localized_humans_log=str(filtered_log),
        )
        review["counts"].update(counts)
        common.write_json(args.output / "human-review.json", review)
        result = humans.associate(args)
    result.update(provenance)
    common.write_json(args.output / "human-events.json", result)


def record_vehicles(args, dataset_values, provenance, common):
    from activity import build_vehicle_motion_events as scanner
    from activity import vehicle_events as vehicles
    with (
        v4_dataset(vehicles, args.dataset, dataset_values),
        guard_vehicle_projection(scanner),
    ):
        result = vehicles.run(args)
    result.update(provenance)
    common.write_json(args.output / "vehicle-events.json", result)


def combine(args, provenance, common):
    people = common.read_json(args.output / "human-events.json")
    human_review = common.read_json(args.output / "human-review.json")
    vehicles = common.read_json(args.output / "vehicle-events.json")
    for result in (people, human_review, vehicles):
        if (
            result["session_id"] != args.session_id
            or (PROJECT / result["dataset"]).resolve() != args.dataset.resolve()
            or result.get("coverage") != provenance["coverage"]
        ):
            raise ValueError(
                "Activity branch artifacts came from different sessions or v4 poses"
            )
    events = sorted(
        people["events"] + vehicles["events"],
        key=lambda event: (event["event_time_s"], event["event_id"]),
    )
    if len({event["event_id"] for event in events}) != len(events):
        raise ValueError("Duplicate single-session activity event IDs")
    human_candidates = human_review["candidates"]
    vehicle_candidates = vehicles["candidates"]
    pending = people.get("pending_human_event_candidates", [])
    counts = Counter(
        human_activity=0, human_object_interaction=0, dynamic_object_motion=0
    )
    counts.update(event["event_type"] for event in events)
    counts.update(
        human_candidates=len(human_candidates),
        vehicle_candidates=len(vehicle_candidates),
        pending_human_event_candidates=len(pending),
        human_observation_frames_without_pose=human_review["counts"][
            "person_observation_frames_without_pose"
        ],
        human_events_without_pose=sum(
            event["position_m"] is None for event in people["events"] + pending
        ),
    )
    result = {
        **provenance,
        "session_id": args.session_id,
        "dataset": common.workspace_path(args.dataset),
        "T_master_from_session": IDENTITY.tolist(),
        "counts": dict(counts),
        "events": events,
        "human_candidates": human_candidates,
        "vehicle_candidates": vehicle_candidates,
        "pending_human_event_candidates": pending,
    }
    common.write_json(args.output / "events.json", result)
    return result


def run_activity_events(
    run_dir: Path,
    dataset: Path,
    *,
    humans_log: Path | None = None,
    device: str | None = None,
    output: Path | None = None,
    vlm_url: str = DEFAULT_VLM,
    branch: str = "all",
    strict: bool = False,
    session_id: str | None = None,
    grounding_dino: Path | None = None,
):
    run_dir = run_dir.resolve()
    dataset = dataset.resolve()
    output = (output or run_dir / "activity").resolve()
    output.mkdir(parents=True, exist_ok=True)
    dataset_values, localized, coverage = read_inputs(dataset, run_dir)
    session_id = session_id or dataset.name
    ledger = run_dir / "memory.sqlite3"
    args = argparse.Namespace(
        session_id=session_id,
        dataset=dataset,
        ledger=ledger,
        output=output,
        humans_log=(humans_log or output / "humans-detected.jsonl").resolve(),
        strict_human_events=strict,
        device=device,
        vlm_url=vlm_url,
        align_json=None,
        evidence_reviews=None,
        episodes=None,
        reuse_scan=False,
        frame_start=coverage.get("processed_frame_start", 0),
        frame_end_exclusive=coverage.get(
            "processed_frame_end_exclusive", coverage["dataset_frames"]
        ),
        grounding_dino=grounding_dino
        or PROJECT / "daaam-runtime/models/grounding-dino-tiny",
    )
    if branch in {"all", "humans"} and not args.humans_log.is_file():
        raise FileNotFoundError(
            f"Per-frame person observation log required: {args.humans_log}"
        )
    provenance = {
        "source": "v4_activity_replay",
        "pose_source": "v4_map_v1_relocalized",
        "coverage": coverage,
    }
    if not np.allclose(common.read_transform(session_id, None, ledger), IDENTITY):
        raise ValueError("The v4 run ledger must be in map_v1 coordinates")
    if branch in {"all", "humans"}:
        record_humans(args, dataset_values, localized, provenance, common)
    if branch in {"all", "vehicles"}:
        record_vehicles(args, dataset_values, provenance, common)
    if branch in {"all", "combine"}:
        return combine(args, provenance, common)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--session-id")
    parser.add_argument("--humans-log", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--grounding-dino", type=Path)
    parser.add_argument("--vlm-url", default=DEFAULT_VLM)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--branch", choices=("all", "humans", "vehicles", "combine"), default="all"
    )
    parser.add_argument("--strict-human-events", dest="strict", action="store_true")
    result = run_activity_events(**vars(parser.parse_args()))
    if result is not None:
        print(json.dumps(result["counts"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
