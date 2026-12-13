"""Adapt exported DAAAM RGB-D and the existing causal tracker to inspection input."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image

from park_memory.live_bridge import intrinsics_matrix, pose_matrix, transform_points, unproject
from park_memory.online_localization import sample_depth


ROOT = Path(__file__).resolve().parents[2]
PHASE2_ID = "20260814_094002"
PHASE2_DATASET = ROOT / "data/processed-recordings" / PHASE2_ID / "droid-dataset"
PHASE1_DATASET = ROOT / "new-system/261130/dataset-1280x720"


def hash_file(path):
    with Path(path).open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def write_json(path, document):
    Path(path).write_text(
        json.dumps(document, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


class RGBDRecording:
    """Frame IDs index the time export, rather than a native object track."""

    def __init__(self, dataset, recording_id):
        self.path = Path(dataset).resolve()
        self.id = recording_id
        self.timestamps = json.loads((self.path / "timestamps.json").read_text())
        if not self.timestamps or any(not math.isfinite(t) for t in self.timestamps) or any(
            b <= a for a, b in zip(self.timestamps, self.timestamps[1:])
        ):
            raise ValueError("RGB-D timestamps must be finite and strictly increasing")
        self.camera_info = self.path / "camera_info.json"
        self.k = intrinsics_matrix(json.loads(self.camera_info.read_text())["intrinsics"])
        self.intrinsics = {
            "fx": float(self.k[0, 0]), "fy": float(self.k[1, 1]),
            "cx": float(self.k[0, 2]), "cy": float(self.k[1, 2]),
        }

    def files(self, frame):
        if type(frame) is not int or not 0 <= frame < len(self.timestamps):
            raise ValueError(f"frame outside recording: {frame}")
        return self.path / "rgb" / f"{frame:06d}.png", self.path / "depth" / f"{frame:06d}.npy"

    def rgbd(self, frame):
        rgb_path, depth_path = self.files(frame)
        with Image.open(rgb_path) as img:
            rgb = np.asarray(img.convert("RGB"))
        depth = np.load(depth_path, allow_pickle=False)
        if rgb.shape[:2] != depth.shape or not np.issubdtype(depth.dtype, np.number):
            raise ValueError(f"invalid aligned RGB-D at frame {frame}")
        return rgb, depth


def _selected(recording, start, stop, step):
    stop = len(recording.timestamps) if stop is None else stop
    if not 0 <= start < stop <= len(recording.timestamps) or step < 1:
        raise ValueError("invalid half-open frame range or step")
    return range(start, stop, step)


def localize_recording(recording, output, *, landmarks, weights, reference_recording_id,
                       start=0, stop=None, device="cuda:0", odometry="droid",
                       bank_coordinate_frame=None, reference_dataset=PHASE1_DATASET,
                       retrieval_count=10, max_features=2048):
    """Localize each chronological input frame. The query pose file is never used."""
    import cv2
    import torch

    from park_memory.online_localization import LearnedLandmarkLocalizer

    indices = _selected(recording, start, stop, 1)
    landmarks = Path(landmarks).resolve(strict=True)
    cv2.setNumThreads(2)
    cv2.setRNGSeed(1729)
    torch.set_num_threads(2)
    # Use the existing snapshot. Its constructor only ensures the table exists.
    # Validate provenance before reading any query frame.
    import sqlite3
    bank_uri = landmarks.as_uri() + "?mode=ro&immutable=1"
    reference = RGBDRecording(reference_dataset, reference_recording_id)
    reference_poses = np.loadtxt(reference.path / "pose/poses.txt").reshape(-1, 4, 4)
    if len(reference_poses) != len(reference.timestamps):
        raise ValueError("reference pose and timestamp count mismatch")
    with closing(sqlite3.connect(bank_uri, uri=True)) as db:
        bank_rows = db.execute(
            "SELECT id, session_id, timestamp, world_T_camera FROM learned_keyframes"
        ).fetchall()
    bank_sessions = {row[1] for row in bank_rows}
    if bank_sessions != {reference_recording_id} or reference_recording_id == recording.id:
        raise ValueError("landmark bank must contain only the earlier reference recording")
    for key, _, timestamp, pose in bank_rows:
        idx = int(key.rsplit(":", 1)[1])
        reference.files(idx)
        if abs(reference.timestamps[idx] - timestamp) > 1e-5 or not np.allclose(
            reference_poses[idx], json.loads(pose), rtol=0, atol=1e-5
        ):
            raise ValueError("landmark bank is not in the frozen dataset's coordinate frame")
    # The upstream constructor opens a writable SQLite handle. Pass a private
    # snapshot so it cannot change the frozen landmark bank during replay.
    with tempfile.TemporaryDirectory(prefix=".localization-", dir=Path(output).resolve().parent) as staging:
        bank_copy = Path(staging) / "landmarks.sqlite3"
        shutil.copyfile(landmarks, bank_copy)
        localizer = LearnedLandmarkLocalizer(
            bank_copy, weights_dir=weights, device=device,
            retrieval_count=retrieval_count, max_features=max_features,
        )
        with closing(localizer):
            rows = _track(localizer, recording, indices, odometry)
    report = {
        "recording_id": recording.id, "reference_recording_id": reference_recording_id,
        "coordinate_frame": bank_coordinate_frame, "algorithm": f"{odometry}+superpoint_lightglue_rgbd_pnp",
        "landmark_bank_sha256": hash_file(landmarks), "query_pose_used": False,
        "reference_pose_sha256": hash_file(reference.path / "pose/poses.txt"),
        "verified_reference_keyframes": len(bank_rows),
        "frames": rows, "status_counts": dict(Counter(row["status"] for row in rows)),
    }
    write_json(output, report)
    return report


def _track(localizer, recording, indices, odometry):
    from park_memory.online_localization import StreamingRGBDTracker

    if odometry == "droid":
        from park_memory.online_droid_odometry import CausalDroidOdometry
        motion = CausalDroidOdometry()
    elif odometry == "lk":
        motion = None
    else:
        raise ValueError("odometry must be droid or lk")
    tracker = StreamingRGBDTracker(localizer, recording.id, odometry=motion)
    rows = []
    for idx in indices:
        rgb, depth = recording.rgbd(idx)
        row = tracker.process(rgb, depth, recording.k, recording.timestamps[idx], idx)
        localization = row["localization"]
        rows.append({
            "frame_id": idx, "timestamp": row["timestamp"],
            "world_T_camera": row["world_T_camera"],
            "status": localization["status"],
            "reason": localization.get("reason"),
            "reference_keyframe": localization.get("reference_keyframe"),
        })
    return rows


def _file_source(source_id, recording_id, capture, available, path, role, root, tier, **fields):
    path = Path(path)
    try:
        relative = path.resolve(strict=True).relative_to(root)
    except ValueError as exc:
        raise ValueError(f"evidence path outside root: {path}") from exc
    return {
        "id": source_id, "kind": "source", "subject": recording_id,
        "capture_start": capture, "capture_end": capture, "available": available,
        "locator": relative.as_posix(), "sha256": hash_file(path), "size_bytes": path.stat().st_size,
        "retention_tier": tier, "availability_status": "retained", "evidence_type": role,
        **fields,
    }


def prepare_segment(recording, *, map_id, coordinate_frame, evidence_root=ROOT,
                    start=0, stop=None, step=1, segment_id=None, localization_path=None, annotations_path=None,
                    detector=None, mobility_reviewer=None):
    """Create the immutable-source input to the engine from recorded data and reviewed IDs.

    An anchor correspondence requires a reviewer-selected pixel plus measured
    depth. Projecting an expected map point back onto its own ray cannot supply
    independent anchor evidence.
    """
    indices = _selected(recording, start, stop, step)
    root = Path(evidence_root).resolve()
    end_time = recording.timestamps[indices.stop - 1]
    localization = {}
    localization_report = None
    if localization_path:
        localization_report = json.loads(Path(localization_path).read_text())
        if (localization_report["recording_id"] != recording.id
                or localization_report.get("coordinate_frame") != coordinate_frame
                or localization_report.get("query_pose_used") is not False):
            raise ValueError("localization provenance or coordinate frame does not match inspection input")
        for row in localization_report["frames"]:
            idx = row["frame_id"]
            recording.files(idx)
            if idx in localization or abs(recording.timestamps[idx] - row["timestamp"]) > 1e-5:
                raise ValueError("duplicate or mismatched localization timestamp")
            localization[idx] = row
        if not localization or max(localization) >= indices.stop:
            raise ValueError("localization report extends beyond the replay segment")
    annotations = json.loads(Path(annotations_path).read_text()) if annotations_path else {}
    if annotations.get("recording_id", recording.id) != recording.id:
        raise ValueError("annotation recording does not match")
    available = annotations.get("available", end_time)
    if not math.isfinite(available) or available < end_time:
        raise ValueError("segment availability predates input")

    def frame_source(idx, role):
        return f"source:{recording.id}:frame-{idx:06d}:{role}"

    token = segment_id or f"{recording.id}:{indices.start}-{indices.stop}:{indices.step}"
    sources, frames, anchor_rows, detections = [], [], [], []
    if localization_path:
        localization_id = f"source:{recording.id}:localization:{hash_file(localization_path)}"
        last_localized_at = recording.timestamps[max(localization)]
        localization_source = _file_source(
            localization_id, recording.id, last_localized_at, last_localized_at, localization_path,
            "localization_report", root, "degraded",
        )
        localization_source["capture_start"] = recording.timestamps[min(localization)]
        sources.append(localization_source)
    if annotations_path:
        review_id = f"source:{recording.id}:review:{hash_file(annotations_path)}"
        sources.append(_file_source(
            review_id, recording.id, end_time, available, annotations_path, "inspection_annotations", root, "crop",
        ))
    else:
        review_id = None
    for idx in indices:
        capture = recording.timestamps[idx]
        rgb_path, depth_path = recording.files(idx)
        for path, role in ((rgb_path, "rgb"), (depth_path, "depth")):
            sources.append(_file_source(
                frame_source(idx, role), recording.id, capture, capture, path, role, root,
                "degraded", frame_id=idx, coordinate_frame=coordinate_frame,
            ))
        row = localization.get(idx)
        pose = pose_matrix(row["world_T_camera"]) if row and row.get("status") == "localized" else None
        if pose is not None:
            frames.append({
                "frame_id": idx, "timestamp": capture, "source_id": frame_source(idx, "rgb"),
                "depth_source_id": frame_source(idx, "depth"), "camera_to_world": pose.tolist(),
                "intrinsics": recording.intrinsics,
            })
        if detector is not None:
            detections.extend(_detect_frame(recording, idx, pose, frame_source, detector, mobility_reviewer))
    localized = {row["frame_id"]: row for row in frames}
    for item in annotations.get("anchors", []):
        idx = item["frame_id"]
        frame = localized.get(idx)
        if frame is None:
            raise ValueError(f"anchor review frame {idx} has no accepted pose")
        if not item.get("reviewer_id"):
            raise ValueError("anchor pixel correspondence requires a reviewer")
        uv = np.asarray([item["pixel"]], dtype=float)
        if uv.shape != (1, 2) or not np.isfinite(uv).all():
            raise ValueError("anchor review needs a finite image pixel")
        depth = np.load(recording.files(idx)[1], allow_pickle=False)
        z = sample_depth(depth, uv)
        if not np.isfinite(z).all():
            raise ValueError(f"anchor review frame {idx} has no valid metric depth")
        world = transform_points(unproject(uv, z, recording.k), pose_matrix(frame["camera_to_world"]))[0]
        anchor_rows.append({
            "anchor_id": item["anchor_id"], "position_m": world.tolist(),
            "source_ids": [frame["source_id"], frame["depth_source_id"], localization_id, review_id],
            "reviewer_id": item["reviewer_id"], "frame_id": idx,
        })

    def source_annotations(key):
        result = []
        for item in annotations.get(key, []):
            item = dict(item)
            if "frame_ids" in item:
                ids = item["frame_ids"]
                if any(idx not in indices for idx in ids):
                    raise ValueError("annotation references an unsampled frame")
                item["source_ids"] = list(dict.fromkeys(
                    item.get("source_ids", []) + [frame_source(idx, "rgb") for idx in ids]
                ))
                item["frame_ids"] = [idx for idx in ids if idx in localized]
            if key == "absence_checks":
                views = item.get("views", [])
                ids = [view["frame_id"] for view in views]
                if any(idx not in indices for idx in ids):
                    raise ValueError("absence annotation references an unsampled frame")
                item["source_ids"] = list(dict.fromkeys(
                    item.get("source_ids", []) + [frame_source(idx, "rgb") for idx in ids]
                ))
                item["views"] = [view for view in views if view["frame_id"] in localized]
                if len(views) > len(item["views"]):
                    item["unlocalized_frame_ids"] = [idx for idx in ids if idx not in localized]
            for name in ("review", "motion_review", "reid_review"):
                if name in item and review_id:
                    item[name] = dict(item[name], source_ids=[review_id])
            if "trajectory" in item:
                trajectory = []
                for point in item["trajectory"]:
                    point = dict(point)
                    idx = point.pop("frame_id", None)
                    if idx is not None:
                        if idx not in localized:
                            raise ValueError("trajectory point requires a sampled localized frame")
                        point["timestamp"] = recording.timestamps[idx]
                        point["source_ids"] = [frame_source(idx, "rgb"), frame_source(idx, "depth")]
                    trajectory.append(point)
                item["trajectory"] = trajectory
            result.append(item)
        return result

    return {
        "id": token, "recording_id": recording.id, "map_id": map_id, "available": available,
        "source_records": sources, "anchors": anchor_rows, "frames": frames,
        "coordinate_frame": coordinate_frame,
        "observations": source_annotations("observations") + detections,
        "passages": source_annotations("passages"),
        "proposals": source_annotations("proposals"),
        "absence_checks": source_annotations("absence_checks"),
        "localization_version": localization_report["algorithm"] if localization_report else "not_supplied",
    }


def _detect_frame(recording, idx, pose, frame_source, detector, reviewer):
    from object_quality import rgbd_position

    rgb, depth = recording.rgbd(idx)
    result = detector.detect_instances(rgb, reviewer=reviewer)
    rgb_id, depth_id = frame_source(idx, "rgb"), frame_source(idx, "depth")
    rows = []
    for index, human in enumerate(result["humans"]):
        rows.append({
            **human, "id": f"person:{idx}:{index}", "kind": "human", "source_ids": [rgb_id],
            "action": "画面中出现人员",
        })
    for index, obj in enumerate(result["objects"]):
        fields = {key: value for key, value in obj.items() if key != "mask"}
        position = rgbd_position(obj["mask"], depth, recording.k, pose) if pose is not None else None
        rows.append({
            **fields, "id": f"object:{idx}:{index}", "position_m": position,
            "source_ids": [rgb_id, depth_id], "frame_ids": [idx] if pose is not None else [],
        })
    return rows
