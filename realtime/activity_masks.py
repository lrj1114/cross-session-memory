#!/usr/bin/env python3
"""Save lossless masks and visual evidence for single-session replay events."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from workspace_paths import PROJECT

MODELS = PROJECT / "daaam-runtime/models"
COLORS = {"human": (197, 63, 210), "vehicle": (220, 190, 24), "motion": (24, 138, 255)}
FRAME_ROLES = ("start", "mid", "end")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def person_boxes(path: Path) -> dict[int, list]:
    with path.open(encoding="utf-8") as stream:
        return {
            row["frame_index"]: [person["bbox_xyxy"] for person in row["humans"]]
            for row in map(json.loads, stream)
        }


def event_frames(
    events: dict, human: dict, vehicle: dict
) -> tuple[dict[str, set[int]], dict[int, list]]:
    session = events["session_id"]
    if any(report["session_id"] != session for report in (human, vehicle)):
        raise ValueError("Activity and mask reports must belong to the same session")

    groups = {}
    for row in human["candidates"]:
        groups[f"event:{session}:{row['id']}"] = {*row["evidence_frames"], row["frame"]}
    vehicle_boxes = defaultdict(list)
    for row in vehicle["candidates"]:
        event_id = (
            f"event:{session}:vehicle:{row['frame_start']:06d}-{row['frame_end']:06d}"
        )
        groups[event_id] = {row[f"frame_{role}"] for role in FRAME_ROLES}
        for role in FRAME_ROLES:
            vehicle_boxes[row[f"frame_{role}"]].append(row[f"box_{role}"])
    for row in [*events["events"], *events.get("pending_human_event_candidates", [])]:
        frames = groups.setdefault(row["event_id"], set())
        evidence = row.get("metadata", {}).get("evidence_frames")
        if evidence is not None:
            frames.update(evidence)
        elif not frames:
            for path in row["evidence_paths"]:
                stem = Path(path).stem
                if stem.isdecimal():
                    frames.add(int(stem))
    return groups, dict(vehicle_boxes)


def build_segmenter(weights: Path, device: str):
    from activity.object_quality import OpenVocabularySAM2

    return OpenVocabularySAM2(
        MODELS / "grounding-dino-tiny", weights, device=device
    )._segment


def read_motion_mask(path: Path, shape: tuple[int, int]) -> np.ndarray:
    pixels = np.fromfile(path, dtype=np.uint8)
    if pixels.size != shape[0] * shape[1]:
        raise ValueError(f"Motion mask dimensions do not match the frame: {path}")
    return pixels.reshape(shape) != 0


def localized_frames(path: Path) -> set[int]:
    with path.open(encoding="utf-8") as stream:
        return {
            row["frame_idx"]
            for row in map(json.loads, stream)
            if row["status"] == "localized" and np.isfinite(row["pose"]).all()
        }


def evidence_images(
    output: Path,
    frame: int,
    image: np.ndarray,
    masks: dict[str, np.ndarray | None],
) -> dict:
    files = {"frame": frame}
    overlay = image.copy()
    for kind, mask in masks.items():
        filename = None
        if mask is not None:
            filename = f"{frame:06d}-{kind}.png"
            if not cv2.imwrite(str(output / filename), mask.astype(np.uint8) * 255):
                raise OSError(f"Cannot write {filename}")
            overlay[mask] = (
                0.52 * overlay[mask] + 0.48 * np.array(COLORS[kind])
            ).astype(np.uint8)
        files[f"{kind}_mask"] = filename
        files[f"{kind}_pixels"] = None if mask is None else int(mask.sum())
    motion = masks["motion"]
    for kind in ("human", "vehicle"):
        mask = masks[kind]
        files[f"{kind}_motion_pixels"] = (
            None if mask is None else int((mask & motion).sum())
        )
    filename = f"{frame:06d}-overlay.jpg"
    if not cv2.imwrite(str(output / filename), overlay, [cv2.IMWRITE_JPEG_QUALITY, 88]):
        raise OSError(f"Cannot write {filename}")
    files["preview"] = filename
    return files


def mask_union(
    masks: list[np.ndarray],
    boxes: list,
    shape: tuple[int, int],
) -> np.ndarray | None:
    if not boxes:
        return None
    combined = np.zeros(shape, dtype=bool)
    height, width = shape
    for mask, box in zip(masks, boxes, strict=True):
        x0, y0, x1, y1 = np.clip(
            np.asarray(box, dtype=int), 0, [width, height, width, height]
        )
        binary = np.asarray(mask, dtype=bool)
        if binary.shape != shape:
            raise ValueError("SAM mask dimensions do not match the frame")
        combined[y0:y1, x0:x1] |= binary[y0:y1, x0:x1]
    return combined


def collect_masks(args) -> dict:
    events = read_json(args.events)
    human = read_json(args.human_review)
    vehicle = read_json(args.vehicle_review)
    group_frames, vehicles = event_frames(events, human, vehicle)
    timestamps = read_json(args.dataset / "timestamps.json")
    camera = read_json(args.dataset / "camera_info.json")
    shape = camera["height"], camera["width"]
    selected = sorted({frame for frames in group_frames.values() for frame in frames})
    if selected and (selected[0] < 0 or selected[-1] >= len(timestamps)):
        raise ValueError("Event evidence frame is outside this recording")

    humans_log = args.humans_log or PROJECT / human["humans_log"]
    people = person_boxes(humans_log)
    motion_root = args.motion_masks
    motion_report = read_json(motion_root / "report.json")
    if (motion_report["height"], motion_report["width"], motion_report["frames"]) != (
        *shape,
        len(timestamps),
    ):
        raise ValueError(
            "RGB-D mask dimensions or frame count do not match this recording"
        )
    first = motion_report.get("processed_frame_start", 0)
    end = motion_report.get("processed_frame_end_exclusive", len(timestamps))
    if selected and (selected[0] < first or selected[-1] >= end):
        raise ValueError("Event evidence is outside the processed motion mask interval")
    motion_pose_source = motion_report.get("pose_source")
    poses = localized_frames(Path(motion_pose_source)) if motion_pose_source else None
    args.output.mkdir(parents=True, exist_ok=True)
    masks_for_frame = {}
    segment = None
    for frame in selected:
        image_path = args.dataset / "rgb" / f"{frame:06d}.png"
        image = cv2.imread(str(image_path))
        if image is None or image.shape[:2] != shape:
            raise ValueError(f"Missing or incompatible event RGB frame: {image_path}")
        human_boxes = people.get(frame, [])
        vehicle_boxes = vehicles.get(frame, [])
        box_prompts = human_boxes + vehicle_boxes
        if box_prompts:
            if segment is None:
                segment = build_segmenter(args.sam_weights, args.device)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            instance_masks = segment(rgb, box_prompts)
        else:
            instance_masks = []
        split = len(human_boxes)
        motion_path = motion_root / f"{int(float(timestamps[frame]) * 1e9)}.bin"
        evidence = evidence_images(
            args.output,
            frame,
            image,
            {
                "motion": read_motion_mask(motion_path, shape),
                "human": mask_union(instance_masks[:split], human_boxes, shape),
                "vehicle": mask_union(instance_masks[split:], vehicle_boxes, shape),
            },
        )
        if poses is not None:
            reference = int(
                np.searchsorted(
                    timestamps, timestamps[frame] - motion_report["lag_s"], side="right"
                )
                - 1
            )
            evidence["motion_reference_frame"] = reference if reference >= 0 else None
            evidence["motion_pose_pair_available"] = bool(
                frame in poses
                and reference in poses
                and 0.18 <= timestamps[frame] - timestamps[reference] <= 0.8
            )
        masks_for_frame[frame] = evidence

    result = {
        "session_id": events["session_id"],
        "frames": len(selected),
        "mask_sources": {
            "human": "sam2_regenerated",
            "vehicle": "sam2_regenerated",
            "motion": "v4_rgbd_motion_gate"
            if motion_pose_source
            else "legacy_rgbd_motion_gate",
        },
        "source_files": {
            "humans_log": str(humans_log.resolve()),
            "sam_weights": str(args.sam_weights.resolve()),
            "motion_report": str((motion_root / "report.json").resolve()),
            "human_review": str(args.human_review.resolve()),
            "vehicle_review": str(args.vehicle_review.resolve()),
        },
        "motion_report": {
            field: motion_report[field]
            for field in (
                "pose_source",
                "frames_with_pose_pair",
                "frames_with_motion_evidence",
                "lag_s",
            )
            if field in motion_report
        },
        "by_event": {
            key: [masks_for_frame[frame] for frame in sorted(frames)]
            for key, frames in group_frames.items()
        },
    }
    temporary = args.output / ".index.tmp"
    temporary.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(args.output / "index.json")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in (
        "dataset",
        "events",
        "human-review",
        "vehicle-review",
        "motion-masks",
        "output",
    ):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--humans-log", type=Path)
    parser.add_argument("--sam-weights", type=Path, default=MODELS / "sam2/sam2.1_b.pt")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    result = collect_masks(args)
    print(f"Saved mask evidence for {result['frames']} frames in {args.output}")


if __name__ == "__main__":
    main()
