"""Collect per-frame person boxes for the independent activity branch."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
from workspace_paths import PROJECT

PERSON_CLASS = 0
PERSON_WEIGHTS = PROJECT / "daaam-runtime/models/yolo11n.pt"


def person_box(box, score):
    return {
        "class_name": "person",
        "bbox_xyxy": [round(float(value)) for value in box],
        "confidence": float(score),
        "description": "person",
    }


def write_person_frame(stream, frame, people):
    if people:
        stream.write(json.dumps({"frame_index": frame, "humans": people}) + "\n")


def person_boxes(detections):
    return [
        person_box(row["box"], row["conf"])
        for row in detections
        if row["cls"] == "person"
    ]


def scan_people(
    dataset: Path, output: Path, device: str, *, batch_size: int = 12
) -> dict:
    """Recover the activity input for an existing v4 run from the original RGB."""
    from ultralytics import YOLO

    if batch_size < 1:
        raise ValueError("batch size must be positive")
    started = time.monotonic()
    model = YOLO(str(PERSON_WEIGHTS))
    timestamps = json.loads((dataset / "timestamps.json").read_text(encoding="utf-8"))
    frame_count = len(timestamps)

    def read_frame(frame):
        path = dataset / "rgb" / f"{frame:06d}.png"
        rgb = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if rgb is None:
            raise OSError(f"Missing RGB frame {path}")
        return rgb

    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    frames_with_people = 0
    people_count = 0
    with (
        ThreadPoolExecutor(max_workers=4) as pool,
        temporary.open("w", encoding="utf-8") as stream,
    ):
        frame_batches = iter(range(0, frame_count, batch_size))
        start = next(frame_batches, None)
        if start is not None:
            pending = [
                pool.submit(read_frame, frame)
                for frame in range(min(batch_size, frame_count))
            ]
        while start is not None:
            images = [job.result() for job in pending]
            next_start = next(frame_batches, None)
            if next_start is not None:
                pending = [
                    pool.submit(read_frame, frame)
                    for frame in range(
                        next_start, min(next_start + batch_size, frame_count)
                    )
                ]
            results = model.predict(
                images,
                classes=[PERSON_CLASS],
                conf=0.35,
                imgsz=640,
                device=device,
                verbose=False,
            )
            for frame, result in enumerate(results, start=start):
                boxes = result.boxes
                people = [
                    person_box(box, score)
                    for box, score in zip(boxes.xyxy.tolist(), boxes.conf.tolist())
                ]
                write_person_frame(stream, frame, people)
                frames_with_people += bool(people)
                people_count += len(people)
            done = start + len(images)
            if done % 600 < batch_size or done == frame_count:
                print(
                    f"People scan {done}/{frame_count}, {frames_with_people} frames with detections",
                    flush=True,
                )
            start = next_start
    temporary.replace(output)
    return {
        "frames": frame_count,
        "frames_with_people": frames_with_people,
        "person_boxes": people_count,
        "wall_s": round(time.monotonic() - started, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    print(json.dumps(scan_people(args.dataset, args.output, args.device)))
