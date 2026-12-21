"""Bounded, ordered RGB vehicle worker shared by patrol and evidence replay."""

from __future__ import annotations

import json
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from vehicle_passages import VehiclePassages, vehicle_boxes
from workspace_paths import PROJECT


def vehicle_weights():
    custom = os.environ.get("PARK_VEHICLE_MODEL")
    if custom:
        p = Path(custom)
        if not p.is_file():
            raise FileNotFoundError(p)
        return p
    for root in (PROJECT, PROJECT / "archive-backup"):
        p = (
            root
            / "new-system/261202-gaijin/261210-park-memory-v2/models/yolo11m-seg.pt"
        )
        if p.is_file():
            return p
    return PROJECT / "daaam-runtime/models/yolo11n.pt"


class VehicleWorker:
    """Consume completed jobs on the map thread. Never skip a frame on overload."""

    def __init__(
        self, sid, dataset, k, width, height, device, out, interval=2.5, detector=None
    ):
        self.tracker = VehiclePassages(sid, dataset, k, width, height)
        self.interval = interval
        self.model = None
        self.device = device
        self.weights = vehicle_weights()
        self.detect = detector or self._detect
        self.output = Path(out) / "vehicles-detected.jsonl"
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vehicles")
        self.pending = deque()
        self.last = None
        self.last_sent = None
        self.detections = {}
        self.stats = {
            "frames": 0,
            "boxes": 0,
            "model": self.weights.name,
            "imgsz": 1280,
        }
        self.events = []

    def __enter__(self):
        self.file = self.output.with_suffix(".tmp").open("w", encoding="utf-8")
        return self

    def _detect(self, bgr):
        if self.model is None:
            from ultralytics import YOLO
            from ultralytics.cfg import DEFAULT_CFG_DICT

            self.model = YOLO(str(self.weights))
            self.precision = {}
            if str(self.device).startswith("cuda"):
                self.precision = (
                    {"quantize": 16}
                    if "quantize" in DEFAULT_CFG_DICT
                    else {"half": True}
                )
        prediction = self.model.predict(
            bgr,
            imgsz=1280,
            conf=0.075,
            iou=0.6,
            classes=[1, 2, 3, 5, 7],
            device=self.device,
            verbose=False,
            **self.precision,
        )[0]
        return vehicle_boxes(
            [
                {
                    "class_name": prediction.names[int(cid)],
                    "confidence": round(score, 5),
                    "bbox_xyxy": [round(x, 2) for x in box],
                }
                for *box, score, cid in prediction.boxes.data.cpu().tolist()
            ]
        )

    def prepare(self, bgr):
        """Start the RGB-only job while the map thread detects people."""
        return self.executor.submit(self.detect, bgr)

    def submit(self, idx, ts, pose, bgr, *, prepared=None):
        if self.last is not None and (idx <= self.last[0] or ts <= self.last[1]):
            raise ValueError("Vehicles require strictly chronological observations")
        self.last = idx, ts
        future = prepared if prepared is not None else self.prepare(bgr)
        self.pending.append((idx, ts, pose, future))
        while self.pending and (self.pending[0][-1].done() or len(self.pending) >= 6):
            self._consume()

    def _consume(self):
        idx, ts, pose, future = self.pending.popleft()
        boxes = future.result()
        if boxes:
            self.detections[idx] = boxes
        self.file.write(
            json.dumps({"frame_index": idx, "vehicles": boxes}, separators=(",", ":"))
            + "\n"
        )
        self.stats["frames"] += 1
        self.stats["boxes"] += len(boxes)
        self.tracker.observe(idx, ts, None if pose is None else np.asarray(pose), boxes)
        if self.last_sent is None or ts - self.last_sent >= self.interval:
            self.events = self.tracker.events()
            self.last_sent = ts
            self.file.flush()

    def __exit__(self, exc, *_):
        try:
            if not exc:
                while self.pending:
                    self._consume()
                self.events = self.tracker.events(final=True)
        finally:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.file.close()
        if not exc:
            self.output.with_suffix(".tmp").replace(self.output)
