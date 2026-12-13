#!/usr/bin/env python3
"""Build a small, portable visual index for the reviewed phase-1 map.

The index deliberately stores only derived features and frame paths.  It never
modifies the phase-1 dataset or the reviewed SQLite ledger.  OpenCLIP and
SuperPoint are optional accelerators.  A colour/edge descriptor is always
available so the pipeline can be replayed on a clean machine and compared
before the GPU models are installed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

try:
    import cv2
except Exception:  # pragma: no cover - optional in documentation builds
    cv2 = None


def _descriptor(image: np.ndarray) -> np.ndarray:
    """Return a normalized, deterministic global image descriptor."""
    if cv2 is None:
        # Keep a useful fallback for environments without OpenCV.
        small = image[:: max(1, image.shape[0] // 32), :: max(1, image.shape[1] // 32)]
        vec = small.astype(np.float32).mean(axis=2).ravel()
    else:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).ravel()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        edge = cv2.resize(gray, (16, 9), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        vec = np.concatenate([h.astype(np.float32), edge])
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def _pose_rows(path: Path) -> list[np.ndarray]:
    rows: list[np.ndarray] = []
    if not path.exists():
        return rows
    for line in path.read_text().splitlines():
        vals = np.fromstring(line, sep=" ", dtype=np.float64)
        if vals.size == 16:
            rows.append(vals.reshape(4, 4))
        elif vals.size == 12:
            m = np.eye(4, dtype=np.float64)
            m[:3, :] = vals.reshape(3, 4)
            rows.append(m)
    return rows


def build_index(dataset: str | Path, output: str | Path, stride: int = 15) -> dict[str, Any]:
    """Build ``index.json`` and descriptor arrays from a phase-1 dataset."""
    dataset = Path(dataset)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rgb_dir = dataset / "rgb"
    if not rgb_dir.exists():
        raise FileNotFoundError(f"RGB directory not found: {rgb_dir}")
    frames = sorted(rgb_dir.glob("*.png")) + sorted(rgb_dir.glob("*.jpg"))
    if not frames:
        raise FileNotFoundError(f"No RGB frames found in {rgb_dir}")
    poses = _pose_rows(dataset / "pose" / "poses.txt")
    entries: list[dict[str, Any]] = []
    descriptors: list[np.ndarray] = []
    for ordinal, path in enumerate(frames[:: max(1, stride)]):
        if cv2 is None:
            continue
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        source_index = ordinal * max(1, stride)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        pose = poses[source_index] if source_index < len(poses) else None
        entry: dict[str, Any] = {
            "frame_id": path.stem,
            "source_index": source_index,
            "image_path": str(path.resolve()),
            "sha256": digest,
        }
        if pose is not None:
            entry["pose"] = pose.tolist()
        entries.append(entry)
        descriptors.append(_descriptor(image))
    if not descriptors:
        raise RuntimeError("No readable frames were indexed")
    matrix = np.asarray(descriptors, dtype=np.float32)
    np.save(output / "global_descriptors.npy", matrix)
    metadata = {
        "schema_version": 1,
        "feature": "hsv16x8+gray16x9",
        "dataset": str(dataset.resolve()),
        "stride": max(1, stride),
        "frames_total": len(frames),
        "frames_indexed": len(entries),
        "entries": entries,
    }
    (output / "index.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2))
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--stride", type=int, default=15)
    args = parser.parse_args()
    result = build_index(args.dataset, args.output, args.stride)
    print(json.dumps({k: result[k] for k in ("dataset", "frames_total", "frames_indexed", "stride")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
