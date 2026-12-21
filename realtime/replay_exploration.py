"""Run the causal exploration observer on recorded live relocalizer decisions."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from exploration import ExplorationTracker
from rgbd_io import load_color


def _rows(path):
    with path.open() as f:
        return [json.loads(row) for row in f]


def live_records(source):
    """Restore decisions at their original delivery frame for an ordered replay."""
    rows = _rows(source / "poses_live.ndjson")
    if any(row["frame_idx"] != i for i, row in enumerate(rows)):
        raise ValueError("non-contiguous live pose stream")
    # The final file is authoritative for the release frame. Never feed
    # an older observer's own exploration corrections back into a replay.
    for row in rows:
        row.pop("backfilled", None)
    final = _rows(source / "poses.ndjson")
    if not rows or len(final) != len(rows):
        raise ValueError("incomplete pose stream")
    for index, item in enumerate(final):
        if item["frame_idx"] != index:
            raise ValueError("non-contiguous final pose stream")
        when = item.get("recovered_at_frame")
        if when is None:
            if rows[index]["pose"] != item["pose"]:
                raise ValueError("pose correction missing its release frame")
            continue
        i = item["frame_idx"]
        if (type(when) is not int or not 0 <= i < when < len(rows)
                or rows[i]["pose"] is not None or item["pose"] is None):
            raise ValueError("invalid recorded backfill")
        if item["method"] == "exploration_backfill":
            continue
        rows[when].setdefault("backfilled", []).append(item)
    return rows


def replay(dataset, source, output, map_index, device="cuda:0"):
    from relocalizer import OnlineRelocalizer

    timestamps = json.loads((dataset / "timestamps.json").read_text())
    records = live_records(source)
    if (len(records) != len(timestamps)
            or timestamps != json.loads((source / "timestamps.json").read_text())):
        raise ValueError("recorded poses do not correspond to this RGB-D stream")
    manifest = json.loads((map_index / "manifest.json").read_text())
    selected = manifest.get("map_revision", manifest["map_version"])
    if (source / "runtime.json").is_file():
        stored = json.loads((source / "runtime.json").read_text())
        expected = stored.get("exploration", {}).get("parent_revision")
        if expected is not None and selected != expected:
            raise ValueError("replay requires the original input map revision")
    ids = set(manifest["keyframe_indices"])
    if any(r.get("matched_kf") is not None and r["matched_kf"] not in ids for r in records):
        raise ValueError("recorded landmark references do not match this map")
    masks = source / "dynamic_boxes.ndjson"
    inputs = _rows(masks) if masks.exists() else None
    if inputs is not None and (len(inputs) != len(records)
                               or any(r["frame_idx"] != i for i, r in enumerate(inputs))):
        raise ValueError("dynamic exclusions out of sync")
    camera = json.loads((dataset / "camera_info.json").read_text())
    loc = OnlineRelocalizer(map_index, device_str=device, query_camera=camera)
    tracker = ExplorationTracker(loc, output, dataset.name, map_index)
    output_rows = []
    start = time.perf_counter()
    with (output / "poses_live.ndjson").open("x") as f:
        for i, rec in enumerate(records):
            boxes = inputs[i]["dynamic_boxes"] if inputs is not None else None
            tracker.observe(rec, None, None, timestamps[i], dynamic_boxes=boxes,
                            load_images=lambda i=i: _read(dataset, i))
            for item in rec.pop("backfilled", []):
                j = item["frame_idx"]
                if not 0 <= j < i or output_rows[j]["pose"] is not None:
                    raise ValueError(f"duplicate pose for frame {j}")
                item["elapsed_ms"] = output_rows[j]["elapsed_ms"]
                output_rows[j] = item
            output_rows.append(rec)
            f.write(json.dumps(rec) + "\n")
    result = tracker.finish()
    elapsed = time.perf_counter() - start
    with (output / "poses.ndjson").open("x") as f:
        for row in output_rows:
            f.write(json.dumps(row) + "\n")
    (output / "timestamps.json").write_text(json.dumps(timestamps))
    metrics = dict(stage="exploration-replay", source=str(source.resolve()), pose_reuse=True,
                   session_id=dataset.name, dataset=str(dataset.resolve()), wall_s=elapsed,
                   map_index=str(map_index.resolve()),
                   frames=len(records), live=sum(r["pose"] is not None for r in records),
                   localized=sum(r["pose"] is not None for r in output_rows),
                   dynamic_boxes=str(masks.resolve()) if inputs is not None else None,
                   exploration=result)
    (output / "runtime.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


def _read(dataset, i):
    rgb = load_color(dataset / "rgb" / f"{i:06d}.png")[1]
    return rgb, np.load(dataset / "depth" / f"{i:06d}.npy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--map-index", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    cv2.setNumThreads(2)
    print(json.dumps(replay(**vars(parser.parse_args())), ensure_ascii=False, indent=2))
