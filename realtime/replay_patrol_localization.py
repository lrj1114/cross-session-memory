#!/usr/bin/env python3
"""Replay RGB-D + same-frame boxes. No pose, map labels or trajectories from offline SLAM.

Use --reference-src for an unmodified localization-only snapshot. The normal
mode extends only the input map, then carries its revision into the next run.
With --staged, reconstruct a first pass's causal stream to evaluate exploration
without changing a single detector box or re-running the GPU pose estimator.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from dynamic_occlusion import DynamicBoxFilter
from rgbd_io import load_color

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"


def read(path):
    return json.loads(path.read_bytes())


def encode(obj):
    return json.dumps(obj, allow_nan=False, separators=(",", ":")) + "\n"


def read_pair(folder, i):
    rgb = load_color(folder / "rgb" / f"{i:06}.png")[1]
    return rgb, np.load(folder / "depth" / f"{i:06}.npy", allow_pickle=False)


def stream(folder, n):
    with ThreadPoolExecutor(max_workers=3) as pool:
        ahead = {i: pool.submit(read_pair, folder, i) for i in range(min(n, 4))}
        for i in range(n):
            pair = ahead.pop(i).result()
            if i + 4 < n:
                ahead[i + 4] = pool.submit(read_pair, folder, i + 4)
            yield i, *pair


def detections(path, name, n, *, dense=False):
    result = {}
    last = -1
    with path.open() as source:
        for row in map(json.loads, source):
            i = row["frame_index"]
            if not last < i < n:
                raise ValueError(f"Unordered detection at {path} frame {i}")
            result[i] = row[name]
            last = i
    if dense and len(result) != n:
        raise ValueError(f"Incomplete frame coverage in {path}")
    return result


def restore_pass(folder, timestamps):
    """Release prior backfills only at their actual recovery frame."""
    if read(folder / "timestamps.json") != timestamps:
        raise ValueError("Timeline mismatch in staged replay")
    with (folder / "poses_live.ndjson").open() as f:
        live = list(map(json.loads, f))
    with (
        (folder / "poses.ndjson").open() as f,
        (folder / "dynamic_boxes.ndjson").open() as b,
    ):
        boxes = []
        for i, (row, item, box, _) in enumerate(
            zip(live, map(json.loads, f), map(json.loads, b), timestamps, strict=True)
        ):
            if any(r["frame_idx"] != i for r in (row, item, box)):
                raise ValueError("Mismatched staged frame index")
            boxes.append(box["dynamic_boxes"])
            if row["pose"] != item["pose"]:
                at = item.get("recovered_at_frame", -1)
                if row["pose"] is not None or not i < at < len(live):
                    raise ValueError("Invalid recovery in staged replay")
                live[at].setdefault("backfilled", []).append(item)
    return live, boxes


def integrate(previous, rec):
    i = len(previous)
    if rec["frame_idx"] != i:
        raise ValueError(f"Unexpected frame index, expected {i}")
    for item in rec.pop("backfilled", ()):
        j = item["frame_idx"]
        if (
            not 0 <= j < i
            or previous[j]["pose"] is not None
            or item["recovered_at_frame"] != i
            or item["pose"] is None
        ):
            raise ValueError(f"Invalid recovery for frame {j} at frame {i}")
        item["elapsed_ms"] = previous[j]["elapsed_ms"]
        previous[j] = item
    previous.append(rec)


def run(args, period, sid, index, localizer, hashes):
    start = perf_counter()
    prior = RUNS / "phase2-0814-current" if period == 2 else RUNS / "patrol-08-26" / sid
    folder = prior / "input" / sid
    out = args.out / sid / "live"
    ts = read(folder / "timestamps.json")
    n = len(ts)
    if (
        ts != read(prior / "live/timestamps.json")
        or not n
        or not np.all(np.diff(ts) > 0)
    ):
        raise ValueError(f"Invalid timestamp sequence for period {period}")
    manifest = read(index / "manifest.json")
    root_id = manifest["source_session"]
    order = args.sessions.read_text().split()
    if root_id != order[0] or any(
        a["session_id"] not in order[: period - 1]
        for a in manifest.get("explored_areas", [])
    ):
        raise ValueError(
            "The supplied map has a foreign origin or includes a future session"
        )
    print("START", period, sid, n, index, flush=True)
    out.mkdir(exist_ok=False, parents=True)
    cam = read(folder / "camera_info.json")
    model = localizer(index, query_camera=cam, device_str=args.device)
    if model.surface is None:
        raise ValueError("Missing or misaligned surface")
    staged = None
    explorer = None
    select_boxes = DynamicBoxFilter()
    if not args.reference_src:
        from exploration import ExplorationTracker

        explorer = ExplorationTracker(model, out, sid, index)
        if args.staged:
            source = args.staged / sid / "live"
            meta = read(source / "runtime.json")
            if (
                meta["session_id"] != sid
                or meta["frames"] != n
                or meta["pose_reuse"]
                or meta.get("map_index", str(HERE / "map_index")) != str(index)
                or meta.get("exploration")
            ):
                raise ValueError(
                    "Expected the unexpanded first pass on the same input map"
                )
            staged, staged_boxes = restore_pass(source, ts)
        else:
            logs = prior / "live/activity"
            people = detections(logs / "humans-detected.jsonl", "humans", n)
            vehicles = detections(
                logs / "vehicles-detected.jsonl", "vehicles", n, dense=True
            )
    initialized = perf_counter()
    records, explore_ms = [], []
    live = masked = 0
    with ExitStack() as files:
        poses_log = files.enter_context((out / "poses_live.ndjson").open("x"))
        if explorer:
            mask_log = files.enter_context((out / "dynamic_boxes.ndjson").open("x"))
        for i, rgb, depth in stream(folder, n):
            if not explorer:
                rec = model.localize_frame(i, rgb, depth, timestamp=ts[i])
            else:
                if staged is None:
                    boxes = select_boxes(
                        people.get(i, ()),
                        vehicles[i],
                        cam["width"],
                        cam["height"],
                        depth=depth,
                        timestamp=ts[i],
                        frame_idx=i,
                    )
                    rec = model.localize_frame(
                        i, rgb, depth, timestamp=ts[i], dynamic_boxes=boxes
                    )
                else:
                    boxes, rec = staged_boxes[i], staged[i]
                masked += bool(boxes)
                mask_log.write(encode({"frame_idx": i, "dynamic_boxes": boxes}))
                t = perf_counter()
                explorer.observe(rec, rgb, depth, ts[i], dynamic_boxes=boxes)
                explore_ms.append((perf_counter() - t) * 1000)
            live += rec["pose"] is not None
            integrate(records, rec)
            poses_log.write(encode(rec))
            if i % 500 == 0:
                poses_log.flush()
                print(
                    period, i, live, round(perf_counter() - initialized, 2), flush=True
                )
    loop_end = perf_counter()
    summary = explorer.finish() if explorer else {}
    finished = perf_counter()
    if len(records) != n or not all(
        r["pose"] is None or np.isfinite(r["pose"]).all() for r in records
    ):
        raise ValueError("Invalid final trajectory")
    (out / "poses.ndjson").write_text("".join(map(encode, records)))
    (out / "timestamps.json").write_text(encode(ts))
    stats = {
        "period": period,
        "session_id": sid,
        "frames": n,
        "live": live,
        "masked_frames": masked,
        "localized": sum(r["pose"] is not None for r in records),
        "mean_ms": float(np.mean([r["elapsed_ms"] for r in records])),
        "init_s": initialized - start,
        "wall_s": loop_end - initialized,
        "finish_s": finished - loop_end,
        "explore_s": sum(explore_ms) / 1000,
        "explore_max_ms": max(explore_ms, default=0),
        "device": os.getenv("CUDA_VISIBLE_DEVICES", args.device),
        "dataset": str(folder.resolve()),
        "map_index": str(index),
        "pose_reuse": staged is not None,
        "files": hashes,
        "stage": "localization-only"
        if not explorer
        else "localization-and-exploration",
        "exploration": summary,
    }
    if staged is not None:
        stats["first_pass"] = meta
    print(
        "DONE",
        period,
        stats["live"],
        stats["localized"],
        summary.get("revision"),
        flush=True,
    )
    tmp = out / "runtime.tmp"
    tmp.write_text(json.dumps(stats, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.rename(out / "runtime.json")
    return Path(summary.get("map_index_dir", index))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("periods", nargs="+", type=int)
    p.add_argument("--sessions", type=Path, default=RUNS / "patrol-fixes/all.txt")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--map-index", type=Path, default=HERE / "map_index")
    p.add_argument("--device", default="cuda:0")
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--reference-src", type=Path)
    modes.add_argument("--staged", type=Path)
    args = p.parse_args()
    sessions = args.sessions.read_text().split()
    if not 2 <= min(args.periods) <= max(args.periods) <= len(
        sessions
    ) or args.periods != sorted(set(args.periods)):
        p.error("Choose incremental sessions in strictly increasing order")
    cv2.setNumThreads(2)
    src = args.reference_src or HERE
    paths = ["relocalizer.py", "rgbd_tracking.py"]
    if args.reference_src:
        sys.path.insert(0, str(src))
    else:
        paths += ["dynamic_mask.py", "dynamic_occlusion.py", "exploration.py"]
    hashes = {name: sha256((src / name).read_bytes()).hexdigest() for name in paths}
    from relocalizer import OnlineRelocalizer

    index = args.map_index.resolve()
    for k in args.periods:
        index = run(args, k, sessions[k - 1], index, OnlineRelocalizer, hashes)


if __name__ == "__main__":
    main()
