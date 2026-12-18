"""Check automatic furniture evidence, replay identities, or profile online detector overhead."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from workspace_paths import HERE, PROJECT


def measure_online(dataset, device="cuda:0"):
    """Measure just the furniture gate, including triggered inference.

    Feed all frames in capture order. Generate YOLO triggers in batches before
    starting each timer. This is a component profile, not end-to-end latency.
    """
    from ultralytics import YOLO

    from auto_furniture import MODELS
    from furniture_detection import COCO_ROLES, FurnitureDetector

    park = YOLO(str(HERE / "models/yolo11n_park_p1.pt"))
    coco = YOLO(str(MODELS / "yolo11n.pt"))
    generic_id = next(i for i, name in park.names.items() if name == "furniture")
    detector = FurnitureDetector(MODELS, device)
    detector.load()
    frame_count = len(json.loads((dataset / "timestamps.json").read_bytes()))
    all_times, triggered_times = [], []

    def predict(batch, model, conf, classes):
        results = model.predict(batch, imgsz=640, rect=True, verbose=False, device=device, classes=classes, conf=conf)
        return [r.boxes.cls.cpu().tolist() for r in results]

    with ThreadPoolExecutor(5) as workers:
        for start in range(0, frame_count, 24):
            ids = range(start, min(start + 24, frame_count))
            batch = list(workers.map(lambda f: cv2.imread(str(dataset / "rgb" / f"{f:06d}.png")), ids))
            coarse = predict(batch, park, 0.21, [generic_id])
            typed = predict(batch, coco, 0.35, list(COCO_ROLES))
            for image, park_ids, coco_ids in zip(batch, coarse, typed, strict=True):
                rows = [{"cls": "furniture"} for _ in park_ids]
                rows.extend({"cls": "furniture", "instance_type": COCO_ROLES[int(i)]} for i in coco_ids)
                rgb = image[:, :, ::-1]
                before = time.perf_counter()
                detector.online(rgb, rows)
                elapsed = (time.perf_counter() - before) * 1000
                all_times.append(elapsed)
                if detector.wait == detector.interval - 1:
                    triggered_times.append(elapsed)
    return {
        "session": dataset.name,
        "frames": len(all_times),
        "triggered_frames": len(triggered_times),
        "mean_component_ms": round(float(np.mean(all_times)), 3),
        "median_triggered_ms": round(float(np.median(triggered_times)), 3) if triggered_times else None,
        "max_triggered_ms": round(max(triggered_times, default=0.0), 3),
    }


def raster_mask(shape, view):
    mask = np.zeros(shape, dtype=np.uint8)
    for field, value in [("polygons", 1), ("exclude_polygons", 0)]:
        for contour in view.get(field, []):
            poly = np.asarray(contour, dtype=np.int32)
            if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
                raise ValueError("Invalid foreground contour")
            cv2.fillPoly(mask, [poly], value)
    if not mask.any():
        raise ValueError(f"Empty foreground in frame {view['frame_idx']}")
    return mask


def _compare(tracks, previous_ledger, runtime, dataset, cam):
    """Reuse only a completed predecessor. The old DB is opened read-only."""
    from online_updater import OnlineMemoryUpdater, init_memory_db
    from replay_updater_vlm import restore_track

    with closing(sqlite3.connect(previous_ledger.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        prior = db.execute("SELECT max(seq_no) FROM sessions").fetchone()[0]
    sid = runtime["session_id"]
    width, height = cam["width"], cam["height"]
    restored = [restore_track(t, width, height) for t in tracks]
    with tempfile.TemporaryDirectory(prefix="check-auto-furniture-") as temp:
        target = Path(temp) / "snapshot.sqlite3"
        with closing(init_memory_db(previous_ledger, target, sid, runtime["captured_at"], prior_seq=prior)) as con:
            updater = OnlineMemoryUpdater(
                con,
                sid,
                dataset,
                PROJECT / "new-system/261130/dataset-1280x720",
                np.asarray(cam["intrinsics"]),
                width,
                height,
                None,
            )
            updater.assign_tracks(restored)
            matches = []
            for t in restored:
                eid, distance = updater.assignments.get(t.track_id, (None, None))
                ent = updater.entities.get(eid)
                matches.append(
                    {
                        "track_id": t.track_id,
                        "type": t.instance_type,
                        "prior_entity": eid,
                        "distance_xy_m": None if eid is None else round(distance, 4),
                        "distance_3d_m": None if eid is None else round(math.dist(t.center, ent["pos"]), 4),
                        "prior_type": None if ent is None else ent.get("instance_type"),
                    }
                )
            return matches


def verify(run, previous_ledger=None, dataset=None):
    runtime = json.loads((run / "runtime.json").read_bytes())
    dataset = dataset or PROJECT / "daaam-runtime/multi-session-20261031/datasets" / runtime["session_id"]
    cam = json.loads((dataset / "camera_info.json").read_bytes())
    shape = (cam["height"], cam["width"])
    rows = [t for t in json.loads((run / "tracks.json").read_bytes()) if t.get("furniture_auto")]
    audit = json.loads((run / "instance_fusion.json").read_bytes())["auto_furniture"]
    if {r["track_id"] for r in rows} != {r["track_id"] for r in audit["instances"]}:
        raise ValueError("Automatic furniture audit and published tracks disagree")
    with (run / "poses.ndjson").open() as stream:
        poses = {r["frame_idx"]: np.asarray(r["pose"]) for r in map(json.loads, stream) if r.get("pose") is not None}
    shared = defaultdict(list)
    instances = []
    for row in rows:
        views = row["instance_views"]
        frames = {v["frame_idx"] for v in views}
        if (
            len(frames) < 3
            or len(frames) != len(views)
            or row.get("furniture_review")
            or not row.get("furniture_reconstructed")
        ):
            raise ValueError("Automatic evidence cannot be verified")
        cameras = []
        for view in views:
            if view["source"] != "gdino_sam2_rgbd" or view["instance_type"] != row["instance_type"]:
                raise ValueError("Unexpected automatic view source or type")
            shared[view["frame_idx"]].append(view)
            cameras.append(poses[view["frame_idx"]][:3, 3])
        span = max(math.dist(a, b) for a, b in combinations(cameras, 2))
        if span < 0.18:
            raise ValueError("Insufficient camera separation")
        instances.append(
            {
                "track_id": row["track_id"],
                "name": row["furniture_auto"]["name"],
                "entity_id": row.get("matched_entity_id"),
                "view_count": len(views),
                "baseline_m": round(span, 3),
                "position_m": row["position_m"],
                "part_observations": sum(len(p["observations"]) for p in row.get("parts", [])),
            }
        )
    overlaps = []
    for views in shared.values():
        masks = [raster_mask(shape, v) for v in views]
        overlaps.extend(float((a & b).sum() / min(a.sum(), b.sum())) for a, b in combinations(masks, 2))
    report = {
        "session": runtime["session_id"],
        "sampled_frames": len(audit["sampled_frames"]),
        "held": audit["held_reasons"],
        "instances": instances,
        "co_visible_pairs": len(overlaps),
        "max_contour_overlap_fraction": round(max(overlaps, default=0.0), 6),
    }
    if previous_ledger is not None:
        report["simulated_matches"] = _compare(rows, previous_ledger, runtime, dataset, cam)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path, help="Validate masks and inspect identities in a completed replay")
    mode.add_argument("--measure-online", action="store_true", help="Measure detector overhead on all source frames")
    cli.add_argument("--previous-ledger", type=Path)
    cli.add_argument("--dataset", type=Path)
    cli.add_argument("--device", default="cuda:0", help="Detector profile device")
    args = cli.parse_args()
    if args.measure_online:
        if args.dataset is None or args.previous_ledger is not None:
            cli.error("--measure-online requires --dataset and cannot use --previous-ledger")
        result = measure_online(args.dataset, args.device)
    else:
        result = verify(args.run, args.previous_ledger, args.dataset)
    print(json.dumps(result, ensure_ascii=False, indent=2))
