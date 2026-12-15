"""Parallelized camera-compensated RGB-D motion evidence for 1280x720 dataset.

Applies the exact same algorithm and thresholds as preprocessing/motion_evidence.py,
scaling connected-component minimum area proportionally with pixel area (40 * 4 = 160 px at 1280x720)
and parallelizing across CPU worker processes.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import time

import cv2
import numpy as np

_G = {}


def _init_worker(dataset_str: str, lag: float, min_cc_area: int, v4_poses: str | None = None):
    cv2.setNumThreads(1)
    ds = Path(dataset_str)
    ts = np.array(json.loads((ds / "timestamps.json").read_text()))
    if v4_poses is None:
        T = np.loadtxt(ds / "pose" / "poses.txt").reshape(-1, 4, 4)
    else:
        T = np.full((len(ts), 4, 4), np.nan)
        with Path(v4_poses).open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["status"] == "localized":
                    T[row["frame_idx"]] = row["pose"]
    pose_valid = np.isfinite(T).all(axis=(1, 2))
    cam = json.loads((ds / "camera_info.json").read_text())
    K = np.array(cam["intrinsics"], dtype=np.float32)
    h, w = int(cam["height"]), int(cam["width"])
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    rays = np.stack([(xx - K[0, 2]) / K[0, 0], (yy - K[1, 2]) / K[1, 1], np.ones_like(xx)], axis=-1)
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow.setUseSpatialPropagation(True)
    _G.update(
        ds=ds, ts=ts, T=T, pose_valid=pose_valid, K=K, h=h, w=w, xx=xx, yy=yy, rays=rays,
        flow=flow, lag=lag, min_cc_area=min_cc_area, kernel=np.ones((3, 3), np.uint8)
    )


def _process_one(i: int, out_str: str) -> dict:
    ds = _G["ds"]
    ts = _G["ts"]
    T = _G["T"]
    K = _G["K"]
    h, w = _G["h"], _G["w"]
    xx, yy, rays = _G["xx"], _G["yy"], _G["rays"]
    flow = _G["flow"]
    kernel = _G["kernel"]

    mask = np.zeros((h, w), np.uint8)
    j = int(np.searchsorted(ts, ts[i] - _G["lag"], side="right") - 1)
    ts_ns = int(float(ts[i]) * 1e9)
    row = {"frame": i, "timestamp_ns": ts_ns, "reference_frame": j, "moving_pixels": 0}

    pose_valid = _G["pose_valid"]
    frame_pair = j >= 0 and 0.18 <= ts[i] - ts[j] <= 0.8
    row["pair_has_pose"] = bool(frame_pair and pose_valid[i] and pose_valid[j])
    if row["pair_has_pose"]:
        gray = cv2.imread(str(ds / "rgb" / f"{i:06d}.png"), cv2.IMREAD_GRAYSCALE)
        z = np.load(ds / "depth" / f"{i:06d}.npy").astype(np.float32)
        pg = cv2.imread(str(ds / "rgb" / f"{j:06d}.png"), cv2.IMREAD_GRAYSCALE)
        pz = np.load(ds / "depth" / f"{j:06d}.npy").astype(np.float32)
        back = flow.calc(gray, pg, None)
        forward = flow.calc(pg, gray, None)
        rx = xx + back[:, :, 0]
        ry = yy + back[:, :, 1]
        refz = cv2.remap(pz, rx, ry, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
        refgray = cv2.remap(pg, rx, ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        roundtrip = back + cv2.remap(forward, rx, ry, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        valid = (z > 0.3) & (z < 8) & (refz > 0.3) & (refz < 8) & (rx >= 2) & (rx < w - 2) & (ry >= 2) & (ry < h - 2)
        valid &= np.linalg.norm(roundtrip, axis=-1) < 0.8
        valid &= np.abs(gray.astype(float) - refgray) < 25
        spread = cv2.dilate(z, kernel) - cv2.erode(z, kernel)
        pspread = cv2.dilate(pz, kernel) - cv2.erode(pz, kernel)
        valid &= spread < np.maximum(0.12, 0.035 * z)
        valid &= cv2.remap(pspread, rx, ry, cv2.INTER_NEAREST) < np.maximum(0.12, 0.035 * refz)
        valid = cv2.erode(valid.astype(np.uint8), kernel).astype(bool)

        prev_rays = np.stack([(rx - K[0, 2]) / K[0, 0], (ry - K[1, 2]) / K[1, 1], np.ones_like(rx)], axis=-1)
        oldT = T[j]
        prev_world = (prev_rays * refz[:, :, None]) @ oldT[:3, :3].T + oldT[:3, 3]
        curr_world = (rays * z[:, :, None]) @ T[i, :3, :3].T + T[i, :3, 3]
        delta = curr_world - prev_world

        min_valid_pts = 4000 if (w * h) > 500000 else 1000
        if np.count_nonzero(valid) > min_valid_pts:
            offset = np.median(delta[valid], axis=0)
            error = np.linalg.norm(delta - offset, axis=-1)
            med = float(np.median(error[valid]))
            mad = float(np.median(np.abs(error[valid] - med)))
            threshold = max(0.10, med + 4 * 1.4826 * mad)

            predicted = (prev_world + offset - T[i, :3, 3]) @ T[i, :3, :3]
            safe_z = np.maximum(predicted[:, :, 2], 0.01)
            ex = K[0, 0] * predicted[:, :, 0] / safe_z + K[0, 2] - xx
            ey = K[1, 1] * predicted[:, :, 1] / safe_z + K[1, 2] - yy
            image_error = np.hypot(ex, ey)
            imed = float(np.median(image_error[valid]))
            imad = float(np.median(np.abs(image_error[valid] - imed)))
            ithreshold = max(3.0 if w == 1280 else 1.5, imed + 4 * 1.4826 * imad)

            moving = valid & (error > threshold) & (image_error > ithreshold)
            mask[moving] = 255
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
            for k in range(1, n):
                if stats[k, cv2.CC_STAT_AREA] < _G["min_cc_area"]:
                    mask[labels == k] = 0
            row.update(
                valid_correspondences=int(valid.sum()),
                world_residual_threshold_m=threshold,
                image_residual_threshold_px=ithreshold,
                moving_pixels=int(np.count_nonzero(mask)),
            )

    mask.tofile(Path(out_str) / f"{ts_ns}.bin")
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-frames", type=int, default=1000000)
    p.add_argument("--lag", type=float, default=0.3)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--v4-poses", type=Path, help="Use v4 poses.ndjson in place of the recording reference poses")
    args = p.parse_args()

    out = args.output.resolve()
    ts = json.loads((args.dataset / "timestamps.json").read_text())
    cam = json.loads((args.dataset / "camera_info.json").read_text())
    N = min(len(ts), args.max_frames)
    frame_start, frame_end = 0, N
    v4_poses = args.v4_poses.resolve(strict=True) if args.v4_poses else None
    if v4_poses:
        frame_ids = set()
        with v4_poses.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                frame = json.loads(line)["frame_idx"]
                if type(frame) is not int or not 0 <= frame < len(ts) or frame in frame_ids:
                    raise ValueError(f"Invalid or repeated v4 pose frame {frame}")
                frame_ids.add(frame)
        if not frame_ids:
            raise ValueError("No processed frames in v4 poses")
        frame_start, frame_end = min(frame_ids), min(max(frame_ids) + 1, N)
    if not 0 <= frame_start < frame_end <= N:
        raise ValueError("Motion mask frame range is empty or outside the recording")
    out.mkdir(parents=True, exist_ok=False)
    frame_indices = range(frame_start, frame_end)
    processed_count = len(frame_indices)
    scale_area = round((cam["width"] * cam["height"]) / (640 * 360))
    min_cc_area = 40 * max(1, scale_area)

    t0 = time.monotonic()
    samples = []
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(args.dataset.resolve()), args.lag, min_cc_area,
                  str(v4_poses) if v4_poses else None),
    ) as pool:
        out_str = str(out)
        for idx, row in enumerate(
            pool.map(_process_one, frame_indices, [out_str] * processed_count, chunksize=16)
        ):
            samples.append(row)
            if (idx + 1) % 500 == 0 or idx == processed_count - 1:
                print(
                    json.dumps(
                        {
                            "stage": "motion_1280x720",
                            "completed": idx + 1,
                            "total": processed_count,
                            "elapsed_s": round(time.monotonic() - t0, 2),
                        }
                    ),
                    flush=True,
                )

    report = {
        "frames": N,
        "width": cam["width"],
        "height": cam["height"],
        "dataset": str(args.dataset.resolve()),
        "lag_s": args.lag,
        "min_cc_area_px": min_cc_area,
        "elapsed_s": time.monotonic() - t0,
        "frames_with_motion_evidence": sum(s["moving_pixels"] > 0 for s in samples),
        "motion_pixels_total": sum(s["moving_pixels"] for s in samples),
    }
    if v4_poses:
        report.update(
            pose_source=str(v4_poses),
            frames_with_pose_pair=sum(s["pair_has_pose"] for s in samples),
            processed_frames=processed_count,
            processed_frame_start=frame_start,
            processed_frame_end_exclusive=frame_end,
        )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("DONE motion evidence:", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
