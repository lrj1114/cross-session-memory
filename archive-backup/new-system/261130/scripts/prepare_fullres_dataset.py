"""Export full-resolution 1280x720 aligned & rectified RGB-D for all 9,940 first-session frames.

Matches the exact 9,940 capture timestamps and DROID world poses of 20260813_152548,
verifying bit-for-bit downsampled consistency on sampled anchor frames.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np
import pyrealsense2 as rs


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inverse_rectification(intr) -> tuple[np.ndarray, np.ndarray]:
    w, h = intr.width, intr.height
    rays = np.array(
        [
            rs.rs2_deproject_pixel_to_point(intr, [float(x), float(y)], 1.0)
            for y in range(h)
            for x in range(w)
        ],
        dtype=np.float32,
    ).reshape(h, w, 3)
    fx = rays[:, :, 0] * intr.fx + intr.ppx
    fy = rays[:, :, 1] * intr.fy + intr.ppy
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = gx.copy(), gy.copy()
    for _ in range(12):
        mx += gx - cv2.remap(fx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        my += gy - cv2.remap(fy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    residual = np.hypot(
        cv2.remap(fx, mx, my, cv2.INTER_LINEAR) - gx,
        cv2.remap(fy, mx, my, cv2.INTER_LINEAR) - gy,
    )
    valid = (mx >= 0) & (mx < w - 1) & (my >= 0) & (my < h - 1) & (residual < 0.08)
    mx[~valid] = -1
    my[~valid] = -1
    return mx, my


def save_pair(out_dir: Path, idx: int, rgb: np.ndarray, depth: np.ndarray) -> None:
    ok = cv2.imwrite(
        str(out_dir / "rgb" / f"{idx:06d}.png"),
        rgb,
        [cv2.IMWRITE_PNG_COMPRESSION, 2],
    )
    if not ok:
        raise RuntimeError(f"Failed writing RGB frame {idx}")
    np.save(out_dir / "depth" / f"{idx:06d}.npy", depth)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--bag",
        type=Path,
        default=Path("/home/jialianzheng/park-memory/data/original-recordings/20260813_152548/realsense.bag"),
    )
    p.add_argument(
        "--historical",
        type=Path,
        default=Path("/home/jialianzheng/park-memory/data/processed-recordings/20260813_152548/droid-dataset"),
    )
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(f"Output directory already exists: {out}")
    for sub in ("rgb", "depth", "pose"):
        (out / sub).mkdir(parents=True)

    cv2.setNumThreads(2)
    t0 = time.monotonic()

    hist_times = json.loads((args.historical / "timestamps.json").read_text())
    hist_poses = np.loadtxt(args.historical / "pose" / "poses.txt").reshape(-1, 4, 4)
    hist_cam = json.loads((args.historical / "camera_info.json").read_text())
    hist_manifest = json.loads((args.historical / "manifest.json").read_text())
    target_n = len(hist_times)
    assert len(hist_poses) == target_n, "Historical pose count mismatch"

    pipeline = rs.pipeline()
    cfg = rs.config()
    cfg.enable_device_from_file(str(args.bag), repeat_playback=False)
    cfg.enable_stream(rs.stream.color)
    cfg.enable_stream(rs.stream.depth)
    profile = pipeline.start(cfg)
    playback = profile.get_device().as_playback()
    playback.set_real_time(False)
    unit = profile.get_device().first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.color)

    last_frame_num = -1
    seen = 0
    exported_times = []
    mapping = None
    full_cam = None
    verified_anchors = 0
    check_indices = {0, 32, 180, 1000, 4970, 8000, target_n - 1}

    futures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        try:
            while len(exported_times) < target_n:
                try:
                    frames = pipeline.wait_for_frames(10000)
                except RuntimeError:
                    if playback.current_status() == rs.playback_status.stopped:
                        break
                    raise
                color = frames.get_color_frame()
                if not color or color.get_frame_number() == last_frame_num:
                    continue
                last_frame_num = color.get_frame_number()
                seen += 1
                if (seen - 1) % 3 != 0:
                    continue
                frames = align.process(frames)
                color = frames.get_color_frame()
                dep = frames.get_depth_frame()
                if not color or not dep:
                    continue

                if mapping is None:
                    intr = color.profile.as_video_stream_profile().get_intrinsics()
                    w, h = intr.width, intr.height
                    assert (w, h) == (1280, 720), f"Expected 1280x720, got {w}x{h}"
                    print(f"Computing 1280x720 inverse rectification table...", flush=True)
                    mapping = inverse_rectification(intr)
                    full_cam = {
                        "width": w,
                        "height": h,
                        "intrinsics": [
                            [float(intr.fx), 0.0, float(intr.ppx)],
                            [0.0, float(intr.fy), float(intr.ppy)],
                            [0.0, 0.0, 1.0],
                        ],
                        "distortion": [0.0] * 5,
                        "distortion_model": "none",
                    }
                    # Verify exact consistency with historical half-scale intrinsics
                    sx, sy = hist_cam["width"] / w, hist_cam["height"] / h
                    scaled_k = [
                        [intr.fx * sx, 0.0, (intr.ppx + 0.5) * sx - 0.5],
                        [0.0, intr.fy * sy, (intr.ppy + 0.5) * sy - 0.5],
                        [0.0, 0.0, 1.0],
                    ]
                    assert np.allclose(scaled_k, hist_cam["intrinsics"], atol=1e-12), "Intrinsics mismatch!"

                idx = len(exported_times)
                ts = color.get_timestamp() / 1000.0
                if abs(ts - hist_times[idx]) > 1e-6:
                    raise RuntimeError(f"Timestamp mismatch at idx={idx}: got {ts}, expected {hist_times[idx]}")

                rgb = np.asanyarray(color.get_data())
                if color.profile.format() == rs.format.rgb8:
                    rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                elif color.profile.format() != rs.format.bgr8:
                    raise RuntimeError("Unexpected RGB format")
                depth = np.asanyarray(dep.get_data()).astype(np.float32) * unit

                rect_rgb = cv2.remap(rgb, *mapping, cv2.INTER_LINEAR)
                rect_depth = cv2.remap(depth, *mapping, cv2.INTER_NEAREST)

                if idx in check_indices:
                    small_rgb = cv2.resize(rect_rgb, (640, 360), interpolation=cv2.INTER_AREA)
                    small_depth = cv2.resize(rect_depth, (640, 360), interpolation=cv2.INTER_NEAREST)
                    base_rgb = cv2.imread(str(args.historical / "rgb" / f"{idx:06d}.png"))
                    base_depth = np.load(args.historical / "depth" / f"{idx:06d}.npy")
                    assert np.array_equal(small_rgb, base_rgb), f"RGB anchor mismatch at {idx}"
                    assert np.array_equal(small_depth, base_depth), f"Depth anchor mismatch at {idx}"
                    verified_anchors += 1

                exported_times.append(hist_times[idx])
                futures.append(pool.submit(save_pair, out, idx, rect_rgb, rect_depth))
                if len(futures) >= args.workers * 4:
                    futures.pop(0).result()

                if (idx + 1) % 500 == 0 or idx == target_n - 1:
                    print(
                        json.dumps(
                            {
                                "stage": "export_1280x720",
                                "exported_frames": idx + 1,
                                "total_frames": target_n,
                                "elapsed_s": round(time.monotonic() - t0, 2),
                            }
                        ),
                        flush=True,
                    )
        finally:
            pipeline.stop()
        for fut in futures:
            fut.result()

    assert len(exported_times) == target_n, f"Expected {target_n} frames, got {len(exported_times)}"
    pose_path = out / "pose" / "poses.txt"
    np.savetxt(pose_path, hist_poses.reshape(-1, 16), fmt="%.17g")
    (out / "timestamps.json").write_text(json.dumps(exported_times) + "\n")
    (out / "camera_info.json").write_text(json.dumps(full_cam, indent=2) + "\n")
    manifest = {
        **hist_manifest,
        "width": 1280,
        "height": 720,
        "frames": target_n,
        "image_scale_from_bag": 1.0,
        "verified_downsample_exact_anchors": verified_anchors,
        "pose_sha256": digest(pose_path),
        "export_wall_s": time.monotonic() - t0,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"DONE full-resolution export: {target_n} frames in {time.monotonic()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
