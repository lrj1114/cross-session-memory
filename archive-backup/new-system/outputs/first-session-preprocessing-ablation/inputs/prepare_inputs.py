"""Prepare one-variable first-session input variants from the exact same bag interval."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
from scipy.spatial.transform import Rotation, Slerp


BASE_FRAMES = 180


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def inverse_rectification(intr):
    """Use the same inverse-Brown mapping as legacy/export_rgbd.py."""
    w, h = intr.width, intr.height
    rays = np.array([
        rs.rs2_deproject_pixel_to_point(intr, [float(x), float(y)], 1.)
        for y in range(h) for x in range(w)
    ], dtype=np.float32).reshape(h, w, 3)
    fx = rays[:, :, 0] * intr.fx + intr.ppx
    fy = rays[:, :, 1] * intr.fy + intr.ppy
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx, my = gx.copy(), gy.copy()
    for _ in range(12):
        mx += gx - cv2.remap(fx, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        my += gy - cv2.remap(fy, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    residual = np.hypot(cv2.remap(fx, mx, my, cv2.INTER_LINEAR) - gx,
                        cv2.remap(fy, mx, my, cv2.INTER_LINEAR) - gy)
    valid = (mx >= 0) & (mx < w - 1) & (my >= 0) & (my < h - 1) & (residual < .08)
    mx[~valid] = -1
    my[~valid] = -1
    return mx, my


def write_frame(directory, index, rgb, depth):
    if not cv2.imwrite(str(directory / "rgb" / f"{index:06d}.png"), rgb, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise RuntimeError(f"Failed to write {directory} RGB frame {index}")
    np.save(directory / "depth" / f"{index:06d}.npy", depth)


def interpolate_same_trajectory(anchor_times, anchor_poses, target_times):
    """Interpolate only where a decoded acquisition has no stored DROID pose."""
    x = np.asarray(anchor_times) - anchor_times[0]
    target = np.asarray(target_times) - anchor_times[0]
    rotations = Rotation.from_matrix(anchor_poses[:, :3, :3])
    pose = np.tile(np.eye(4), (len(target), 1, 1))
    pose[:, :3, :3] = Slerp(x, rotations)(target).as_matrix()
    for axis in range(3):
        pose[:, axis, 3] = np.interp(target, x, anchor_poses[:, axis, 3])
    anchors = {timestamp: i for i, timestamp in enumerate(anchor_times)}
    for dst, timestamp in enumerate(target_times):
        if timestamp in anchors:
            pose[dst] = anchor_poses[anchors[timestamp]]
    return pose


def write_dataset(path, times, poses, camera, manifest, source_frames, anchor_count, source_intr,
                  control_fingerprints, source_filter):
    pose_path = path / "pose" / "poses.txt"
    np.savetxt(pose_path, poses.reshape(-1, 16), fmt="%.17g")
    if not np.array_equal(np.loadtxt(pose_path).reshape(-1, 4, 4), poses):
        raise RuntimeError(f"Serialized pose roundtrip mismatch in {path}")
    write_json(path / "timestamps.json", times)
    write_json(path / "camera_info.json", camera)
    write_json(path / "frame-index.json", source_frames)
    write_json(path / "manifest.json", {
        **manifest,
        "frames": len(times),
        "width": camera["width"],
        "height": camera["height"],
        "effective_input_fps": (len(times) - 1) / (times[-1] - times[0]),
        "nominal_fps_note": "Matches the historical dataset manifest for all runs; the loader receives the actual capture timestamps.",
        "historical_frame_matches": anchor_count,
        "control_fingerprints": control_fingerprints,
        "source_color_intrinsics": source_intr,
        "source_filter": source_filter,
        "extra_motion_mask": False,
        "depth_scale_note": "SDK-aligned depth in metres, retaining historical depth-camera Z convention across all variants.",
        "selected_pose_method": "droid",
        "pose_source": "Saved first-session DROID camera poses, interpolated only at additional timestamps" if len(times) > BASE_FRAMES
                       else "Exact saved first-session DROID camera poses",
        "interpolated_pose_frames": len(times) - anchor_count,
        "pose_sha256": digest(pose_path),
    })
    temporary = path / "READY.tmp"
    temporary.write_text("Validated input set.\n")
    temporary.replace(path / "READY")
    print(f"READY {path.name}: {len(times)} pairs, {anchor_count} exact anchor poses", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bag", type=Path, required=True)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    start = time.monotonic()
    cv2.setNumThreads(4)
    variants = ("no-rectification", "full-resolution", "no-stride")
    paths = {name: args.output / name for name in variants}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError("Variant output folders must not exist")
    for path in paths.values():
        for name in ("rgb", "depth", "pose"):
            (path / name).mkdir(parents=True)

    historical = args.historical
    anchor_times = json.loads((historical / "timestamps.json").read_text())[:BASE_FRAMES]
    anchor_poses = np.loadtxt(historical / "pose" / "poses.txt", max_rows=BASE_FRAMES).reshape(-1, 4, 4)
    base_camera = json.loads((historical / "camera_info.json").read_text())
    manifest = json.loads((historical / "manifest.json").read_text())
    shape = (base_camera["width"], base_camera["height"])
    anchors = {timestamp: index for index, timestamp in enumerate(anchor_times)}
    control_fingerprints = {
        str(path): digest(historical / path)
        for path in (Path("timestamps.json"), Path("pose/poses.txt"), Path("camera_info.json"))
    }

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device_from_file(str(args.bag), repeat_playback=False)
    config.enable_stream(rs.stream.color)
    config.enable_stream(rs.stream.depth)
    print("Loading RealSense playback indexes", flush=True)
    profile = pipeline.start(config)
    playback = profile.get_device().as_playback()
    playback.set_real_time(False)
    unit = profile.get_device().first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.color)
    mapping = None
    records, matches = [], []
    match_samples = {0, 1, 30, 60, 90, 120, 150, 179}
    abs_begin, abs_end = anchor_times[0], anchor_times[-1]
    skipped_duplicates = 0
    skipped_incomplete = 0
    last = None
    try:
        print(f"RealSense bag opened after {time.monotonic()-start:.1f}s", flush=True)
        while True:
            frames = pipeline.wait_for_frames(10000)
            color = frames.get_color_frame()
            if not color:
                continue
            frame_number = color.get_frame_number()
            timestamp = color.get_timestamp() / 1000
            if timestamp > abs_end:
                break
            if timestamp < abs_begin:
                continue
            if frames.get_depth_frame() is None or not frames.get_depth_frame():
                skipped_incomplete += 1
                continue
            if last is not None and timestamp <= last:
                if timestamp == last:
                    skipped_duplicates += 1
                    continue
                raise RuntimeError(f"Nonincreasing decoded color time near source frame {frame_number}")
            frames = align.process(frames)
            color, dep = frames.get_color_frame(), frames.get_depth_frame()
            if not color or not dep:
                skipped_incomplete += 1
                continue
            last = timestamp
            if mapping is None:
                intr = color.profile.as_video_stream_profile().get_intrinsics()
                w, h = intr.width, intr.height
                mapping = inverse_rectification(intr)
                if (w, h) != (shape[0] * 2, shape[1] * 2):
                    raise RuntimeError("Unexpected full resolution")
                full_camera = {"width": w, "height": h,
                               "intrinsics": [[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]],
                               "distortion": [0.] * 5, "distortion_model": "none"}
                source_intr = {"width": w, "height": h, "fx": intr.fx, "fy": intr.fy,
                               "ppx": intr.ppx, "ppy": intr.ppy, "coeffs": list(intr.coeffs),
                               "distortion_model": str(intr.model)}
                sx, sy = shape[0] / w, shape[1] / h
                scaled_k = [[intr.fx * sx, 0, (intr.ppx + .5) * sx - .5],
                            [0, intr.fy * sy, (intr.ppy + .5) * sy - .5], [0, 0, 1]]
                if scaled_k != base_camera["intrinsics"]:
                    raise RuntimeError("Historical camera intrinsics do not match recreating its grid")
            rgb = np.asanyarray(color.get_data())
            if color.profile.format() == rs.format.rgb8:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            elif color.profile.format() != rs.format.bgr8:
                raise RuntimeError("Unexpected RGB format")
            depth = np.asanyarray(dep.get_data()).astype(np.float32) * unit
            rect_rgb = cv2.remap(rgb, *mapping, cv2.INTER_LINEAR)
            rect_depth = cv2.remap(depth, *mapping, cv2.INTER_NEAREST)
            small_rgb = cv2.resize(rect_rgb, shape, interpolation=cv2.INTER_AREA)
            small_depth = cv2.resize(rect_depth, shape, interpolation=cv2.INTER_NEAREST)
            record = {"source_color_frame": frame_number, "source_depth_frame": dep.get_frame_number(),
                      "timestamp_s": timestamp, "source_depth_timestamp_s": dep.get_timestamp() / 1000,
                      "historical_index": anchors.get(timestamp)}
            index = anchors.get(timestamp)
            if index is not None:
                if index != len(matches):
                    raise RuntimeError(f"Missing anchor {len(matches)} before anchor {index} at source frame {frame_number}")
                base_rgb = cv2.imread(str(historical / "rgb" / f"{index:06d}.png"))
                base_depth = np.load(historical / "depth" / f"{index:06d}.npy")
                rgb_equal = np.array_equal(small_rgb, base_rgb)
                depth_equal = np.array_equal(small_depth, base_depth)
                if not rgb_equal or not depth_equal:
                    changed_rgb = int(np.count_nonzero(small_rgb != base_rgb))
                    changed_depth = int(np.count_nonzero(small_depth != base_depth))
                    raise RuntimeError(f"Historical pair {index} is not reproduced exactly: "
                                       f"{changed_rgb} RGB channel values and {changed_depth} depth pixels differ")
                matches.append(record)
                raw_rgb = cv2.resize(rgb, shape, interpolation=cv2.INTER_AREA)
                raw_depth = cv2.resize(depth, shape, interpolation=cv2.INTER_NEAREST)
                write_frame(paths["no-rectification"], index, raw_rgb, raw_depth)
                write_frame(paths["full-resolution"], index, rect_rgb, rect_depth)
                if index in match_samples:
                    print(f"Anchor {index}, exact historical RGB/depth, source frames "
                          f"{frame_number}/{dep.get_frame_number()}, {time.monotonic()-start:.1f}s", flush=True)
            write_frame(paths["no-stride"], len(records), small_rgb, small_depth)
            records.append(record)
            if timestamp == abs_end:
                break
    finally:
        pipeline.stop()

    if len(matches) != BASE_FRAMES or len(records) <= BASE_FRAMES:
        raise RuntimeError(f"Decoded {len(matches)} of {BASE_FRAMES} anchors across {len(records)} frames")
    full_times = [record["timestamp_s"] for record in records]
    if full_times[0] != abs_begin or full_times[-1] != abs_end:
        raise RuntimeError("Capture boundaries differ from historical dataset")
    if not all(a < b for a, b in zip(full_times, full_times[1:])):
        raise RuntimeError("High-rate timestamps not strictly increasing")
    interpolated_poses = interpolate_same_trajectory(anchor_times, anchor_poses, full_times)
    matched_indices = [i for i, value in enumerate(full_times) if value in anchors]
    if not np.array_equal(interpolated_poses[matched_indices], anchor_poses):
        raise RuntimeError("Shared poses differ from historical DROID matrix values")
    descriptions = {
        "no-rectification": "Skip RGB-D pinhole rectification, keep SDK registration on distorted color grid, scale 0.5; expose the same K to the pinhole engine so any untreated distortion is the one altered preprocessing operation.",
        "full-resolution": "Keep 1280x720 calibrated rectified grid rather than resizing by 0.5, with calibration expressed for that grid; retain the exact same original frames and poses.",
        "no-stride": "Include every valid SDK RGB-D frame group delivered during the same capture interval, preserving every historical shared RGB-D frame bit-for-bit and evaluating the same DROID trajectory at the inserted times.",
    }
    for name in variants:
        dense = name == "no-stride"
        write_dataset(paths[name], full_times if dense else anchor_times,
                      interpolated_poses if dense else anchor_poses,
                      full_camera if name == "full-resolution" else base_camera,
                      manifest, records if dense else matches, len(matches), source_intr,
                      control_fingerprints, descriptions[name])
    write_json(args.output / "preparation-report.json", {
        "bag": str(args.bag), "pyrealsense2_version": rs.__version__, "opencv_version": cv2.__version__,
        "first_timestamp_s": abs_begin, "last_timestamp_s": abs_end,
        "duration_s": abs_end - abs_begin, "eligible_synchronized_pairs": len(records),
        "first_source_color_frame": records[0]["source_color_frame"],
        "last_source_color_frame": records[-1]["source_color_frame"],
        "historical_frames_compared": len(matches), "historical_rgb_exact_matches": len(matches),
        "historical_depth_exact_matches": len(matches), "historical_poses_exact_matches": len(matches),
        "extra_frames_pose_interpolated": len(records) - len(matches),
        "max_camera_time_skew_ms": max(abs(item["timestamp_s"] - item["source_depth_timestamp_s"]) for item in records) * 1000,
        "duplicate_timestamps_skipped": skipped_duplicates, "incomplete_framesets_skipped": skipped_incomplete,
        "pose_interpolation": "Linear translation and SO(3) slerp between adjacent historical DROID poses; exact copied matrices at matching timestamps, no extrapolation.",
        "depth_unit_m": unit, "assayed_color_z_conversion": False,
        "cpu_wall_s": time.monotonic() - start,
    })


if __name__ == "__main__":
    main()
