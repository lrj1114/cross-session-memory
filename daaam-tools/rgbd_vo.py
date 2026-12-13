"""CPU RGB-D visual odometry baseline: LK + depth + PnP/RANSAC.

Uses only the RealSense recording. Exports T_world_camera (optical frame,
x right, y down, z forward), metres, first camera frame as world origin.
No body poses, lidar, IMU integration or loop closure. Stops on tracking loss.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
from scipy.spatial.transform import Rotation


def estimate(prev, current, depth, intr, dt, method='lk'):
    mask = ((depth > 0.3) & (depth < 8)).astype(np.uint8) * 255
    if method == 'orb':
        orb = cv2.ORB_create(nfeatures=4000, fastThreshold=10)
        k1, d1 = orb.detectAndCompute(prev, mask)
        k2, d2 = orb.detectAndCompute(current, None)
        if d1 is None or d2 is None:
            raise RuntimeError('No ORB descriptors')
        matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
        accepted = [pair[0] for pair in matches if len(pair)==2 and pair[0].distance < 0.75*pair[1].distance]
        p = np.array([k1[m.queryIdx].pt for m in accepted], dtype=np.float32)
        q = np.array([k2[m.trainIdx].pt for m in accepted], dtype=np.float32)
        if len(p) < 40:
            raise RuntimeError(f'Only {len(p)} ORB matches')
    else:
        points = cv2.goodFeaturesToTrack(prev, 1500, 0.01, 12, mask=mask, blockSize=7)
        if points is None or len(points) < 40:
            raise RuntimeError('Insufficient textured pixels with valid depth')
        opts = dict(winSize=(31, 31), maxLevel=4,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        tracked, ok, _ = cv2.calcOpticalFlowPyrLK(prev, current, points, None, **opts)
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(current, prev, tracked, None, **opts)
        good = (ok[:, 0] != 0) & (back_ok[:, 0] != 0)
        good &= np.linalg.norm(points[:, 0] - back[:, 0], axis=1) < 1.0
        p, q = points[good, 0], tracked[good, 0]
    good = ((q[:, 0] >= 2) & (q[:, 0] < intr.width-2)
            & (q[:, 1] >= 2) & (q[:, 1] < intr.height-2))
    p, q = p[good], q[good]
    objects, targets = [], []
    for pixel, target in zip(p, q):
        x, y = np.rint(pixel).astype(int)
        patch = depth[max(0, y-1):y+2, max(0, x-1):x+2]
        valid = patch[(patch > 0.3) & (patch < 8)]
        if valid.size < 5 or np.ptp(valid) > 0.15:
            continue
        # SDK deprojection handles this recording's inverse Brown-Conrady model.
        objects.append(rs.rs2_deproject_pixel_to_point(intr, pixel.tolist(), float(np.median(valid))))
        ray = rs.rs2_deproject_pixel_to_point(intr, target.tolist(), 1.0)
        targets.append(ray[:2])
    objects = np.asarray(objects, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if len(objects) < 40:
        raise RuntimeError(f'Only {len(objects)} usable correspondences')
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        objects, targets, np.eye(3), None, iterationsCount=300,
        reprojectionError=2.5/min(intr.fx, intr.fy), confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP)
    n = 0 if inliers is None else len(inliers)
    if not success or n < 30 or n/len(objects) < 0.35:
        raise RuntimeError(f'PnP rejected: {n}/{len(objects)} inliers')
    ids = inliers[:, 0]
    rvec, tvec = cv2.solvePnPRefineLM(objects[ids], targets[ids], np.eye(3), None, rvec, tvec)
    matrix = np.eye(4)
    matrix[:3, :3] = cv2.Rodrigues(rvec)[0]
    matrix[:3, 3] = tvec[:, 0]
    shift = float(np.linalg.norm(tvec))
    angle = float(np.linalg.norm(rvec))
    if shift > max(0.15, 5*dt) or angle > max(0.15, 4*dt):
        raise RuntimeError(f'Implausible inter-frame motion: {shift:.3f} m / {angle:.3f} rad')
    projected = (objects[ids] @ matrix[:3, :3].T + matrix[:3, 3])
    errors = np.linalg.norm(projected[:, :2]/projected[:, 2:] - targets[ids], axis=1)
    return matrix, dict(method=method, correspondences=len(objects), inliers=n,
                        inlier_ratio=n/len(objects), step_m=shift,
                        rotation_deg=float(np.degrees(angle)),
                        median_reprojection_px=float(np.median(errors)*min(intr.fx, intr.fy)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bag', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stride', type=int, default=3)
    parser.add_argument('--max-frames', type=int, default=100)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError('Use a fresh output folder to preserve earlier results')
    for sub in ('rgb', 'depth', 'pose'):
        (args.output/sub).mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(8)
    cv2.setRNGSeed(0)
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device_from_file(str(args.bag), repeat_playback=False)
    config.enable_stream(rs.stream.color)
    config.enable_stream(rs.stream.depth)
    profile = pipeline.start(config)
    profile.get_device().as_playback().set_real_time(False)
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.color)
    pose = np.eye(4)
    poses, timestamps, records = [], [], []
    previous_gray = previous_depth = previous_ts = None
    last_frame = None
    count = 0
    failure = None
    started = time.monotonic()
    try:
        while len(poses) < args.max_frames:
            try:
                frames = pipeline.wait_for_frames(10000)
            except RuntimeError as e:
                if profile.get_device().as_playback().current_status() == rs.playback_status.stopped:
                    break
                raise e
            color = frames.get_color_frame()
            if not color or color.get_frame_number() == last_frame:
                continue
            last_frame = color.get_frame_number()
            count += 1
            if (count-1) % args.stride:
                continue
            frames = align.process(frames)
            color, depth_frame = frames.get_color_frame(), frames.get_depth_frame()
            if not color or not depth_frame:
                continue
            timestamp = color.get_timestamp()/1000
            intr = color.profile.as_video_stream_profile().get_intrinsics()
            rgb = np.asanyarray(color.get_data()).copy()
            if color.profile.format() == rs.format.bgr8:
                rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            elif color.profile.format() != rs.format.rgb8:
                raise RuntimeError('Unexpected color format')
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            depth = np.asanyarray(depth_frame.get_data()).astype(np.float32)*scale
            stats = dict(method='initial', correspondences=0, inliers=0, inlier_ratio=1.0, step_m=0.0,
                         rotation_deg=0.0, median_reprojection_px=0.0)
            if previous_gray is not None:
                try:
                    delta, stats = estimate(previous_gray, gray, previous_depth, intr, timestamp-previous_ts)
                except RuntimeError as lk_error:
                    try:
                        delta, stats = estimate(previous_gray, gray, previous_depth, intr, timestamp-previous_ts, method='orb')
                    except RuntimeError as orb_error:
                        cv2.imwrite(str(args.output/'failure_rgb.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                        np.save(args.output/'failure_depth.npy', depth)
                        raise RuntimeError(f'LK: {lk_error}; ORB: {orb_error}') from orb_error
                # PnP maps previous camera points into current camera coordinates.
                pose = pose @ np.linalg.inv(delta)
            idx = len(poses)
            cv2.imwrite(str(args.output/'rgb'/f'{idx:06d}.png'), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            np.save(args.output/'depth'/f'{idx:06d}.npy', depth)
            poses.append(pose.copy())
            timestamps.append(timestamp)
            records.append(dict(frame=idx, timestamp=timestamp, **stats))
            previous_gray, previous_depth, previous_ts = gray, depth, timestamp
            if idx % 100 == 0:
                print(f'frame {idx}: inliers={stats["inliers"]}, position={pose[:3,3].round(3)}', flush=True)
    except Exception as exc:
        failure = str(exc)
    finally:
        pipeline.stop()
    if not poses:
        raise RuntimeError(f'No poses produced: {failure}')
    matrices = np.array(poses)
    np.savetxt(args.output/'pose/poses.txt', matrices.reshape(-1, 16))
    tum = np.column_stack((timestamps, matrices[:, :3, 3], Rotation.from_matrix(matrices[:, :3, :3]).as_quat()))
    np.savetxt(args.output/'trajectory.tum', tum, fmt='%.9f', header='timestamp tx ty tz qx qy qz qw')
    (args.output/'timestamps.json').write_text(json.dumps(timestamps, indent=2))
    camera = dict(width=intr.width, height=intr.height,
                  intrinsics=[[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]],
                  distortion=list(intr.coeffs), distortion_model=str(intr.model))
    (args.output/'camera_info.json').write_text(json.dumps(camera, indent=2))
    with (args.output/'tracking.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    from daaam.datasets import ImageSequenceDataset
    dataset = ImageSequenceDataset(args.output, depth_scale=1.0,
                                   config={'fps': 1/float(np.median(np.diff(timestamps))) if len(poses)>1 else 10})
    verified = dataset.validate() and all(dataset[i].transform is not None for i in range(len(dataset)))
    report = dict(frames=len(poses), duration_s=timestamps[-1]-timestamps[0],
                  elapsed_s=time.monotonic()-started, stopped_reason=failure,
                  path_length_m=float(np.linalg.norm(np.diff(matrices[:, :3, 3], axis=0), axis=1).sum()),
                  net_translation_m=float(np.linalg.norm(matrices[-1, :3, 3])),
                  min_inlier_ratio=min(r['inlier_ratio'] for r in records),
                  median_reprojection_px=float(np.median([r['median_reprojection_px'] for r in records[1:]])),
                  daaam_loader_valid=bool(verified), pose_convention='T_world_camera, optical axes; world=first camera',
                  method='RGB-D LK forward/backward tracking + PnP/RANSAC + LM; RealSense SDK deprojection',
                  uses_lidar=False, uses_body_trajectory=False,
                  limitations=['No loop closure or global bundle adjustment; accumulated drift is unmeasured.',
                               'RGB and aligned depth exports retain camera distortion; rectify before pinhole-only mapping.',
                               'DAAAM ImageSequenceDataset assumes uniform fps; original timestamps retained separately.'])
    (args.output/'vo_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
    if failure:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
