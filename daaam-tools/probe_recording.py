"""Extract a small aligned RGB-D sample and test the unmodified DAAAM loader.

Run with ~/.venvs/daaam-probe/bin/python. Camera/body identity is a user assumption.
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

SOURCE = Path('/home/jialianzheng/20260827_151638')
OUT = Path('/home/jialianzheng/daaam-probe/20260827_151638')
for sub in ('rgb', 'depth'):
    (OUT / sub).mkdir(parents=True, exist_ok=True)
with (SOURCE / 'lidar/trajectory.csv').open() as f:
    trajectory = list(csv.DictReader(f))
pose_times = np.array([float(r['pose_host_time_s']) for r in trajectory])
pipeline = rs.pipeline()
config = rs.config()
config.enable_device_from_file('/home/jialianzheng/daaam-probe/realsense-prefix.bag', repeat_playback=False)
config.enable_stream(rs.stream.color)
config.enable_stream(rs.stream.depth)
profile = pipeline.start(config)
playback = profile.get_device().as_playback()
playback.set_real_time(False)
scale = profile.get_device().first_depth_sensor().get_depth_scale()
align = rs.align(rs.stream.color)
frames = []
try:
    for attempt in range(30):
        fs = align.process(pipeline.wait_for_frames(30000))
        color, depth = fs.get_color_frame(), fs.get_depth_frame()
        if not color or not depth:
            raise RuntimeError('Missing synchronized color/depth')
        if color.get_timestamp() / 1000 < pose_times[0]:
            continue
        if np.min(np.abs(pose_times - color.get_timestamp() / 1000)) > 0.1:
            continue
        index = len(frames)
        rgb = np.asanyarray(color.get_data())
        fmt = color.profile.format()
        if fmt == rs.format.rgb8:
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        elif fmt == rs.format.bgr8:
            bgr = rgb
        else:
            raise RuntimeError(f'Unsupported color format: {fmt}')
        metres = np.asanyarray(depth.get_data()).astype(np.float32) * scale
        cv2.imwrite(str(OUT / 'rgb' / f'{index:06d}.png'), bgr)
        np.save(OUT / 'depth' / f'{index:06d}.npy', metres)
        intr = color.profile.as_video_stream_profile().get_intrinsics()
        camera = dict(width=intr.width, height=intr.height,
                      intrinsics=[[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]],
                      distortion=list(intr.coeffs), distortion_model=str(intr.model))
        frames.append(dict(index=index, timestamp_ms=color.get_timestamp(),
                           timestamp_domain=str(color.get_frame_timestamp_domain()),
                           color_frame=color.get_frame_number(),
                           depth_frame=depth.get_frame_number(),
                           depth_valid_fraction=float(np.mean(metres > 0))))
        if len(frames) == 10:
            break
finally:
    pipeline.stop()
(OUT / 'camera_info.json').write_text(json.dumps(camera, indent=2))
(OUT / 'timestamps.json').write_text(json.dumps(frames, indent=2))

nearest = []
poses = []
from scipy.spatial.transform import Rotation
for frame in frames:
    t = frame['timestamp_ms'] / 1000
    idx = int(np.argmin(np.abs(pose_times - t)))
    nearest.append(float(abs(pose_times[idx] - t)))
    row = trajectory[idx]
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat([float(row[k]) for k in ('qx', 'qy', 'qz', 'qw')]).as_matrix()
    T[:3, 3] = [float(row[k]) for k in ('x', 'y', 'z')]
    poses.append(T.reshape(-1))
(OUT / 'pose').mkdir(exist_ok=True)
np.savetxt(OUT / 'pose/poses.txt', np.array(poses))
(OUT / 'ASSUMPTIONS.txt').write_text(
    'Per explicit user instruction, camera optical frame is treated as body frame. '
    'This is an uncalibrated approximation. No lidar point clouds are used. '
    'Body poses are matched by nearest pose_host_time_s to RealSense global timestamps. '
    'Check timestamps.json and probe_report.json before interpreting a map.\n')

sys.path.insert(0, '/home/jialianzheng/DAAAM/src')
from daaam.datasets import ImageSequenceDataset
dataset = ImageSequenceDataset(OUT, depth_scale=1.0)
loaded = [dataset[i] for i in range(len(dataset))]
assert dataset.validate()
assert all(f.rgb_image.shape[:2] == f.depth_image.shape for f in loaded)
report = dict(sample_frames=len(dataset), loader_valid=dataset.validate(),
              rgb_shape=list(loaded[0].rgb_image.shape),
              depth_shape=list(loaded[0].depth_image.shape), depth_units='metres',
              original_depth_scale=scale, camera=camera,
              valid_depth_fraction=[f['depth_valid_fraction'] for f in frames],
              trajectory_rows=len(trajectory),
              trajectory_pose_frames=sorted({r['child_frame_id'] for r in trajectory}),
              nearest_pose_host_timestamp_delta_s=nearest,
              camera_pose_available=loaded[0].transform is not None,
              camera_body_transform_assumption='identity, explicitly requested by user',
              limitation='Input loading test only; no DAAAM model inference or Hydra mapping yet. '
                         'Poses use an uncalibrated camera=body approximation.')
(OUT / 'probe_report.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
