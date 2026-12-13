"""Rectify an RGB-D VO sample and export a pinhole DAAAM dataset.

The remap is inverted numerically from SDK deprojection, so inverse
Brown-Conrady coefficients are never passed as a forward OpenCV model.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import pyrealsense2 as rs
from scipy.spatial.transform import Rotation

parser = argparse.ArgumentParser()
parser.add_argument('--source', type=Path, default=Path('/home/jialianzheng/daaam-probe/vo-60s-30fps'))
parser.add_argument('--output', type=Path, default=Path('/home/jialianzheng/daaam-runtime/data/realsense-60s'))
parser.add_argument('--stride', type=int, default=3)
args = parser.parse_args()
if args.output.exists():
    raise FileExistsError(args.output)
for sub in ('rgb', 'depth', 'pose'):
    (args.output/sub).mkdir(parents=True, exist_ok=True)
camera = json.loads((args.source/'camera_info.json').read_text())
K = np.array(camera['intrinsics'])
w, h = camera['width'], camera['height']
intr = rs.intrinsics()
intr.width, intr.height = w, h
intr.fx, intr.fy, intr.ppx, intr.ppy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
intr.coeffs = camera['distortion']
intr.model = getattr(rs.distortion, camera['distortion_model'].split('.')[-1])
print('Building SDK deprojection map', flush=True)
deprojected = np.array([rs.rs2_deproject_pixel_to_point(intr, [float(x), float(y)], 1.0)
                       for y in range(h) for x in range(w)], dtype=np.float32).reshape(h, w, 3)
forward_x = deprojected[:, :, 0]*intr.fx+intr.ppx
forward_y = deprojected[:, :, 1]*intr.fy+intr.ppy
grid_x, grid_y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
map_x, map_y = grid_x.copy(), grid_y.copy()
for _ in range(12):
    got_x = cv2.remap(forward_x, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    got_y = cv2.remap(forward_y, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    map_x += grid_x-got_x
    map_y += grid_y-got_y
valid = (map_x >= 0) & (map_x < w-1) & (map_y >= 0) & (map_y < h-1)
rx = cv2.remap(forward_x, map_x, map_y, cv2.INTER_LINEAR)
ry = cv2.remap(forward_y, map_x, map_y, cv2.INTER_LINEAR)
residual = np.sqrt((rx-grid_x)**2+(ry-grid_y)**2)
valid &= residual < 0.05
map_x[~valid] = -1
map_y[~valid] = -1
print('Rectification valid fraction:',float(valid.mean()),flush=True)
poses = np.loadtxt(args.source/'pose/poses.txt').reshape(-1, 4, 4)
timestamps = json.loads((args.source/'timestamps.json').read_text())
selected = list(range(0, len(poses), args.stride))
# Choose a nominal upright world convention (x forward, y left, z up).
# This changes only the arbitrary world frame, not camera optical axes.
world_change = np.eye(4)
world_change[:3, :3] = [[0, 0, 1], [-1, 0, 0], [0, -1, 0]]
output_poses = np.array([world_change @ poses[i] for i in selected])
for idx, source_idx in enumerate(selected):
    rgb = cv2.imread(str(args.source/'rgb'/f'{source_idx:06d}.png'))
    depth = np.load(args.source/'depth'/f'{source_idx:06d}.npy')
    rgb = cv2.remap(rgb, map_x, map_y, cv2.INTER_LINEAR)
    depth = cv2.remap(depth, map_x, map_y, cv2.INTER_NEAREST)
    cv2.imwrite(str(args.output/'rgb'/f'{idx:06d}.png'), rgb)
    np.save(args.output/'depth'/f'{idx:06d}.npy', depth)
    if idx % 100 == 0:
        print(f'Prepared {idx}/{len(selected)} frames',flush=True)
np.savetxt(args.output/'pose/poses.txt', output_poses.reshape(-1, 16))
sample_ts = [timestamps[i] for i in selected]
(args.output/'timestamps.json').write_text(json.dumps(sample_ts))
camera.update(distortion=[0.0]*5, distortion_model='none')
(args.output/'camera_info.json').write_text(json.dumps(camera,indent=2))
manifest = dict(source=str(args.source), frames=len(selected), stride=args.stride,
                duration_s=sample_ts[-1]-sample_ts[0], depth_units='metres',
                rectification_valid_fraction=float(valid.mean()),
                rectification_max_residual_px=float(residual[valid].max()),
                nominal_fps=1/float(np.median(np.diff(sample_ts))),
                world_change=world_change.tolist(),
                gravity_note='Nominal axis rotation only; no IMU gravity estimation or body transform.',
                pose_source='Camera-only RGB-D VO; no lidar/body trajectory')
trajectory_metadata=args.source/'trajectory_metadata.json'
if trajectory_metadata.exists():
    trajectory=json.loads(trajectory_metadata.read_text())
    manifest['pose_source']=trajectory['pose_source']
    manifest['trajectory_metadata']=str(trajectory_metadata)
    manifest['loop_constraints_used']=trajectory['loops_used']
    manifest['uses_endpoint_identity_prior']=trajectory['uses_endpoint_identity_prior']
(args.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2))
