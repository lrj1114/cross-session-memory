"""Fuse recorded aligned RGB-D into a new colored TSDF surface in map coordinates."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import math
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

os.environ.setdefault('OMP_NUM_THREADS', '4')

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
PROJECT = V2.parents[2]
sys.path.insert(0, str(V2))
from ingestion import RGBDSource, atomic_json


def open3d_module():
    try:
        import open3d
    except ImportError as error:
        if error.name != 'open3d':
            raise
        sys.path.append(str(PROJECT / 'daaam-runtime/geometry-audit-deps'))
        import open3d
    return open3d


def check_rigid(matrix, label):
    if matrix.shape[-2:] != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError(f'{label} has invalid shape or non-finite coordinates')
    rotations = matrix[..., :3, :3]
    if (not np.allclose(matrix[..., 3, :], [0, 0, 0, 1], atol=1e-4)
            or not np.allclose(rotations @ rotations.swapaxes(-1, -2), np.eye(3), atol=2e-3)
            or not np.allclose(np.linalg.det(rotations), 1.0, atol=2e-3)):
        raise ValueError(f'{label} must contain rigid 4×4 transforms')


def load_alignment(path):
    if path is None:
        return np.eye(4)
    raw = json.loads(path.read_text())
    if isinstance(raw, dict):
        raw = raw['T_target_from_source']
    matrix = np.asarray(raw, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError('alignment must provide one rigid transform')
    check_rigid(matrix, 'alignment')
    return matrix


def keyframes(poses, times, start, stop, step, distance, angle_deg, max_gap):
    trajectory = poses[:, :3, 3]
    along_route = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(trajectory, axis=0), axis=1))))
    frames = [start]
    minimum_rotation_trace = 1 + 2 * math.cos(math.radians(angle_deg))
    for index in range(start + step, stop, step):
        last = frames[-1]
        trace = float(np.sum(poses[last, :3, :3] * poses[index, :3, :3]))
        if (along_route[index] - along_route[last] >= distance or trace <= minimum_rotation_trace
                or times[index] - times[last] >= max_gap):
            frames.append(index)
    if frames[-1] != stop - 1:
        frames.append(stop - 1)
    return frames, float(along_route[stop - 1] - along_route[start])


def prepared_frame(source, scaled_size, depth_min, depth_max, motion_dir, frame):
    rgb, depth = source.read(frame)
    if motion_dir is not None:
        stamp = int(float(source.times[frame]) * 1e9)
        path = motion_dir / f'{stamp}.bin'
        motion = np.fromfile(path, dtype=np.uint8)
        if motion.size != depth.size:
            raise ValueError(f'invalid motion mask for RGB-D frame {frame}: {path}')
        depth[motion.reshape(depth.shape) != 0] = 0
    if scaled_size != rgb.shape[1::-1]:
        rgb = cv2.resize(rgb, scaled_size, interpolation=cv2.INTER_AREA)
        depth = cv2.resize(depth, scaled_size, interpolation=cv2.INTER_NEAREST_EXACT)
    depth[~np.isfinite(depth) | (depth < depth_min) | (depth >= depth_max)] = 0
    return rgb, np.rint(depth * 1000.0).astype(np.uint16)


def prefetch_ordered(frames, load_frame, readers):
    with ThreadPoolExecutor(max_workers=readers) as pool:
        remaining = iter(frames)
        pending = deque(pool.submit(load_frame, index) for index in frames[:readers * 2])
        for _ in range(len(pending)):
            next(remaining)
        while pending:
            current = pending.popleft().result()
            following = next(remaining, None)
            if following is not None:
                pending.append(pool.submit(load_frame, following))
            yield current


def write_mesh(mesh, target, o3d):
    target.parent.mkdir(parents=True, exist_ok=True)
    # The suffix selects Open3D's binary PLY writer.
    with NamedTemporaryFile(dir=target.parent, suffix='.ply', delete=False) as handle:
        tmp = Path(handle.name)
    try:
        if not o3d.t.io.write_triangle_mesh(str(tmp), mesh, write_ascii=False, write_vertex_normals=False):
            raise RuntimeError(f'Open3D failed to write {target}')
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)


def reconstruct(args):
    started = perf_counter()
    if args.output.suffix.lower() != '.ply':
        raise ValueError('output must be a .ply file')
    metrics_path = args.output.with_suffix('.metrics.json')
    frames_path = args.output.with_suffix('.frames.json')
    if any(path.exists() for path in (args.output, metrics_path, frames_path)):
        raise FileExistsError(f'output already exists: {args.output}')
    if not (0 < args.depth_min < args.depth_max < 65 and args.voxel_size > 0
            and 0 < args.scale <= 1 and args.frame_step >= 1 and args.max_gap_s > 0
            and args.translation_m > 0 and 0 < args.rotation_deg <= 180 and args.readers >= 1
            and args.block_count >= 1 and args.block_resolution >= 2 and args.weight_threshold > 0
            and args.trunc_voxels > 0 and args.progress_every >= 1):
        raise ValueError('invalid fusion or sampling configuration')
    if args.motion_evidence_dir is not None and not args.motion_evidence_dir.is_dir():
        raise FileNotFoundError(args.motion_evidence_dir)
    cv2.setNumThreads(1)
    o3d = open3d_module()
    core = o3d.core
    device = core.Device(args.device)
    if str(device).startswith('CUDA') and (not core.cuda.is_available() or device.get_id() >= core.cuda.device_count()):
        raise RuntimeError(f'Open3D cannot open {args.device}')
    src = RGBDSource(args.source, with_poses=True)
    check_rigid(src.poses, 'camera trajectory')
    alignment = load_alignment(args.pose_transform)
    stop = min(args.start + args.limit, len(src.times)) if args.limit is not None else len(src.times)
    if not 0 <= args.start < stop:
        raise ValueError('frame range is empty or outside the RGB-D recording')
    selected, path_m = keyframes(src.poses, src.times, args.start, stop, args.frame_step,
                                 args.translation_m, args.rotation_deg, args.max_gap_s)
    poses = alignment @ src.poses[selected]
    # RGB-D stores world-from-camera while projective TSDF needs camera-from-world.
    extrinsics = np.linalg.inv(poses)
    height, width = src.shape
    scaled_size = (round(width * args.scale), round(height * args.scale))
    if min(scaled_size) < 2:
        raise ValueError('scaled images must be at least 2×2')
    sx, sy = scaled_size[0] / width, scaled_size[1] / height
    k = src.k.copy()
    k[0, :2] *= sx
    k[1, :2] *= sy
    k[0, 2], k[1, 2] = (k[0, 2] + 0.5) * sx - 0.5, (k[1, 2] + 0.5) * sy - 0.5
    camera = core.Tensor(k)
    grid = o3d.t.geometry.VoxelBlockGrid(
        attr_names=('tsdf', 'weight', 'color'),
        attr_dtypes=(core.float32, core.float32, core.float32),
        attr_channels=(1, 1, 3),
        voxel_size=args.voxel_size,
        block_resolution=args.block_resolution,
        block_count=args.block_count,
        device=device,
    )
    prepared = partial(prepared_frame, src, scaled_size, args.depth_min, args.depth_max, args.motion_evidence_dir)
    integrated = []
    skipped = []
    setup_s = perf_counter() - started
    fusion_started = perf_counter()
    print(json.dumps({'stage': 'geometry.start', 'selected_frames': len(selected), 'source_frames': stop - args.start,
                      'device': args.device, 'voxel_m': args.voxel_size, 'resolution': scaled_size}), flush=True)
    for count, (index, extrinsic, images) in enumerate(zip(selected, extrinsics, prefetch_ordered(selected, prepared, args.readers)), 1):
        rgb, depth = images
        if np.count_nonzero(depth) < 128:
            skipped.append(index)
            continue
        pose = core.Tensor(extrinsic)
        depth_tensor = o3d.t.geometry.Image(core.Tensor(depth, device=device))
        color_tensor = o3d.t.geometry.Image(core.Tensor(rgb, device=device))
        blocks = grid.compute_unique_block_coordinates(depth_tensor, camera, pose, 1000.0, args.depth_max, args.trunc_voxels)
        if len(blocks) == 0:
            skipped.append(index)
            continue
        grid.integrate(blocks, depth_tensor, color_tensor, camera, pose, 1000.0, args.depth_max, args.trunc_voxels)
        integrated.append(index)
        if count % args.progress_every == 0 or count == len(selected):
            print(json.dumps({'stage': 'geometry.fusion', 'selected_processed': count, 'integrated': len(integrated),
                              'selected_frames': len(selected), 'elapsed_s': round(perf_counter() - fusion_started, 2)}), flush=True)
    if not integrated:
        raise RuntimeError('no frame could contribute to the TSDF volume')
    fusion_s = perf_counter() - fusion_started
    extraction_started = perf_counter()
    mesh = grid.extract_triangle_mesh(weight_threshold=args.weight_threshold).cpu()
    vertices = len(mesh.vertex.positions)
    triangles = len(mesh.triangle.indices)
    if not vertices or not triangles:
        raise RuntimeError('TSDF fusion produced no surface at the configured observation threshold')
    colors = mesh.vertex.colors.numpy()
    np.clip(colors, 0, 1, out=colors)
    extraction_s = perf_counter() - extraction_started
    write_started = perf_counter()
    write_mesh(mesh, args.output, o3d)
    write_s = perf_counter() - write_started
    positions = mesh.vertex.positions.numpy()
    elapsed = perf_counter() - started
    report = {
        'method': 'Open3D sparse projective TSDF RGB-D fusion',
        'source': str(args.source.resolve()),
        'output': str(args.output.resolve()),
        'coordinate_frame': 'alignment_target' if args.pose_transform else 'recording_pose_frame',
        'camera_pose_input': str((args.source / 'pose' / 'poses.txt').resolve()),
        'pose_transform': str(args.pose_transform.resolve()) if args.pose_transform else None,
        'target_from_recording': alignment.tolist(),
        'motion_evidence': str(args.motion_evidence_dir.resolve()) if args.motion_evidence_dir else None,
        'source_frame_range': [args.start, stop],
        'source_dataset_frames': len(src.times),
        'source_frames': stop - args.start,
        'source_duration_s': float(src.times[stop - 1] - src.times[args.start]),
        'source_path_length_m': round(path_m, 3),
        'selected_frames': len(selected),
        'integrated_frames': len(integrated),
        'skipped_frames': len(skipped),
        'sampling': {'translation_m': args.translation_m, 'rotation_deg': args.rotation_deg, 'max_gap_s': args.max_gap_s,
                     'source_frame_step': args.frame_step},
        'frame_indices': str(frames_path.resolve()),
        'resolution': list(scaled_size),
        'camera_intrinsics': k.tolist(),
        'voxel_size_m': args.voxel_size,
        'truncation_voxels': args.trunc_voxels,
        'weight_threshold': args.weight_threshold,
        'depth_m': [args.depth_min, args.depth_max],
        'device': args.device,
        'open3d_version': o3d.__version__,
        'vertices': vertices,
        'triangles': triangles,
        'bounds_m': [positions.min(axis=0).tolist(), positions.max(axis=0).tolist()],
        'setup_s': round(setup_s, 3),
        'fusion_s': round(fusion_s, 3),
        'extraction_s': round(extraction_s, 3),
        'write_s': round(write_s, 3),
        'elapsed_s': round(elapsed, 3),
        'old_mesh_used': False,
    }
    integrated_poses = alignment @ src.poses[integrated]
    atomic_json(frames_path, {'source_frame_range': [args.start, stop], 'selected_frame_indices': selected,
                              'integrated_frame_indices': integrated, 'skipped_frame_indices': skipped,
                              'integrated_camera_positions_m': integrated_poses[:, :3, 3].tolist()})
    atomic_json(metrics_path, report)
    print(json.dumps({'stage': 'geometry.complete', **report}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True, help='aligned RGB-D dataset with camera-to-world poses')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pose-transform', type=Path, help='explicit target-from-recording matrix or alignment JSON')
    parser.add_argument('--motion-evidence-dir', type=Path, help='optional existing timestamp-aligned motion masks')
    parser.add_argument('--device', default='CUDA:0')
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--limit', type=int, help='max source frames attempted after start')
    parser.add_argument('--frame-step', type=int, default=1)
    parser.add_argument('--translation-m', type=float, default=.25)
    parser.add_argument('--rotation-deg', type=float, default=5)
    parser.add_argument('--max-gap-s', type=float, default=.75)
    parser.add_argument('--scale', type=float, default=.5)
    parser.add_argument('--voxel-size', type=float, default=.075)
    parser.add_argument('--depth-min', type=float, default=.25)
    parser.add_argument('--depth-max', type=float, default=8.5)
    parser.add_argument('--trunc-voxels', type=float, default=4.0)
    parser.add_argument('--weight-threshold', type=float, default=2.0)
    parser.add_argument('--block-resolution', type=int, default=8)
    parser.add_argument('--block-count', type=int, default=16000)
    parser.add_argument('--readers', type=int, default=6)
    parser.add_argument('--progress-every', type=int, default=100)
    reconstruct(parser.parse_args())


if __name__ == '__main__':
    main()
