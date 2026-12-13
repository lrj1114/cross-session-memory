"""Fuse every full-resolution RGB-D frame with depth-weighted sparse GPU TSDF."""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
import triton
import triton.language as tl


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from geometry import (RGBDSource, atomic_json, check_rigid, load_alignment, open3d_module,
                      prefetch_ordered, prepared_frame, write_mesh)


@triton.jit
def integrate_voxels(depth, rgb, coords, indices, extrinsic, tsdf, weight, color, observations,
                     count, width: tl.constexpr, height: tl.constexpr,
                     fx: tl.constexpr, fy: tl.constexpr, cx: tl.constexpr, cy: tl.constexpr,
                     trunc: tl.constexpr, voxel: tl.constexpr, depth_min: tl.constexpr,
                     depth_max: tl.constexpr, block: tl.constexpr):
    i = tl.program_id(0) * block + tl.arange(0, block)
    active = i < count
    x = tl.load(coords + i * 3, active, 0)
    y = tl.load(coords + i * 3 + 1, active, 0)
    z = tl.load(coords + i * 3 + 2, active, 0)
    x_cam = steady_transform(extrinsic, x, y, z)
    y_cam = steady_transform(extrinsic + 4, x, y, z)
    z_cam = steady_transform(extrinsic + 8, x, y, z)
    u = x_cam * fx / tl.maximum(z_cam, depth_min) + cx
    v = y_cam * fy / tl.maximum(z_cam, depth_min) + cy
    col = tl.floor(u + 0.5).to(tl.int32)
    row = tl.floor(v + 0.5).to(tl.int32)
    in_image = active & (z_cam >= depth_min) & (col >= 0) & (col < width) & (row >= 0) & (row < height)
    pixel = row * width + col
    nearest = tl.load(depth + pixel, in_image, 0).to(tl.float32) * 0.001

    # Interpolate only where neighboring depths represent a continuous surface.
    col0 = tl.floor(u).to(tl.int32)
    row0 = tl.floor(v).to(tl.int32)
    has_neighbors = in_image & (col0 >= 0) & (col0 + 1 < width) & (row0 >= 0) & (row0 + 1 < height)
    p00 = row0 * width + col0
    z00 = tl.load(depth + p00, has_neighbors, 0).to(tl.float32) * 0.001
    z01 = tl.load(depth + p00 + 1, has_neighbors, 0).to(tl.float32) * 0.001
    z10 = tl.load(depth + p00 + width, has_neighbors, 0).to(tl.float32) * 0.001
    z11 = tl.load(depth + p00 + width + 1, has_neighbors, 0).to(tl.float32) * 0.001
    minimum = tl.minimum(tl.minimum(z00, z01), tl.minimum(z10, z11))
    maximum = tl.maximum(tl.maximum(z00, z01), tl.maximum(z10, z11))
    dx = u - col0
    dy = v - row0
    upper = z00 + dx * (z01 - z00)
    lower = z10 + dx * (z11 - z10)
    reading = tl.where(has_neighbors & (minimum > 0) & (maximum - minimum <= 0.2),
                       upper + dy * (lower - upper), nearest)
    sdf = reading - z_cam
    valid = in_image & (reading >= depth_min) & (reading < depth_max) & (sdf > -trunc)

    # A closer observation gives stronger evidence for the same voxel.
    ratio = 3.0 / tl.maximum(z_cam, depth_min)
    scaled_weight = tl.minimum(ratio * ratio * ratio * ratio, 32.0)
    tail_weight = tl.minimum(1.0, tl.maximum(0.0, (trunc + sdf) / (trunc - voxel)))
    incoming = scaled_weight * tail_weight
    target = tl.load(indices + i, active, 0)
    previous = tl.load(weight + target, valid, 0.0)
    combined = previous + incoming
    alpha = incoming / tl.maximum(combined, 1.0e-8)
    old_tsdf = tl.load(tsdf + target, valid, 0.0)
    observed_tsdf = tl.minimum(sdf / trunc, 1.0)
    tl.store(tsdf + target, old_tsdf + alpha * (observed_tsdf - old_tsdf), valid)
    tl.store(weight + target, combined, valid)
    seen = tl.load(observations + target, valid, 0.0)
    tl.store(observations + target, seen + 1.0, valid)
    for channel in tl.static_range(3):
        old_color = tl.load(color + target * 3 + channel, valid, 0.0)
        new_color = tl.load(rgb + pixel * 3 + channel, valid, 0).to(tl.float32)
        tl.store(color + target * 3 + channel, old_color + alpha * (new_color - old_color), valid)


@triton.jit
def steady_transform(pose, x, y, z):
    return tl.load(pose) * x + tl.load(pose + 1) * y + tl.load(pose + 2) * z + tl.load(pose + 3)


def torch_view(tensor):
    return torch.from_dlpack(tensor.to_dlpack())


def select_frames(start, stop, exclude_report):
    excluded = set()
    if exclude_report is not None:
        sample = json.loads(exclude_report.read_text())['sample_frames']
        if not sample or any(type(frame) is not int or not start <= frame < stop for frame in sample):
            raise ValueError('Excluded sample frames must fall inside the requested frame range')
        excluded = set(sample)
        if len(excluded) != len(sample):
            raise ValueError('Excluded sample frames must be unique')
    selected = [frame for frame in range(start, stop) if frame not in excluded]
    if not selected:
        raise ValueError('At least one frame needs to contribute to reconstruction')
    return selected, sorted(excluded)


def reconstruct(args):
    started = perf_counter()
    output = args.output.resolve()
    metrics = output.with_suffix('.metrics.json')
    frames_file = output.with_suffix('.frames.json')
    if output.suffix != '.ply' or any(item.exists() for item in (output, metrics, frames_file)):
        raise ValueError(f'Expected a new PLY destination: {output}')
    if not (0 < args.depth_min < args.depth_max < 65 and args.voxel_size > 0 and args.trunc_voxels > 1
            and args.readers > 0 and args.weight_threshold > 0 and args.start >= 0):
        raise ValueError('invalid fusion settings')
    cv2.setNumThreads(1)
    o3d = open3d_module()
    core = o3d.core
    device = core.Device('CUDA:0')
    dataset = RGBDSource(args.source, with_poses=True)
    check_rigid(dataset.poses, 'camera trajectory')
    alignment = load_alignment(args.pose_transform)
    stop = min(len(dataset.times), args.start + args.limit) if args.limit is not None else len(dataset.times)
    if stop <= args.start:
        raise ValueError('frames must be within recording')
    indices, excluded = select_frames(args.start, stop, args.exclude_sample_frames)
    poses = alignment @ dataset.poses[indices]
    extrinsics = np.linalg.inv(poses)
    extrinsics_dev = torch.as_tensor(extrinsics.astype(np.float32), device='cuda')
    height, width = dataset.shape
    camera = core.Tensor(dataset.k)
    grid = o3d.t.geometry.VoxelBlockGrid(
        attr_names=('tsdf', 'weight', 'color', 'observations'), attr_dtypes=(core.float32,) * 4,
        attr_channels=(1, 1, 3, 1), voxel_size=args.voxel_size, block_resolution=8,
        block_count=16000, device=device)
    hashmap = grid.hashmap()
    load = partial(prepared_frame, dataset, (width, height), args.depth_min, args.depth_max, args.motion_evidence_dir)
    setup_s = perf_counter() - started
    print(json.dumps({'stage': 'weighted.start', 'frames': len(indices), 'excluded_frames': len(excluded),
                      'resolution': [width, height]}), flush=True)
    fused = []
    fusion_started = perf_counter()
    for offset, (frame, (rgb, depth)) in enumerate(zip(indices, prefetch_ordered(indices, load, args.readers))):
        depth_dev = core.Tensor(depth, device=device)
        depth_image = o3d.t.geometry.Image(depth_dev)
        blocks = grid.compute_unique_block_coordinates(depth_image, camera, core.Tensor(extrinsics[offset]),
                                                       1000.0, args.depth_max, args.trunc_voxels)
        if len(blocks) == 0:
            continue
        hashmap.activate(blocks)
        buf_indices, _ = hashmap.find(blocks)
        coords, flat_indices = grid.voxel_coordinates_and_flattened_indices(buf_indices)
        rgb_dev = core.Tensor(rgb, device=device)
        # Look up backing buffers after activation, which may have grown the hash map.
        attrs = [torch_view(grid.attribute(name)) for name in ('tsdf', 'weight', 'color', 'observations')]
        thread_count = 256
        integrate_voxels[(triton.cdiv(len(coords), thread_count),)](
            torch_view(depth_dev), torch_view(rgb_dev), torch_view(coords), torch_view(flat_indices),
            extrinsics_dev[offset], *attrs, len(coords), width, height,
            float(dataset.k[0, 0]), float(dataset.k[1, 1]), float(dataset.k[0, 2]), float(dataset.k[1, 2]),
            args.trunc_voxels * args.voxel_size, args.voxel_size, args.depth_min, args.depth_max, thread_count)
        fused.append(frame)
        if (offset + 1) % 200 == 0:
            print(json.dumps({'stage': 'weighted.fusion', 'integrated_frames': len(fused),
                              'elapsed_s': round(perf_counter() - fusion_started, 2)}), flush=True)
    # Open3D's extraction accepts a weight threshold. Use the actual number of
    # supporting frame observations so near-range weighting cannot bypass it.
    torch_view(grid.attribute('weight')).copy_(torch_view(grid.attribute('observations')))
    torch.cuda.synchronize()
    fusion_s = perf_counter() - fusion_started
    extraction_started = perf_counter()
    mesh = grid.extract_triangle_mesh(weight_threshold=args.weight_threshold).cpu()
    if not len(mesh.triangle.indices):
        raise RuntimeError('weighted fusion produced no triangles')
    np.clip(mesh.vertex.colors.numpy(), 0, 1, out=mesh.vertex.colors.numpy())
    extraction_s = perf_counter() - extraction_started
    write_started = perf_counter()
    write_mesh(mesh, output, o3d)
    write_s = perf_counter() - write_started
    report = {'method': 'sparse projective TSDF with inverse-quartic depth weights, adaptive depth interpolation, and back-surface falloff',
              'source': str(dataset.path.resolve()), 'output': str(output), 'old_mesh_used': False,
              'camera_pose_input': str((dataset.path / 'pose/poses.txt').resolve()),
              'pose_transform': str(args.pose_transform.resolve()) if args.pose_transform else None,
              'target_from_recording': alignment.tolist(), 'motion_evidence': str(args.motion_evidence_dir.resolve()),
              'coordinate_frame': 'alignment_target' if args.pose_transform else 'recording_pose_frame',
              'source_frame_range': [args.start, stop], 'source_dataset_frames': len(dataset.times),
              'source_frames': stop - args.start, 'source_duration_s': float(dataset.times[stop - 1] - dataset.times[args.start]),
              'source_path_length_m': float(np.linalg.norm(np.diff(dataset.poses[args.start:stop, :3, 3], axis=0), axis=1).sum()),
              'excluded_frames': len(excluded),
              'excluded_frames_report': str(args.exclude_sample_frames.resolve()) if args.exclude_sample_frames else None,
              'selected_frames': len(indices), 'integrated_frames': len(fused), 'skipped_frames': len(indices) - len(fused),
              'resolution': [width, height], 'camera_intrinsics': dataset.k.tolist(), 'voxel_size_m': args.voxel_size,
              'truncation_voxels': args.trunc_voxels, 'weight_threshold': args.weight_threshold,
              'depth_m': [args.depth_min, args.depth_max], 'frames_indices': str(frames_file),
              'device': 'CUDA:0', 'open3d_version': o3d.__version__, 'vertices': len(mesh.vertex.positions),
              'triangles': len(mesh.triangle.indices), 'setup_s': round(setup_s, 3), 'fusion_s': round(fusion_s, 3),
              'extraction_s': round(extraction_s, 3), 'write_s': round(write_s, 3), 'elapsed_s': round(perf_counter() - started, 3)}
    atomic_json(frames_file, {'source_frame_range': [args.start, stop], 'selected_frame_indices': indices,
                              'excluded_frame_indices': excluded,
                              'integrated_frame_indices': fused, 'skipped_frame_indices': sorted(set(indices) - set(fused)),
                              'integrated_camera_positions_m': (alignment @ dataset.poses[fused])[:, :3, 3].tolist()})
    atomic_json(metrics, report)
    print(json.dumps({'stage': 'weighted.complete', **report}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--motion-evidence-dir', type=Path, required=True)
    parser.add_argument('--pose-transform', type=Path)
    parser.add_argument('--start', type=int, default=0)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--exclude-sample-frames', type=Path, help='comparison JSON containing sample_frames to hold out')
    parser.add_argument('--voxel-size', type=float, default=0.075)
    parser.add_argument('--trunc-voxels', type=float, default=4.0)
    parser.add_argument('--weight-threshold', type=float, default=2.0)
    parser.add_argument('--depth-min', type=float, default=0.25)
    parser.add_argument('--depth-max', type=float, default=8.5)
    parser.add_argument('--readers', type=int, default=6)
    reconstruct(parser.parse_args())
