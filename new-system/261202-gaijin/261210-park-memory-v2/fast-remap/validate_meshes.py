"""Compare freshly fused and prior meshes against the same held-out RGB-D depths."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np


HERE = Path(__file__).resolve().parent
V2 = HERE.parent
ROOT = V2.parents[2]
SESSION_IDS = ("20260813_152548", "20260827_151638")
ALIGNMENT = V2.parent / "verification/phase1-gdino-sam2/align-0827-to-0813.json"
sys.path.insert(0, str(ROOT / "daaam-runtime/geometry-audit-deps"))
sys.path.insert(0, str(V2))

import open3d as o3d

from ingestion import RGBDSource, atomic_json
from reused_localization.live_bridge import pose_matrix


def source_transform(sid):
    if sid == SESSION_IDS[0]:
        return np.eye(4)
    alignment = json.loads(ALIGNMENT.read_text())
    if (alignment["source_session"], alignment["target_session"]) != (sid, SESSION_IDS[0]):
        raise ValueError("Archived second-session transform has unexpected endpoints")
    return pose_matrix(alignment["T_target_from_source"])


def file_sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def pick_validation_frames(frames, manifest, maximum):
    recorded = json.loads(manifest.read_text())
    if recorded.get('source_frame_range') != [0, frames]:
        raise ValueError('The reconstruction must cover the whole RGB-D session')
    selected = recorded.get('integrated_frame_indices')
    if not isinstance(selected, list) or not selected or any(type(frame) is not int for frame in selected):
        raise ValueError(f"Could not read integrated frame IDs from {manifest}")
    if sorted(set(selected)) != selected or any(not 0 <= frame < frames for frame in selected):
        raise ValueError(f"Unsorted, invalid, or duplicate frame IDs in {manifest}")
    reserved = np.setdiff1d(np.arange(frames), np.asarray(selected), assume_unique=True)
    if len(reserved) < maximum:
        raise ValueError('There are too few held-out frames to run the prescribed validation')
    return selected, reserved[np.linspace(0, len(reserved) - 1, maximum, dtype=int)]


def ray_sets(dataset, frames, transform, pixel_stride, depth_max):
    rows, columns = np.mgrid[pixel_stride // 2:dataset.shape[0]:pixel_stride,
                             pixel_stride // 2:dataset.shape[1]:pixel_stride]
    pixels = np.column_stack((columns.ravel(), rows.ravel(), np.ones(rows.size)))
    directions = np.linalg.solve(dataset.k, pixels.T).T
    for frame in frames:
        depth = np.load(dataset.path / f'depth/{frame:06d}.npy', allow_pickle=False)
        expected = depth[rows, columns].ravel()
        valid = np.isfinite(expected) & (expected >= 0.5) & (expected <= depth_max)
        native = dataset.poses[frame]
        recast = transform @ native
        rays = []
        for pose in (native, recast):
            world_directions = directions[valid] @ pose[:3, :3].T
            rays.append(np.column_stack((np.broadcast_to(pose[:3, 3], world_directions.shape),
                                         world_directions)).astype(np.float32))
        if valid.any():
            yield int(frame), expected[valid], rays


def evaluate(path, samples, ray_index, max_depth):
    model = o3d.io.read_triangle_mesh(str(path))
    if model.is_empty() or not model.has_triangles():
        raise ValueError(f'Missing triangles in {path}')
    if not np.isfinite(np.asarray(model.vertices)).all():
        raise ValueError(f'Non-finite vertices in {path}')
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(model))
    rows = []
    errors = []
    rays_total = 0
    for frame, expected, ray_values in samples:
        raw = scene.cast_rays(o3d.core.Tensor(ray_values[ray_index]), nthreads=4)['t_hit'].numpy()
        valid = np.isfinite(raw) & (raw > 0) & (raw <= max_depth + 0.25)
        delta = np.abs(raw[valid] - expected[valid])
        rays_total += len(raw)
        errors.append(delta)
        rows.append({'frame': frame, 'rgbd_depth_rays': len(raw), 'mesh_hits': len(delta),
                     'within_20cm': int((delta <= .20).sum())})
    delta = np.concatenate(errors)
    if not len(delta):
        raise RuntimeError(f'No valid rendered depth in {path}')
    return {'mesh': str(path), 'sha256': file_sha(path), 'vertices': len(model.vertices),
            'triangles': len(model.triangles), 'has_rgb': model.has_vertex_colors(),
            'rgbd_depth_rays': rays_total, 'mesh_hits': len(delta), 'coverage': len(delta)/rays_total,
            'within_20cm_of_all_valid_depth': float((delta <= .20).sum()/rays_total),
            'median_abs_depth_error_m': float(np.median(delta)),
            'p90_abs_depth_error_m': float(np.percentile(delta, 90)), 'per_frame': rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', choices=SESSION_IDS)
    parser.add_argument('--results', type=Path, default=HERE/'results')
    parser.add_argument('--validation-frames', type=int, default=30)
    parser.add_argument('--pixel-stride', type=int, default=12)
    parser.add_argument('--max-depth', type=float, default=8.5)
    args = parser.parse_args()
    if args.validation_frames < 1 or args.pixel_stride < 1 or not 0.5 < args.max_depth <= 25:
        parser.error('Validation needs positive sample counts and a depth range within 0.5–25 meters')
    started = time.monotonic()
    dataset = RGBDSource(V2/'sessions'/args.session, with_poses=True)
    output = args.results / args.session
    mesh = output / 'mesh.ply'
    old_mesh = dataset.path / 'mesh.ply'
    integrated, reserved = pick_validation_frames(len(dataset.times), output/'mesh.frames.json', args.validation_frames)
    samples = list(ray_sets(dataset, reserved, source_transform(args.session), args.pixel_stride, args.max_depth))
    if not samples:
        raise RuntimeError('The sampled RGB-D frames have no valid depth')
    current = evaluate(mesh, samples, 1, args.max_depth)
    prior = evaluate(old_mesh, samples, 0, args.max_depth)
    if not current['has_rgb'] or current['sha256'] == prior['sha256']:
        raise RuntimeError('Expected a new RGB reconstruction')
    report = {'session_id': args.session, 'method': 'raycast on input-pose depth frames excluded from new TSDF fusion',
              'input_frames': len(dataset.times), 'integrated_frames': len(integrated),
              'first_integrated_frame': integrated[0], 'last_integrated_frame': integrated[-1],
              'validation_frames': [frame for frame, _, _ in samples], 'pixel_stride': args.pixel_stride,
              'depth_range_m': [0.5, args.max_depth], 'historical': prior, 'rebuilt': current,
              'elapsed_s': time.monotonic()-started,
              'limits': 'Depth consistency under the saved poses. Historical reconstruction may have fused these frames.'}
    atomic_json(output/'validation.json', report)
    print(json.dumps({k: report[k] for k in ('session_id', 'integrated_frames', 'elapsed_s')} |
                     {'history': prior['coverage'], 'rebuilt': current['coverage'],
                      'rebuilt_median_abs_depth_error_m': current['median_abs_depth_error_m']}))


if __name__ == '__main__':
    main()
