"""Compare recorded static depth against historical, fast, and candidate meshes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np


HERE = Path(__file__).resolve().parent
REMAP = HERE.parent
sys.path.insert(0, str(REMAP))

from validate_meshes import RGBDSource, SESSION_IDS, V2, atomic_json, file_sha, o3d, source_transform


MIN_DEPTH_M = 0.5
ERROR_LIMITS = (0.05, 0.10, 0.20, 0.50)


def sample_frames(dataset, indices, transform, motion_dir, stride, max_depth, include_motion):
    rows, columns = np.mgrid[stride // 2:dataset.shape[0]:stride,
                             stride // 2:dataset.shape[1]:stride]
    pixels = np.column_stack((columns.ravel(), rows.ravel(), np.ones(rows.size)))
    directions = np.linalg.solve(dataset.k, pixels.T).T
    for frame in indices:
        depth = np.load(dataset.path / f'depth/{frame:06d}.npy', mmap_mode='r', allow_pickle=False)
        expected = depth[rows, columns].ravel()
        valid = np.isfinite(expected) & (expected >= MIN_DEPTH_M) & (expected <= max_depth)
        stamp = int(float(dataset.times[frame]) * 1e9)
        motion_map = np.memmap(motion_dir / f'{stamp}.bin', dtype=np.uint8, mode='r', shape=dataset.shape)
        moving = motion_map[rows, columns].ravel() != 0
        if not include_motion:
            valid &= ~moving
        if not valid.any():
            continue
        native = dataset.poses[frame]
        rays = []
        for pose in (native, transform @ native):
            world = directions[valid] @ pose[:3, :3].T
            origins = np.broadcast_to(pose[:3, 3], world.shape)
            rays.append(np.column_stack((origins, world)).astype(np.float32))
        yield {'frame': int(frame), 'depth': expected[valid], 'moving': moving[valid], 'rays': rays}


def render_errors(path, samples, pose_index, threads, max_depth):
    mesh = o3d.io.read_triangle_mesh(str(path))
    if not mesh.has_triangles() or not np.isfinite(np.asarray(mesh.vertices)).all():
        raise ValueError(f'Expected a finite triangular mesh in {path}')
    info = {'path': str(path), 'sha256': file_sha(path), 'vertices': len(mesh.vertices),
            'triangles': len(mesh.triangles), 'has_vertex_rgb': mesh.has_vertex_colors()}
    scene = o3d.t.geometry.RaycastingScene(nthreads=threads)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    del mesh
    signed = []
    for sample in samples:
        measured = scene.cast_rays(o3d.core.Tensor(sample['rays'][pose_index]), nthreads=threads)['t_hit'].numpy()
        # Ray directions have camera-local z = 1, so t_hit is depth in camera z.
        hit = np.isfinite(measured) & (measured > 0) & (measured <= max_depth + .25)
        delta = np.full_like(measured, np.inf)
        delta[hit] = measured[hit] - sample['depth'][hit]
        signed.append(delta)
    return info, np.concatenate(signed)


def distribution(measured):
    if not len(measured):
        return {'p50_abs_depth_m': None, 'p90_abs_depth_m': None, 'mean_abs_depth_m': None}
    return {'p50_abs_depth_m': float(np.percentile(measured, 50)),
            'p90_abs_depth_m': float(np.percentile(measured, 90)),
            'mean_abs_depth_m': float(np.mean(measured))}


def measures(errors):
    hits = np.isfinite(errors)
    absolute = np.abs(errors)
    return {'query_rays': len(errors), 'hit_rays': int(hits.sum()), 'coverage': float(hits.mean()),
            'fraction_within_m': {str(limit): float((absolute <= limit).mean()) for limit in ERROR_LIMITS},
            'p50_signed_depth_m': float(np.median(errors[hits])) if hits.any() else None,
            **distribution(absolute[hits])}


def pairwise(historic, candidate, max_error_increase_m, max_rate_loss):
    old_good = np.abs(historic) <= .20
    new_good = np.abs(candidate) <= .20
    same_hit = np.isfinite(historic) & np.isfinite(candidate)
    target = measures(candidate)
    baseline = measures(historic)
    paired_old = distribution(np.abs(historic[same_hit]))
    paired_new = distribution(np.abs(candidate[same_hit]))
    rate_change = {limit: target['fraction_within_m'][limit] - baseline['fraction_within_m'][limit]
                   for limit in target['fraction_within_m']}
    coverage_change = target['coverage'] - baseline['coverage']
    joint_changes = {metric: paired_new[metric] - paired_old[metric] if same_hit.any() else None
                     for metric in paired_new}
    removed = int((old_good & ~new_good).sum())
    restored = int((new_good & ~old_good).sum())
    checks = {'coverage': coverage_change >= -max_rate_loss,
              'all_ray_rate_10cm': rate_change['0.1'] >= -max_rate_loss,
              'all_ray_rate_20cm': rate_change['0.2'] >= -max_rate_loss,
              'paired_p50': bool(same_hit.any() and joint_changes['p50_abs_depth_m'] <= max_error_increase_m),
              'paired_p90': bool(same_hit.any() and joint_changes['p90_abs_depth_m'] <= max_error_increase_m)}
    return {'coverage_delta': coverage_change, 'all_ray_rate_delta': rate_change,
            'paired_hit_rays': int(same_hit.sum()), 'paired_old': paired_old, 'paired_candidate': paired_new,
            'paired_error_delta_m': joint_changes, 'old_20cm_agreement_rays': int(old_good.sum()),
            'old_20cm_agreement_retained': float((old_good & new_good).sum() / old_good.sum()) if old_good.any() else None,
            'old_20cm_agreement_lost_rays': removed, 'new_20cm_agreement_added_rays': restored,
            'loss_due_to_no_hit': int((old_good & ~np.isfinite(candidate)).sum()),
            'loss_due_to_error_over_20cm': int((old_good & np.isfinite(candidate) & ~new_good).sum()),
            'gate': checks, 'gate_pass': all(checks.values())}


def regions(samples, errors, max_depth):
    limits = np.cumsum([0] + [len(sample['depth']) for sample in samples])
    sectors = []
    for members in np.array_split(np.arange(len(samples)), min(10, len(samples))):
        first, last = members[0], members[-1]
        rays = slice(limits[first], limits[last + 1])
        sectors.append({'first_frame': samples[first]['frame'], 'last_frame': samples[last]['frame'],
                        'meshes': {label: measures(e[rays]) for label, e in errors.items()}})
    depth = np.concatenate([sample['depth'] for sample in samples])
    distance_bands = []
    edges = (MIN_DEPTH_M, 2., 4., 6., 8., np.inf)
    for low, high in zip(edges, edges[1:]):
        if low == max_depth:
            continue
        rays = (depth >= low) & ((depth < high) if high < max_depth else (depth <= max_depth))
        if rays.any():
            distance_bands.append({'depth_band_m': [low, min(high, max_depth)],
                                   'meshes': {label: measures(e[rays]) for label, e in errors.items()}})
    motion = np.concatenate([sample['moving'] for sample in samples])
    motion_groups = {key: {label: measures(e[rays]) for label, e in errors.items()}
                     for key, rays in (('static', ~motion), ('moving', motion)) if rays.any()}
    return {'route_sectors': sectors, 'depth_bands': distance_bands, 'motion_groups': motion_groups}


def inclusion(path, samples):
    frames = path.with_suffix('.frames.json')
    if not frames.is_file():
        return None
    included = set(json.loads(frames.read_text())['integrated_frame_indices'])
    return sum(frame['frame'] in included for frame in samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', choices=SESSION_IDS)
    parser.add_argument('--candidate', type=Path, help='additional PLY')
    parser.add_argument('--candidate-coordinates', choices=('native', 'map_v1'), default='map_v1')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--frames', type=int, default=120)
    parser.add_argument('--stride', type=int, default=12)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--max-depth', type=float, default=8.)
    parser.add_argument('--include-motion', action='store_true', help='retain source depth marked as motion')
    parser.add_argument('--max-error-increase-cm', type=float, default=0.)
    parser.add_argument('--max-rate-loss-pp', type=float, default=0.)
    args = parser.parse_args()
    if min(args.frames, args.stride, args.threads) <= 0:
        parser.error('frames, stride and threads must be positive')
    if not MIN_DEPTH_M < args.max_depth <= 25:
        parser.error('max depth must be between 0.5 m and 25 m')
    if not (0 <= args.max_error_increase_cm < 100 and 0 <= args.max_rate_loss_pp <= 100):
        parser.error('gate tolerances must be finite and nonnegative')

    started = monotonic()
    dataset = RGBDSource(V2 / 'sessions' / args.session, with_poses=True)
    historical = dataset.path / 'mesh.ply'
    fast = REMAP / 'results' / args.session / 'mesh.ply'
    fast_info = json.loads(fast.with_suffix('.metrics.json').read_text())
    motion = Path(fast_info['motion_evidence'])
    indices = np.linspace(0, len(dataset.times) - 1, min(args.frames, len(dataset.times)), dtype=int)
    samples = list(sample_frames(dataset, indices, source_transform(args.session), motion, args.stride,
                                 args.max_depth, args.include_motion))
    if not samples:
        raise ValueError('No valid source depth rays')

    meshes = {'historical': historical, 'fast': fast}
    coordinates = {'historical': 'native', 'fast': 'map_v1'}
    if args.candidate:
        meshes['candidate'] = args.candidate.resolve(strict=True)
        coordinates['candidate'] = args.candidate_coordinates
    infos, errors = {}, {}
    for label, path in meshes.items():
        pose_index = int(coordinates[label] == 'map_v1')
        infos[label], errors[label] = render_errors(path, samples, pose_index, args.threads, args.max_depth)
        infos[label]['coordinates'] = coordinates[label]
        infos[label]['test_frames_in_fusion'] = inclusion(path, samples)
    gates = {label: pairwise(errors['historical'], e, args.max_error_increase_cm / 100, args.max_rate_loss_pp / 100)
             for label, e in errors.items() if label != 'historical'}
    report = {'session_id': args.session, 'input_frames': len(dataset.times),
              'sample_frames': [sample['frame'] for sample in samples], 'depth_range_m': [MIN_DEPTH_M, args.max_depth],
              'pixel_stride': args.stride, 'motion_excluded': not args.include_motion,
              'gate_thresholds': {'max_error_increase_cm': args.max_error_increase_cm, 'max_rate_loss_pp': args.max_rate_loss_pp},
              'meshes': {label: infos[label] | measures(e) for label, e in errors.items()},
              'against_historical': gates, **regions(samples, errors, args.max_depth), 'elapsed_s': monotonic() - started,
              'limits': 'Same calibrated RGB-D rays for all meshes. Results reflect source-depth consistency under the saved poses. '
                        'Some test frames may have contributed to fusion. Metrics do not count missing objects or measure survey accuracy.'}
    output = args.output or (args.candidate.with_suffix('.comparison.json') if args.candidate else HERE / f'{args.session}-early-comparison.json')
    atomic_json(output, report)
    print(json.dumps({'path': str(output), 'session_id': args.session, 'elapsed_s': report['elapsed_s'],
                      'meshes': report['meshes'], 'against_historical': gates}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
