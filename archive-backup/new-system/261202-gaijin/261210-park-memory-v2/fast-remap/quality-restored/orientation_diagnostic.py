"""Describe near-surface signed depth residuals grouped by mesh face orientation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from compare import (REMAP, RGBDSource, SESSION_IDS, V2, atomic_json,
                     distribution, file_sha, o3d, sample_frames, source_transform)


def describe(path, samples, pose_index):
    mesh = o3d.io.read_triangle_mesh(str(path))
    if not mesh.has_triangles():
        raise ValueError(f'Missing mesh surface at {path}')
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    del mesh

    horizontal = []
    vertical = []
    oblique = []
    surface_height_error = []
    for sample in samples:
        rays = sample['rays'][pose_index]
        raycast = scene.cast_rays(o3d.core.Tensor(rays), nthreads=4)
        measured = raycast['t_hit'].numpy()
        normal_z = np.abs(raycast['primitive_normals'].numpy()[:, 2])
        fixed = (sample['depth'] >= 1.) & (sample['depth'] < 4.)
        hit = np.isfinite(measured) & (measured > 0) & (measured <= 8.25) & fixed
        signed_error = measured - sample['depth']
        near_horizontal = hit & (normal_z > .95)
        near_vertical = hit & (normal_z < .15)
        horizontal.append(signed_error[near_horizontal])
        vertical.append(signed_error[near_vertical])
        oblique.append(signed_error[hit & ~near_horizontal & ~near_vertical])
        surface_height_error.append(signed_error[near_horizontal] * rays[near_horizontal, 5])

    def stats(signed_error):
        values = np.concatenate(signed_error)
        return {'hits': len(values), 'p50_signed_m': float(np.median(values)) if len(values) else None,
                **distribution(np.abs(values))}

    return {'mesh': str(path), 'sha256': file_sha(path), 'near_horizontal_depth': stats(horizontal),
            'near_vertical_depth': stats(vertical), 'oblique_depth': stats(oblique),
            'near_horizontal_height': stats(surface_height_error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', choices=SESSION_IDS)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--candidate-coordinates', choices=('native', 'map_v1'), default='map_v1')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    dataset = RGBDSource(V2 / 'sessions' / args.session, with_poses=True)
    historical = dataset.path / 'mesh.ply'
    fast = REMAP / 'results' / args.session / 'mesh.ply'
    fast_info = json.loads(fast.with_suffix('.metrics.json').read_text())
    indices = np.linspace(0, len(dataset.times)-1, 40, dtype=int)
    samples = list(sample_frames(dataset, indices, source_transform(args.session),
                                 Path(fast_info['motion_evidence']), 12, 8., False))
    report = {'session_id': args.session, 'source_depth_m': [1., 4.], 'horizontal_abs_normal_z_above': .95,
              'vertical_abs_normal_z_below': .15, 'sample_frames': [sample['frame'] for sample in samples],
              'diagnostic_scope': 'Static source depth. Reported groups depend on mesh faces that are present, '
                                  'so orientation groups across meshes can contain different hits.',
              'historical': describe(historical, samples, 0), 'fast': describe(fast, samples, 1),
              'candidate_coordinates': args.candidate_coordinates,
              'candidate': describe(args.candidate.resolve(strict=True), samples, int(args.candidate_coordinates == 'map_v1'))}
    output = args.output or args.candidate.with_suffix('.orientation.json')
    atomic_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
