"""Summarize the two actual rebuilds against archived Hydra job timings."""
from __future__ import annotations

import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
V2 = HERE.parent
sys.path.insert(0, str(V2))

from ingestion import atomic_json


RUNS = {
    '20260813_152548': 'phase1-gdino-sam2-v2-9940',
    '20260827_151638': 'phase2-gdino-sam2-5989',
}


def read(path):
    return json.loads(path.read_text())


def summarize(session, historical_dir):
    old_path = V2.parent / historical_dir / 'telemetry/gpu_summary_mapping.json'
    geometry = read(HERE/'results'/session/'mesh.metrics.json')
    semantics = read(HERE/'semantic'/f'{session}-report.json')
    validation = read(HERE/'results'/session/'validation.json')
    old = read(old_path)
    if geometry['old_mesh_used'] or geometry['source_frames'] != geometry['source_dataset_frames']:
        raise ValueError(f'Expected a fresh geometry job over the whole recording for {session}')
    if semantics['uses_previously_produced_object_predictions'] or not semantics['semantic_period_covers_full_export']:
        raise ValueError(f'Expected freshly generated semantic candidates for {session}')
    contributed = geometry['source_frames']
    if semantics['dataset_frames'] != contributed or validation['input_frames'] != contributed:
        raise ValueError(f'Inconsistent source lengths for {session}')
    timings = {'old_hydra_gpu_job_s': old['duration_s'], 'new_geometry_s': geometry['elapsed_s'],
               'new_tsdf_fusion_s': geometry['fusion_s'], 'new_semantic_candidates_s': semantics['wall_s'],
               'new_sequential_stage_sum_s': geometry['elapsed_s'] + semantics['wall_s']}
    return {'session_id': session, 'source_rgbd_frames': contributed,
            'geometry_fused_frames': geometry['integrated_frames'],
            'semantic_sampled_frames': semantics['counts']['inferred_frames'],
            'unreviewed_tracks': semantics['counts']['object_tracks'],
            'mesh_vertices': geometry['vertices'], 'mesh_triangles': geometry['triangles'],
            'timings': timings,
            'timing_source': str(old_path.relative_to(V2.parent)),
            'held_out_geometry': {key: {metric: validation[key][metric] for metric in (
                'coverage', 'median_abs_depth_error_m', 'p90_abs_depth_error_m',
                'within_20cm_of_all_valid_depth')} for key in ('historical', 'rebuilt')}}


if __name__ == '__main__':
    report = {'scope': 'Two whole prepared RGB-D sequences, with adaptive frame selection',
              'timing_basis': 'Old full Hydra GPU job versus standalone new mesh and candidate stages. '
                              'The stage sum excludes pose estimation, optional semantic review and manual adjudication.',
              'sessions': [summarize(sid, run) for sid, run in RUNS.items()]}
    atomic_json(HERE/'rebuild-summary.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
