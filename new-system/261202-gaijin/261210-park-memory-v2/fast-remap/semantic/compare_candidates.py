"""Compare fresh semantic candidates with the recorded legacy run and its references."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

DIRECTORY = Path(__file__).resolve().parent
BASE = DIRECTORY.parents[1]
sys.path.insert(0, str(BASE))

from ingestion import REPO, atomic_json
from perception import PARK_CLASSES
from replay_sessions import SOURCE_1, SOURCE_2, sha256, track_metrics

LEGACY = {
    SOURCE_1: BASE.parent / 'phase1-gdino-sam2-v2-9940/telemetry/gpu_summary_mapping.json',
    SOURCE_2: BASE.parent / 'phase2-gdino-sam2-5989/telemetry/gpu_summary_mapping.json',
}
LEDGER = BASE / 'backup/ledger/master_memory-reviewed.sqlite3'


def reference_objects(path, session):
    uri = path.resolve().as_uri() + '?mode=ro&immutable=1'
    sql = """SELECT o.entity_id, e.class_name, o.position_m
             FROM entity_observations o JOIN entities e USING (entity_id)
             WHERE o.session_id = ? AND e.entity_kind = 'object'
               AND o.observation_kind IN ('seen','member')
             ORDER BY o.entity_id, o.obs_id"""
    odom = defaultdict(list)
    with sqlite3.connect(uri, uri=True) as conn:
        for entity_id, label, position in conn.execute(sql, (session,)):
            center = np.asarray(json.loads(position), dtype=float)
            if center.shape == (3,) and np.isfinite(center).all():
                odom[(entity_id, label)].append(center)
    return [{'entity_id': entity, 'class_name': label,
             'position_m': np.median(centers, axis=0).tolist()}
            for (entity, label), centers in odom.items()]


def spatial_overlap(ref, candidates, radius):
    old = defaultdict(list)
    new = defaultdict(list)
    for row in ref:
        old[row['class_name']].append(row)
    for row in candidates:
        new[row['class_name']].append(row)
    matches = []
    counts = {}
    for label in sorted(old.keys() | new.keys()):
        references, tracks = old[label], new[label]
        distances = None
        matched = []
        if references and tracks:
            a = np.array([row['position_m'][:2] for row in references])
            b = np.array([row['position_m'][:2] for row in tracks])
            distances = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
            rows, cols = linear_sum_assignment(np.where(distances <= radius, distances, 1e6))
            for i, j in zip(rows, cols):
                if distances[i, j] <= radius:
                    matched.append({'class_name': label, 'reference_entity_id': references[i]['entity_id'],
                                    'candidate_track_id': tracks[j]['track_id'],
                                    'distance_xy_m': float(distances[i, j]),
                                    'candidate_frame': tracks[j]['frame_id']})
        counts[label] = {'old_reference_objects': len(references), 'fresh_candidate_tracks': len(tracks),
                         'one_to_one_matches': len(matched),
                         'candidate_tracks_near_any_old_object_same_class': int(np.any(distances <= radius, axis=0).sum())
                         if distances is not None else 0}
        matches.extend(matched)
    eligible = sum(row['class_name'] in PARK_CLASSES for row in ref)
    return {'xy_radius_m': radius, 'old_objects': len(ref), 'old_objects_in_closed_vocabulary': eligible,
            'candidate_tracks': len(candidates), 'unique_class_and_distance_matches': len(matches),
            'match_fraction_of_old_closed_vocabulary': len(matches) / eligible if eligible else None,
            'match_distance_median_m': float(np.median([m['distance_xy_m'] for m in matches])) if matches else None,
            'counts_by_class': counts, 'matched_pairs': matches,
            'is_detection_recall': False}


def check_run(directory, sid, radius):
    report_path = directory / f'{sid}-report.json'
    candidate_path = directory / f'{sid}-candidates.json'
    actual = json.loads(report_path.read_text())
    candidate = json.loads(candidate_path.read_text())
    expected = 9940 if sid == SOURCE_1 else 5989
    counts = candidate['counts']
    sample = actual['sample_indices']
    if (counts['seen_frames'] != expected or len(sample) != counts['inferred_frames']
            or not sample or sorted(set(sample)) != sample or sample[-1] >= expected):
        raise ValueError(f'full input coverage or frame sampling is invalid for {sid}')
    tracks = candidate['tracks']
    if len(tracks) != counts['object_tracks'] or len({row['track_id'] for row in tracks}) != len(tracks):
        raise ValueError(f'inconsistent candidate track records for {sid}')
    valid_frames = set(sample)
    missing = []
    for row in tracks:
        if not np.isfinite(row['position_m']).all() or row['support_count'] < 2:
            raise ValueError(f'candidate track lacks valid multi-view position in {sid}')
        if not set(row['support_frames']).issubset(valid_frames):
            raise ValueError(f'candidate references an unprocessed frame in {sid}')
        missing.extend(path for path in row['evidence_paths'] if not (REPO / path).is_file())
    if missing:
        raise FileNotFoundError(missing[0])
    old = json.loads(LEGACY[sid].read_text())
    old_time = old['duration_s']
    current_time = actual['wall_s']
    return {
        'session_id': sid,
        'fresh_candidate_path': candidate_path.name,
        'fresh_report_path': report_path.name,
        'fresh_candidate_sha256': sha256(candidate_path),
        'legacy_telemetry_path': str(LEGACY[sid].relative_to(REPO)),
        'legacy_telemetry_sha256': sha256(LEGACY[sid]),
        'dataset_frames_each_pipeline': expected,
        'fresh_adaptive_inferred_frames': len(sample),
        'legacy_combined_geometry_semantics_gpu_monitor_s': old_time,
        'legacy_monitored_gpu_count': old['gpu_count'],
        'fresh_semantic_wall_s': current_time,
        'legacy_combined_to_fresh_semantic_time_ratio': old_time / current_time,
        'tracked_object_evidence_files_verified': sum(len(row['evidence_paths']) for row in tracks),
        'legacy_reference_proximity': spatial_overlap(reference_objects(LEDGER, sid), tracks, radius),
    }


def finalize_support(directory, session):
    """Apply the stricter semantic support rule to an existing fresh replay."""
    report_path = directory / f'{session}-report.json'
    candidate_path = directory / f'{session}-candidates.json'
    report = json.loads(report_path.read_text())
    candidate = json.loads(candidate_path.read_text())
    report.update(track_metrics(candidate))
    candidate['semantic_rebuild'] = report
    atomic_json(candidate_path, candidate)
    atomic_json(report_path, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=DIRECTORY)
    parser.add_argument('--radius', type=float, default=2.5)
    parser.add_argument('--finalize-track-support', action='store_true')
    args = parser.parse_args()
    if args.radius <= 0:
        parser.error('radius must be positive')
    if args.finalize_track_support:
        for sid in (SOURCE_1, SOURCE_2):
            finalize_support(args.directory, sid)
    checks = [check_run(args.directory, sid, args.radius) for sid in (SOURCE_1, SOURCE_2)]
    report = {'reference_ledger': str(LEDGER.relative_to(REPO)), 'reference_ledger_sha256': sha256(LEDGER),
              'same_dataset_range': True,
              'timing_scope': 'old monitored geometry plus semantics and fresh measured semantic candidates are distinct scopes',
              'geometric_reference_scope': 'planar same-class overlap against previous audited observations',
              'sessions': checks}
    atomic_json(args.directory / 'baseline-comparison.json', report)
    for row in checks:
        metrics = row['legacy_reference_proximity']
        print(row['session_id'], 'fresh wall seconds', round(row['fresh_semantic_wall_s'], 2),
              'fresh candidates', metrics['candidate_tracks'],
              'old references matched within threshold', metrics['unique_class_and_distance_matches'],
              '/', metrics['old_objects_in_closed_vocabulary'])


if __name__ == '__main__':
    main()
