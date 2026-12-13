"""Scan Context and robust scan registration against the first-session laser reference."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import tempfile
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from ingestion import ROOT, RAW, RGBDSource, atomic_json, trajectory_health
from localization import BASE, MAP, REFERENCE, keyframe_indices
from reused_localization.live_bridge import pose_matrix

RINGS, SECTORS, RANGE_M = 20, 60, 35.


class LaserSource:
    def __init__(self, recording):
        self.root = Path(recording) / 'lidar'
        health = trajectory_health(self.root / 'trajectory.csv')
        if not health['candidate_allowed'] or health['lidar_frames'] != ['odom']:
            raise ValueError('laser matching requires an eligible odom-frame scan stream')
        with (self.root / 'trajectory.csv').open(newline='') as stream:
            rows = [r for r in csv.DictReader(stream) if r['pose_valid'].lower() == 'true']
        self.times = np.array([float(r['lidar_sensor_ts']) for r in rows])
        self.positions = np.array([[float(r[key]) for key in 'xyz'] for r in rows])
        self.files = [r['frame_file'] for r in rows]
        self.health = health
        if np.any(np.diff(self.times) < 0):
            raise ValueError('timestamp order unsuitable for a causal laser window')

    def window(self, t, seconds=4.):
        stop = np.searchsorted(self.times, t, side='right')
        start = np.searchsorted(self.times, t - seconds)
        if stop - start < 8:
            return None, None
        origin = self.positions[stop - 1]
        points = []
        for i in range(start, stop, 2):
            with np.load(self.root / 'frames' / self.files[i], allow_pickle=False) as scan:
                points.append(scan['points'])
        local = np.concatenate(points) - origin
        selected = (np.isfinite(local).all(axis=1) & (np.linalg.norm(local[:, :2], axis=1) < RANGE_M)
                    & (local[:, 2] > -3.5) & (local[:, 2] < 9))
        return voxel(local[selected], .30), origin


def voxel(points, size):
    _, idx = np.unique(np.floor(points / size).astype(np.int32), return_index=True, axis=0)
    return points[np.sort(idx)]


def context(points):
    dist = np.linalg.norm(points[:, :2], axis=1)
    angle = np.arctan2(points[:, 1], points[:, 0]) % (2 * np.pi)
    ring = (dist * RINGS / RANGE_M).astype(int)
    sector = (angle * SECTORS / (2 * np.pi)).astype(int) % SECTORS
    keep = (ring < RINGS) & (dist > .5)
    desc = np.zeros((RINGS, SECTORS), dtype=np.float32)
    np.maximum.at(desc, (ring[keep], sector[keep]), points[keep, 2] + 4.)
    return desc


def yaw_matrix(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def planar_fit(source, destination):
    """Least-squares SO(2) yaw with three-dimensional translation."""
    from_mean, to_mean = source.mean(axis=0), destination.mean(axis=0)
    p, q = (source - from_mean)[:, :2], (destination - to_mean)[:, :2]
    dot = np.sum(p * q)
    cross = np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0])
    r = yaw_matrix(np.arctan2(cross, dot))
    return r, to_mean - from_mean @ r.T


def build(recording, reference, output):
    start = time.perf_counter()
    odom = LaserSource(recording)
    camera = RGBDSource(reference, with_poses=True)
    # Estimate a coarse reference yaw from synchronized trajectory shape.
    # Every scan window is then anchored at its matching RGB-D reference pose.
    times = camera.times[::5]
    valid = (times >= odom.times[0]) & (times <= odom.times[-1])
    pts = np.column_stack([np.interp(times[valid], odom.times, col) for col in odom.positions.T])
    dst = camera.poses[::5, :3, 3][valid]
    rotation, translation = planar_fit(pts, dst)
    diag = np.linalg.norm((pts @ rotation.T + translation - dst)[:, :2], axis=1)
    anchors, clouds, descriptors, frame_ids = [], [], [], []
    for frame in keyframe_indices(camera.poses, spacing=3., turn_deg=45):
        local, _ = odom.window(camera.times[frame])
        if local is None or len(local) < 400:
            continue
        points = local @ rotation.T
        clouds.append(points.astype(np.float32))
        anchors.append(camera.poses[frame, :3, 3])
        descriptors.append(context(points))
        frame_ids.append(frame)
    if not descriptors:
        raise RuntimeError('no eligible first-session laser windows')
    offsets = np.cumsum([0] + [len(cloud) for cloud in clouds])
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix='.npz', delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        np.savez_compressed(temp_path, contexts=descriptors, offsets=offsets, points=np.concatenate(clouds),
                            anchors=anchors, frames=frame_ids, map_version='map_v1')
        temp_path.replace(output)
    finally:
        temp_path.unlink(missing_ok=True)
    report = {'reference_session': BASE, 'map_version': 'map_v1', 'window_count': len(clouds),
              'indexed_points_total': int(offsets[-1]), 'reference_scan_frames': len(odom.times),
              'coarse_reference_body_to_camera_trajectory_xy_residual_median_m': float(np.median(diag)),
              'anchor_source': 'synchronized first-session RGB-D poses and raw odom-frame laser scans',
              'reference_calibration': 'trajectory fit with per-window reference anchor approximation',
              'elapsed_s': time.perf_counter() - start, 'metric_accuracy_accepted': False}
    atomic_json(output.with_suffix('.json'), report)
    return report


def proposals(query, contexts, count=8):
    norm_by_sector = np.linalg.norm(contexts, axis=1)
    ring_key = contexts.mean(axis=2)
    dist = np.linalg.norm(ring_key - query.mean(axis=1)[None], axis=1)
    indices = np.argsort(dist)[:min(len(contexts), 30)]
    selected, ref_norm = contexts[indices], norm_by_sector[indices]
    q_norm = np.linalg.norm(query, axis=0)
    best_scores = np.full(len(indices), -np.inf)
    best_shift = np.zeros(len(indices), dtype=int)
    for shift in range(SECTORS):
        q = np.roll(query, shift, axis=1)
        norms = ref_norm * np.roll(q_norm, shift)[None]
        both = norms > 1e-6
        cosine = (selected * q).sum(axis=1) / np.maximum(norms, 1e-6)
        score = np.sum(cosine * both, axis=1) / np.maximum(both.sum(axis=1), 1)
        score *= (both.sum(axis=1) / SECTORS)**.5
        better = score > best_scores
        best_scores[better], best_shift[better] = score[better], shift
    ordered = np.argsort(-best_scores)[:count]
    return [(indices[i], best_shift[i] * 2 * np.pi / SECTORS, best_scores[i]) for i in ordered]


def registration(source, target, yaw):
    """Trimmed, gravity-aligned point-to-point ICP with withheld-point residual."""
    test = np.arange(len(source)) % 4 == 0
    train, evaluate = source[~test], source[test]
    kdt = cKDTree(target)
    r, t = yaw_matrix(yaw), np.zeros(3)
    for _ in range(16):
        p = train @ r.T + t
        distance, ii = kdt.query(p)
        keep = (distance < min(2.5, np.quantile(distance, .70)))
        if keep.sum() < 120:
            break
        dr, dt = planar_fit(p[keep], target[ii[keep]])
        r, t = dr @ r, t @ dr.T + dt
        if np.linalg.norm(dt) < .005 and abs(np.arctan2(dr[1, 0], dr[0, 0])) < .002:
            break
    distance, _ = kdt.query(evaluate @ r.T + t)
    on = distance <= .60
    return {'rotation': r, 'translation': t, 'inlier_fraction': float(on.mean()),
            'held_out_residual_median_m': float(np.median(distance)),
            'held_out_inlier_residual_p90_m': float(np.quantile(distance[on], .9)) if on.any() else None,
            'registration_correction_m': float(np.linalg.norm(t))}


def gicp_registration(source, target, yaw):
    """GICP on 75% of source points, followed by the same held-out gate."""
    import small_gicp
    withheld = np.arange(len(source)) % 4 == 0
    initial = np.eye(4)
    initial[:3, :3] = yaw_matrix(yaw)
    result = small_gicp.align(np.ascontiguousarray(target, dtype=np.float64),
                              np.ascontiguousarray(source[~withheld], dtype=np.float64), initial,
                              registration_type='GICP', downsampling_resolution=.35,
                              max_correspondence_distance=1.5, num_threads=2, max_iterations=24)
    matrix = result.T_target_source
    r, t = matrix[:3, :3], matrix[:3, 3]
    distance, _ = cKDTree(target).query(source[withheld] @ r.T + t)
    on = distance <= .60
    tilt = float(np.degrees(np.arccos(np.clip(r[2, 2], -1., 1.))))
    return {'rotation': r, 'translation': t, 'inlier_fraction': float(on.mean()),
            'held_out_residual_median_m': float(np.median(distance)),
            'held_out_inlier_residual_p90_m': float(np.quantile(distance[on], .9)) if on.any() else None,
            'registration_correction_m': float(np.linalg.norm(t)),
            'gicp_converged': bool(result.converged), 'gicp_inliers': int(result.num_inliers),
            'gicp_tilt_deg': tilt}


def locate_window(odom, index, timestamp, prior=None, refinement='planar_icp'):
    source, origin = odom.window(timestamp)
    if source is None:
        return {'status': 'unlocalized', 'reason': 'short_or_empty_laser_window'}, None
    anchors, contexts, offsets, points, frames = (index[key] for key in ('anchors', 'contexts', 'offsets', 'points', 'frames'))
    candidates = proposals(context(source), contexts)
    if prior:
        prior_r, prior_t = prior
        pos = origin @ prior_r.T + prior_t
        nearest = np.argsort(np.linalg.norm(anchors - pos, axis=1))[:4]
        for i in nearest:
            if not any(existing[0] == i for existing in candidates):
                candidates.append((i, np.arctan2(prior_r[1, 0], prior_r[0, 0]), None))
    results = []
    refine = gicp_registration if refinement == 'gicp' else registration
    for i, yaw, score in candidates:
        result = refine(source, points[offsets[i]:offsets[i + 1]], yaw)
        r = result.pop('rotation')
        t = result.pop('translation')
        results.append(({**result, 'reference_frame': int(frames[i]), 'scan_context_score': score,
                         'body_origin_map_m': (t + anchors[i]).tolist()}, r, t + anchors[i] - origin @ r.T))
    results.sort(key=lambda r: (-r[0]['inlier_fraction'], r[0]['held_out_residual_median_m']))
    best, r, t = results[0]
    viable = best['inlier_fraction'] >= .58 and best['held_out_residual_median_m'] <= .45 and best['registration_correction_m'] <= 4.
    if refinement == 'gicp':
        viable &= best['gicp_converged'] and best['gicp_tilt_deg'] <= 10.
    ambiguous = any(other['inlier_fraction'] >= best['inlier_fraction'] - .06
                    and np.linalg.norm(np.asarray(other['body_origin_map_m']) - best['body_origin_map_m']) > 3.
                    for other, _, _ in results[1:])
    status = 'candidate_alignment' if viable and not ambiguous else 'unlocalized'
    return {'status': status, 'reason': 'geometric_gate_passed' if status == 'candidate_alignment'
            else 'ambiguous_or_insufficient_scan_overlap', 'best': best,
            'candidate_count': len(results), 'candidates': [row[0] for row in results]}, ((r, t) if status == 'candidate_alignment' else None)


def replay(recording, index_path, steps=4, interval=3., refinement='planar_icp'):
    source = LaserSource(recording)
    rows, previous = [], None
    with np.load(index_path, allow_pickle=False) as data:
        index = {key: data[key] for key in data.files}
    for elapsed in np.arange(4., 4. + steps * interval, interval):
        report, result = locate_window(source, index, source.times[0] + elapsed, previous, refinement)
        if result is not None:
            r, t = result
            current = np.eye(4)
            current[:3, :3], current[:3, 3] = r, t
            report['map_T_odom_candidate'] = current.tolist()
            if previous:
                old_r, old_t = previous
                position = source.positions[np.searchsorted(source.times, source.times[0] + elapsed) - 1]
                agreement = float(np.linalg.norm(position @ r.T + t - (position @ old_r.T + old_t)))
                report['prior_window_agreement_m'] = agreement
                report['temporally_consistent_candidate'] = agreement <= 1.
        rows.append({'elapsed_sensor_s': elapsed, **report})
        previous = result
    return {'session_id': Path(recording).name, 'method': 'scan_context_' + refinement,
            'metric_accuracy_accepted': False, 'body_pose_only': True, 'height_review': source.health['height_review'],
            'candidate_windows': sum(r['status'] == 'candidate_alignment' for r in rows), 'windows': rows}


def camera_candidate_audit(recording, source_path, windows_path, calibration_path, historical_alignment):
    """Compare short candidate laser-camera poses against the historical map replay."""
    source = RGBDSource(source_path, with_poses=True)
    alignment = json.loads(historical_alignment.read_text())
    if alignment['source_session'] != recording.name or alignment['target_session'] != BASE:
        raise ValueError('historical transform does not describe this map comparison')
    history_T_session = pose_matrix(alignment['T_target_from_source'])
    calibration = json.loads(calibration_path.read_text())
    body_T_camera = pose_matrix(calibration['T_body_camera'])
    lag = float(calibration['time_offset_s'])
    odom = LaserSource(recording)
    with (odom.root / 'trajectory.csv').open(newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['pose_valid'].lower() == 'true']
    times = np.array([float(row['pose_host_time_s']) for row in rows])
    q = np.array([[float(row[key]) for key in ('qx', 'qy', 'qz', 'qw')] for row in rows])
    keep = np.r_[True, np.diff(times) > 1e-6]
    times, xyz = times[keep], odom.positions[keep]
    orientation = Slerp(times, Rotation.from_quat(q[keep]))
    by_session = json.loads(windows_path.read_text())['reports']
    windows = next(r['windows'] for r in by_session if r['session_id'] == recording.name)
    results = []
    for row in windows:
        if row['status'] != 'candidate_alignment':
            continue
        transform = pose_matrix(row['map_T_odom_candidate'])
        end = odom.times[0] + row['elapsed_sensor_s']
        for frame in np.flatnonzero((source.times >= end) & (source.times < end + 1.0)):
            adjusted = source.times[frame] + lag
            ix = int(np.searchsorted(times, adjusted))
            if ix < 1 or ix >= len(times) or times[ix] - times[ix - 1] > .5:
                continue
            body = np.eye(4)
            body[:3, :3] = orientation([adjusted]).as_matrix()[0]
            body[:3, 3] = [np.interp(adjusted, times, axis) for axis in xyz.T]
            candidate = transform @ body @ body_T_camera
            legacy = history_T_session @ source.poses[frame]
            diff = Rotation.from_matrix(candidate[:3, :3].T @ legacy[:3, :3])
            results.append({'frame_id': int(frame), 'map_T_camera_candidate': candidate.tolist(),
                            'difference_m': float(np.linalg.norm(candidate[:3, 3] - legacy[:3, 3])),
                            'rotation_difference_deg': float(diff.magnitude() * 180 / np.pi)})
    return {'session_id': recording.name, 'frames': results, 'frame_count': len(results),
            'legacy_camera_se3_comparison_translation_median_m': float(np.median([x['difference_m'] for x in results])) if results else None,
            'legacy_camera_se3_comparison_rotation_median_deg': float(np.median([x['rotation_difference_deg'] for x in results])) if results else None,
            'calibration_source': str(calibration_path), 'historical_comparison_source': str(historical_alignment),
            'metric_accuracy_accepted': False, 'uses_body_camera_calibration': True,
            'map_registration_candidate_only': True, 'pose_time_offset_s': lag}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, default=MAP / 'scan_context.npz')
    commands = parser.add_subparsers(dest='action', required=True)
    prepare = commands.add_parser('build')
    prepare.add_argument('--reference', type=Path, default=REFERENCE)
    prepare.add_argument('--recording', type=Path, default=RAW / BASE)
    trial = commands.add_parser('replay')
    trial.add_argument('sessions', nargs='+')
    trial.add_argument('--steps', type=int, default=4)
    trial.add_argument('--refinement', choices=('gicp', 'planar_icp'), default='planar_icp')
    trial.add_argument('--output', type=Path, required=True)
    compare = commands.add_parser('compare-camera')
    compare.add_argument('session')
    compare.add_argument('--rgbd', type=Path, required=True)
    compare.add_argument('--windows', type=Path, required=True)
    compare.add_argument('--calibration', type=Path, required=True)
    compare.add_argument('--historical-alignment', type=Path, required=True)
    compare.add_argument('--output', type=Path, required=True)
    a = parser.parse_args()
    if a.action == 'build':
        a.index.parent.mkdir(parents=True, exist_ok=True)
        report = build(a.recording, a.reference, a.index)
        print(json.dumps(report, indent=2))
    elif a.action == 'compare-camera':
        report = camera_candidate_audit(RAW / a.session, a.rgbd, a.windows, a.calibration, a.historical_alignment)
        atomic_json(a.output, report)
        print(json.dumps({key: value for key, value in report.items() if key != 'frames'}, indent=2))
    else:
        reports = []
        for sid in a.sessions:
            report = replay(RAW / sid, a.index, a.steps, refinement=a.refinement)
            reports.append(report)
            print(sid, 'candidate windows', report['candidate_windows'], flush=True)
        atomic_json(a.output, {'reports': reports})


if __name__ == '__main__':
    main()
