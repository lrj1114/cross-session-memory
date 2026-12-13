"""Run full-course three-second GICP body-pose diagnostics for eligible A recordings."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np

from ingestion import RAW, ROOT, atomic_json
from lidar_localization import LaserSource, locate_window

WINDOW_S = 3.0
STEP_S = 3.0
METHOD = 'scan_context_gicp'


class ThreeSecondLaserSource(LaserSource):
    def window(self, t, seconds=WINDOW_S):
        return super().window(t, seconds=seconds)


@lru_cache(maxsize=1)
def read_index(index_path):
    with np.load(index_path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def run_session(session_id, index_path, output, force):
    path = output / f'lidar-full-{session_id}.json'
    if path.exists() and not force:
        previous = json.loads(path.read_text(encoding='utf-8'))
        if (previous.get('session_id') == session_id and previous.get('covers_source') is True
                and previous.get('method') == METHOD and previous.get('window_seconds') == WINDOW_S
                and previous.get('step_seconds') == STEP_S):
            return session_id, previous, True

    started = time.perf_counter()
    source = ThreeSecondLaserSource(RAW / session_id)
    timestamps = source.times
    duration = float(timestamps[-1] - timestamps[0])
    if not np.isfinite(timestamps).all() or duration < WINDOW_S:
        raise ValueError(f'{session_id} has insufficient finite scan coverage')
    index = read_index(index_path)

    # Evaluate each three-second boundary and the final sensor timestamp.
    # The last backward-looking window can overlap the immediately preceding window.
    offsets = [*np.arange(WINDOW_S, duration, STEP_S), duration]
    windows, previous = [], None
    for elapsed in offsets:
        timestamp = min(float(timestamps[0] + elapsed), float(timestamps[-1]))
        data, candidate = locate_window(source, index, timestamp, previous, refinement='gicp')
        if candidate is not None:
            rotation, translation = candidate
            transform = np.eye(4)
            transform[:3, :3], transform[:3, 3] = rotation, translation
            data['map_T_odom_candidate'] = transform.tolist()
            if previous is not None:
                last_rotation, last_translation = previous
                anchor = source.positions[np.searchsorted(timestamps, timestamp, side='right') - 1]
                difference = anchor @ rotation.T + translation - (anchor @ last_rotation.T + last_translation)
                agreement = float(np.linalg.norm(difference))
                data['prior_window_agreement_m'] = agreement
                data['temporally_consistent_candidate'] = agreement <= 1.
        windows.append({'elapsed_sensor_s': float(elapsed), **data})
        previous = candidate

    status = Counter(row['status'] for row in windows)
    residuals = [row['best']['held_out_residual_median_m'] for row in windows if row['status'] == 'candidate_alignment']
    report = {
        'session_id': session_id, 'method': METHOD, 'covers_source': True, 'source_scan_count': len(timestamps),
        'sensor_duration_s': duration, 'window_seconds': WINDOW_S, 'step_seconds': STEP_S,
        'metric_accuracy_accepted': False, 'body_pose_only': True, 'height_review': source.health['height_review'],
        'candidate_windows': status['candidate_alignment'], 'unlocalized_windows': status['unlocalized'],
        'window_count': len(windows), 'temporally_consistent_windows': sum(
            row.get('temporally_consistent_candidate', False) for row in windows),
        'candidate_residual_median_m': float(np.median(residuals)) if residuals else None,
        'elapsed_s': time.perf_counter() - started, 'windows': windows,
    }
    atomic_json(path, report)
    return session_id, report, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sessions', nargs='*', help='A recording IDs. Default runs all eligible A recordings.')
    parser.add_argument('--index', type=Path, default=ROOT / 'map_v1/scan_context.npz')
    parser.add_argument('--output', type=Path, default=ROOT / 'audit')
    parser.add_argument('--workers', type=int, choices=(1, 2), default=2)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    intake = json.loads((ROOT / 'audit/intake.json').read_text(encoding='utf-8'))
    eligible = {row['session_id'] for row in intake['sessions'] if row['group'] == 'A'
                and row['trajectory']['candidate_allowed']}
    sessions = list(dict.fromkeys(args.sessions or sorted(eligible)))
    if set(sessions) - eligible:
        parser.error(f'ineligible recording IDs: {sorted(set(sessions) - eligible)}')
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    reports = {}
    failures = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        tasks = {pool.submit(run_session, session, args.index, args.output, args.force): session for session in sessions}
        for task in as_completed(tasks):
            try:
                session, report, resumed = task.result()
            except Exception as error:
                failures[tasks[task]] = str(error)
                print(json.dumps({'session_id': tasks[task], 'error': str(error)}), flush=True)
                continue
            summary = {key: value for key, value in report.items() if key != 'windows'}
            reports[session] = summary
            print(json.dumps({**summary, 'reused_existing': resumed}, ensure_ascii=False), flush=True)

    summary = {'reports': [reports[session] for session in sessions if session in reports],
               'failures': failures, 'elapsed_s': time.perf_counter() - started}
    label = 'cohort' if set(sessions) == eligible else 'pilot'
    atomic_json(args.output / f'lidar-full-{label}.json', summary)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
