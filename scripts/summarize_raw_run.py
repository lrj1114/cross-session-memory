"""Summarize an actual raw worker run; never substitute module timings for throughput."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np


def summarize(run):
    status = json.loads((run / 'status.json').read_text())
    frames = [json.loads(line) for line in (run / 'frames.ndjson').read_text().splitlines()]
    config_path = run.parent / 'config.json'
    config = json.loads(config_path.read_text())
    def distribution(key):
        values = [row[key] for row in frames if row.get(key) is not None]
        return {name: float(value) for name, value in zip(('mean', 'p50', 'p95', 'max'),
            (np.mean(values), *np.percentile(values, [50, 95, 100])))} if values else None
    localized = [row['localization']['status'] == 'localized' for row in frames]
    gaps, start = [], None
    for i, valid in enumerate(localized + [True]):
        if not valid and start is None:
            start = i
        if valid and start is not None:
            end = i - 1
            gaps.append({'first_frame': frames[start]['frame_id'], 'last_frame': frames[end]['frame_id'],
                         'sampled_frames': i - start,
                         'sensor_duration_s': frames[end]['timestamp'] - frames[start]['timestamp']})
            start = None
    with sqlite3.connect(f'file:{run.parent / "baseline.sqlite3"}?mode=ro', uri=True) as db:
        historical = {r[0] for r in db.execute('SELECT entity_id FROM online_entities')}
    historical_reused = set()
    for row in frames:
        historical_reused.update(set(row['delta']['reused_entity_ids']) & historical)
    files = ['src/park_memory/' + name for name in (
        'raw_stream.py', 'online.py', 'online_droid_odometry.py', 'online_localization.py',
        'realtime_perception.py', 'entity_labels.py')]
    report = {
        'status': status['status'], 'run_id': run.name, 'config': config,
        'source_code_sha256': {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in files},
        'input_frames': status.get('input_frames'), 'processed_frames': len(frames),
        'dropped_frames': status.get('dropped_frames'), 'startup_s': status.get('startup_s'),
        'wall_s': status.get('wall_s'),
        'end_to_end_fps': len(frames) / status['wall_s'] if status.get('wall_s') else None,
        'sensor_duration_s': frames[-1]['timestamp'] - frames[0]['timestamp'] if frames else 0,
        'localized_frames': sum(localized),
        'localization_gate_pass_fraction': sum(localized) / len(frames) if frames else None,
        'independent_pose_accuracy_validated': False, 'query_pose_files_used': False,
        'latency_ms': distribution('latency_ms'), 'frame_total_ms': distribution('frame_total_ms'),
        'source_to_memory_ms': distribution('source_to_memory_ms'),
        'source_to_publish_ms': distribution('source_to_publish_ms'),
        'unlocalized_reasons': dict(Counter(row['localization'].get('reason', 'unknown')
            for row, valid in zip(frames, localized) if not valid)),
        'longest_unlocalized_intervals': sorted(gaps, key=lambda x: x['sensor_duration_s'], reverse=True)[:10],
        'historical_entity_ids_reused': sorted(historical_reused),
        'historical_entity_ids_reused_count': len(historical_reused),
        'baseline_counts': status.get('baseline_counts'),
        'final_counts': status.get('state', {}).get('counts'),
        'notes': ['Gate pass fraction is not independently measured accuracy.',
                  'latency_ms excludes decoding and UI projection; frame_total_ms includes them.',
                  'wall_s includes the whole stream loop, not model startup.',
                  'Unpaced runs have no source arrival age; null is intentional.'],
    }
    (run / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    args = parser.parse_args()
    result = summarize(args.run)
    print(json.dumps({key: result[key] for key in ('status', 'processed_frames', 'dropped_frames',
        'end_to_end_fps', 'localization_gate_pass_fraction', 'historical_entity_ids_reused_count')}, indent=2))
