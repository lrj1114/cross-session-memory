"""Audit a recording's complete CSV and bag indexes, without decoding all images."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from rosbags.rosbag1 import Reader


def audit_csv(path):
    streams = defaultdict(list)
    with path.open() as handle:
        for row in csv.DictReader(handle):
            streams[row['stream_name']].append(row)
    report = {}
    for name, rows in streams.items():
        numbers = np.array([int(r['frame_number']) for r in rows])
        stamps = np.array([float(r['rs_timestamp_ms']) / 1000 for r in rows])
        host = np.array([int(r['host_time_ns']) / 1e9 for r in rows])
        steps = np.diff(numbers)
        dt = np.diff(stamps)
        report[name] = {
            'rows': len(rows), 'unique_frame_numbers': len(set(numbers.tolist())),
            'first_frame': int(numbers[0]), 'last_frame': int(numbers[-1]),
            'min_frame': int(numbers.min()), 'max_frame': int(numbers.max()),
            'duplicate_frame_number_rows': int(len(numbers)-len(set(numbers.tolist()))),
            'backward_frame_number_transitions': int((steps < 0).sum()),
            'missing_numbers_between_observed_endpoints': int(np.maximum(steps - 1, 0).sum()),
            'nonincreasing_frame_numbers': int((steps <= 0).sum()),
            'timestamp_domains': sorted({r['rs_timestamp_domain'] for r in rows}),
            'first_timestamp_s': float(stamps[0]), 'last_timestamp_s': float(stamps[-1]),
            'span_s': float(stamps[-1] - stamps[0]),
            'mean_observed_hz': float((len(rows)-1) / (stamps[-1]-stamps[0])),
            'median_interval_ms': float(np.median(dt) * 1000),
            'max_interval_ms': float(dt.max() * 1000),
            'nonincreasing_timestamps': int((dt <= 0).sum()),
            'host_minus_device_ms_percentiles_0_50_100': np.percentile((host-stamps)*1000, [0, 50, 100]).tolist(),
        }
    return report


def audit_bag(path):
    with Reader(path) as reader:
        topics = []
        for connection in reader.connections:
            if connection.topic.endswith(('/image/data', '/imu/data')):
                indexes = reader.indexes[connection.id]
                times = np.array([entry.time for entry in indexes], dtype=np.int64)
                topics.append({'topic': connection.topic, 'type': connection.msgtype,
                               'messages': connection.msgcount,
                               'first_record_time_ns': int(times[0]),
                               'last_record_time_ns': int(times[-1]),
                               'record_time_span_s': float((times[-1]-times[0])/1e9)})
        return {'all_messages_including_metadata': reader.message_count,
                'sensor_topics': topics,
                'tf_topics': [c.topic for c in reader.connections if '/tf/' in c.topic],
                'scope': 'Complete ROS1-format RealSense bag index; payloads not decoded. '
                         'SDK tf topics are static sensor extrinsics, not a moving camera trajectory.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; use a new path')
    report = {'recording': str(args.recording.resolve()),
              'csv_streams': audit_csv(args.recording/'realsense.timestamps.csv'),
              'bag_index': audit_bag(args.recording/'realsense.bag')}
    with (args.recording/'lidar/trajectory.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    report['lidar_trajectory'] = {
        'rows': len(rows), 'valid_pose_rows': sum(r['pose_valid'].lower() == 'true' for r in rows),
        'parent_frames': sorted({r['odom_frame_id'] for r in rows}),
        'child_frames': sorted({r['child_frame_id'] for r in rows}),
        'pose_age_s_percentiles_0_50_100': np.percentile([float(r['pose_age_s']) for r in rows], [0, 50, 100]).tolist(),
        'camera_extrinsics_in_source_directory': sorted(str(p.relative_to(args.recording)) for p in args.recording.rglob('*')
                                                      if p.is_file() and any(s in p.name.lower() for s in ('calib', 'extrinsic'))),
        'note': 'Body odometry is not a calibrated camera trajectory. Absence of a named calibration file does not prove none exists elsewhere.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
