"""Inspect ROS1 RealSense recordings and route trustworthy sensor streams."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re
import struct
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[2]
RAW = REPO / 'data/original-recordings'
PROCESSED = REPO / 'data/processed-recordings'
SESSION = re.compile(r'\d{8}_\d{6}')


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False, encoding='utf-8') as stream:
        temp = Path(stream.name)
        try:
            json.dump(data, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write('\n')
            stream.close()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError('truncated ROS bag record')
    return data


def _uint(stream):
    return struct.unpack('<I', _exact(stream, 4))[0]


def bag_compression(path, sample_chunks=3):
    """Sample actual chunk headers while seeking past compressed image payloads."""
    codecs = []
    with Path(path).open('rb') as stream:
        if stream.readline(32) != b'#ROSBAG V2.0\n':
            raise ValueError('expected ROS1 bag v2.0')
        file_size = Path(path).stat().st_size
        while len(codecs) < sample_chunks and stream.tell() < file_size:
            size = _uint(stream)
            if not 0 < size <= 1024 * 1024:
                raise ValueError('invalid ROS bag header size')
            end = stream.tell() + size
            fields = {}
            while stream.tell() < end:
                field_size = _uint(stream)
                if stream.tell() + field_size > end:
                    raise ValueError('invalid ROS bag header field')
                name, sep, value = _exact(stream, field_size).partition(b'=')
                if not sep:
                    raise ValueError('malformed ROS bag header key')
                fields[name] = value
            data_size = _uint(stream)
            if stream.tell() + data_size > file_size:
                raise ValueError('ROS bag record data extends beyond EOF')
            if fields.get(b'op') == b'\x05':
                codecs.append(fields[b'compression'].decode('ascii'))
            stream.seek(data_size, 1)
    if not codecs:
        raise ValueError('no ROS bag chunks found')
    return dict(Counter(codecs))


def trajectory_health(path):
    """Check actual samples and timing even when the recorder marked rows valid."""
    frames, odom_frames = set(), set()
    values = []
    total = 0
    with Path(path).open(newline='') as stream:
        for row in csv.DictReader(stream):
            total += 1
            frames.add(row['lidar_frame_id'])
            odom_frames.add(row['odom_frame_id'])
            if row['pose_valid'].lower() == 'true':
                try:
                    values.append([float(row[k]) for k in ('pose_host_time_s', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')])
                except ValueError:
                    continue
    samples = np.asarray(values, dtype=np.float64).reshape(-1, 8)
    finite = np.isfinite(samples).all(axis=1)
    norms = np.linalg.norm(samples[:, 4:], axis=1)
    valid = samples[finite & (np.abs(norms - 1) < 0.02)]
    times, positions = valid[:, 0], valid[:, 1:4]
    dt = np.diff(times)
    positive = dt > 0
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    speeds = steps[positive] / dt[positive]
    max_speed = float(speeds.max()) if speeds.size else None
    z_span = float(np.ptp(positions[:, 2])) if len(positions) else None
    reasons = []
    if len(valid) != total or total < 2:
        reasons.append('invalid_or_missing_pose_rows')
    if np.any(dt < 0) or np.any((dt == 0) & (steps > 1e-6)) or max_speed is None:
        reasons.append('unusable_pose_timestamps')
    if max_speed is not None and max_speed > 5.0:
        reasons.append('pose_speed_over_5_m_s')
    allowed = not reasons
    if z_span is not None and z_span > 3:
        reasons.append('height_range_over_3_m')
    return {
        'rows': total, 'valid_rows': len(valid), 'lidar_frames': sorted(frames),
        'odometry_frames': sorted(odom_frames), 'nonincreasing_intervals': int((dt <= 0).sum()),
        'max_speed_m_s': max_speed, 'z_span_m': z_span,
        'candidate_allowed': allowed, 'height_review': z_span is not None and z_span > 3,
        'diagnostics': reasons,
    }


class RGBDSource:
    """Read exported aligned RGB-D in order, with an optional reference pose file."""
    def __init__(self, path, *, with_poses=False):
        self.path = Path(path)
        calibration = json.loads((self.path / 'camera_info.json').read_text())
        self.shape = int(calibration['height']), int(calibration['width'])
        self.k = np.asarray(calibration['intrinsics'], np.float64)
        if self.k.shape != (3, 3) or not np.isfinite(self.k).all() or min(self.k[0, 0], self.k[1, 1]) <= 0:
            raise ValueError('invalid color intrinsics')
        if any(calibration.get('distortion', [])):
            raise ValueError('rectified color intrinsics are required')
        self.times = np.asarray(json.loads((self.path / 'timestamps.json').read_text()), dtype=float)
        if self.times.ndim != 1 or not np.isfinite(self.times).all() or np.any(np.diff(self.times) <= 0):
            raise ValueError('must supply finite strictly increasing RGB-D timestamps')
        self.poses = None
        if with_poses:
            self.poses = np.loadtxt(self.path / 'pose/poses.txt', ndmin=2).reshape(-1, 4, 4)
            if len(self.poses) != len(self.times) or not np.isfinite(self.poses).all():
                raise ValueError('reference requires one finite aligned pose per timestamp')

    def read(self, frame):
        import cv2
        if frame < 0 or frame >= len(self.times):
            raise IndexError(frame)
        name = f'{frame:06d}'
        image_path = self.path / 'rgb' / f'{name}.png'
        if not image_path.exists():
            image_path = self.path / 'rgb' / f'{name}.jpg'
        bgr = cv2.imread(str(image_path))
        depth = np.load(self.path / 'depth' / f'{name}.npy', allow_pickle=False)
        if bgr is None or bgr.shape[:2] != self.shape or depth.shape != self.shape:
            raise ValueError(f'RGB-D frame {frame} disagrees with color intrinsics')
        if not np.issubdtype(depth.dtype, np.floating):
            raise ValueError(f'RGB-D frame {frame} must store metric floating-point depth')
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), depth.astype(np.float32, copy=False)


def inspect_session(recording, processed=PROCESSED):
    sid = recording.name
    cameras = json.loads((recording / 'realsense.metadata.json').read_text())['profiles']
    config = json.loads((recording / 'session_config.json').read_text())
    streams = set(config['realsense'].get('streams', '').split(','))
    width, height, fps = map(int, re.fullmatch(r'(\d+)x(\d+)@(\d+)', cameras['depth']).groups())
    bag = recording / 'realsense.bag'
    codecs = bag_compression(bag)
    separate_imu = (recording / 'unitree_imu.csv').is_file()
    camera_imu = {'accel', 'gyro'}.issubset(streams)
    health = trajectory_health(recording / 'lidar/trajectory.csv')
    frames = health['lidar_frames']
    if (width, height, set(codecs), camera_imu, separate_imu, frames) == (848, 480, {'none'}, True, False, ['odom']):
        group = 'A'
    elif (width, height, set(codecs), camera_imu, separate_imu, frames) == (640, 480, {'lz4'}, False, True, ['body']):
        group = 'B'
    else:
        group = 'unknown'
    if group != 'A' or not health['candidate_allowed']:
        route = 'visual_relocalization'
    elif health['height_review']:
        route = 'lidar_height_review_then_visual_fallback'
    else:
        route = 'lidar_then_visual_fallback'
    source = Path(processed) / sid / 'rgbd'
    rgbd = {'available': False}
    if source.is_dir():
        rgbd['path'] = str(source)
        try:
            from PIL import Image
            dataset = RGBDSource(source)
            image_path = source / 'rgb/000000.png'
            if not image_path.exists():
                image_path = source / 'rgb/000000.jpg'
            with Image.open(image_path) as image:
                image_size = image.size[::-1]
            depth = np.load(source / 'depth/000000.npy', mmap_mode='r', allow_pickle=False)
            if dataset.shape != depth.shape or dataset.shape != image_size or not np.issubdtype(depth.dtype, np.floating):
                raise ValueError('processed sample differs from calibrated RGB-D schema')
            rgbd.update(available=True, frames=len(dataset.times), height=dataset.shape[0], width=dataset.shape[1],
                        verified_depth_unit='metres_per_export_contract',
                        inspected_frame=0, fx=float(dataset.k[0, 0]), fy=float(dataset.k[1, 1]))
        except (ValueError, FileNotFoundError, OSError) as exc:
            rgbd['error'] = str(exc)
    meta = json.loads((recording / 'lidar/metadata.json').read_text())
    return {
        'session_id': sid, 'group': group, 'bag_bytes': bag.stat().st_size,
        'depth_width': width, 'depth_height': height, 'depth_rate_hz': fps,
        'sampled_chunk_codecs': codecs, 'bag_scope': 'first three chunk headers',
        'camera_imu': camera_imu, 'unitree_imu_csv': separate_imu,
        'lidar_source': meta['source'], 'lidar_scans_in_metadata': meta['saved_frames'],
        'lidar_scan_files': sum(1 for _ in (recording / 'lidar/frames').glob('scan_*.npz')),
        'trajectory': health, 'route': route, 'rgbd': rgbd,
        'map_admission': 'pending_map_localization',
    }


def audit(recordings, processed=PROCESSED):
    records = [inspect_session(d, processed) for d in sorted(Path(recordings).iterdir())
               if SESSION.fullmatch(d.name) and d.is_dir()]
    if not records:
        raise ValueError('recording root contains no timestamped sessions')
    return {'session_count': len(records), 'groups': dict(Counter(r['group'] for r in records)),
            'routes': dict(Counter(r['route'] for r in records)), 'sessions': records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-root', type=Path, default=RAW)
    parser.add_argument('--processed-root', type=Path, default=PROCESSED)
    parser.add_argument('--output', type=Path, default=ROOT / 'audit/intake.json')
    args = parser.parse_args()
    report = audit(args.raw_root, args.processed_root)
    atomic_json(args.output, report)
    print({key: value for key, value in report.items() if key != 'sessions'})


if __name__ == '__main__':
    main()
