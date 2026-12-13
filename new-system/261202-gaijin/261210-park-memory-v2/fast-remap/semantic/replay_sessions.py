"""Re-extract complete-session semantic candidates on the fixed map_v1 axes."""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

import cv2
import numpy as np

OUTPUT = Path(__file__).resolve().parent
V2 = OUTPUT.parents[1]
sys.path.insert(0, str(V2))

from ingestion import REPO, RGBDSource, atomic_json
from perception import FrameSampler, SegmentTracker, pose_rows, run

SOURCE_1 = '20260813_152548'
SOURCE_2 = '20260827_151638'
SOURCES = {
    SOURCE_1: REPO / 'new-system/261130/dataset-1280x720',
    SOURCE_2: V2 / 'sessions' / SOURCE_2,
}
ENGINE = V2 / 'training/yolo11m-weak-label/weights/best-fp16.engine'
ALIGNMENT = V2 / 'audit/historical-align-0827-to-0813.json'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class PrefetchedSource(RGBDSource):
    """Read the known adaptive frame selection concurrently, in delivery order."""
    def __init__(self, path, workers):
        super().__init__(path, with_poses=True)
        self.workers = workers
        self.io_work_s = 0.
        self.io_wait_s = 0.
        self.delivered = 0

    def _read(self, frame):
        start = time.perf_counter()
        data = super().read(frame)
        return data, time.perf_counter() - start

    def prefetch(self, frames):
        self.executor = ThreadPoolExecutor(max_workers=self.workers)
        self.frames = iter(frames)
        self.pending = deque()
        for _ in range(2 * self.workers):
            self._schedule()

    def _schedule(self):
        frame = next(self.frames, None)
        if frame is not None:
            self.pending.append((frame, self.executor.submit(self._read, frame)))

    def read(self, frame):
        scheduled_frame, future = self.pending.popleft()
        if frame != scheduled_frame:
            raise RuntimeError('prefetch and perception sample schedules diverged')
        start = time.perf_counter()
        data, read_s = future.result()
        self.io_wait_s += time.perf_counter() - start
        self.io_work_s += read_s
        self.delivered += 1
        self._schedule()
        return data

    def close(self):
        self.executor.shutdown(wait=True, cancel_futures=True)


class MeasuredTracker(SegmentTracker):
    def __init__(self, weights, device, session, total):
        super().__init__(weights, device)
        self.session = session
        self.total = total
        self.times_ms = []

    def infer(self, rgb, *, tracks=True):
        import torch
        start = time.perf_counter()
        prediction = super().infer(rgb, tracks=tracks)
        torch.cuda.synchronize()
        self.times_ms.append((time.perf_counter() - start) * 1000)
        if len(self.times_ms) % 100 == 0:
            print(self.session, 'sampled', len(self.times_ms), '/', self.total,
                  'tracker last 100 p50 ms', round(float(np.median(self.times_ms[-100:])), 2), flush=True)
        return prediction


def track_metrics(candidate):
    """A provisional track needs two projected votes for its chosen class."""
    tracks, excluded = [], list(candidate.get('class_switch_candidates', []))
    for item in candidate['tracks']:
        if item['support_count'] >= 2:
            tracks.append(item)
        else:
            excluded.append({**item, 'reason': 'only_one_projected_vote_for_selected_class'})
    candidate['tracks'] = candidate['observations'] = tracks
    candidate['class_switch_candidates'] = excluded
    counts = candidate['counts']
    counts.update(object_tracks=len(tracks), class_switch_candidates=len(excluded))
    return {
        'counts': counts,
        'track_classes': dict(Counter(x['class_name'] for x in tracks)),
        'multi_view_confidence_p50': float(np.median([x['confidence'] for x in tracks])) if tracks else None,
        'multi_view_support_p50': float(np.median([x['support_count'] for x in tracks])) if tracks else None,
        'multi_view_support_frames': sum(x['support_count'] for x in tracks),
        'far_bus_track_count': sum(x['class_name'] == 'bus' and x['depth_q35_m'] > 20 for x in tracks),
        'all_truncated_track_count': sum(x['truncated_only'] for x in tracks),
        'outside_map_observer_tracks': sum(x.get('observer_outside_map_distance_m', 0) > 15 for x in tracks),
    }


def process(session, output, device, readers, engine, alignment_path):
    start = time.perf_counter()
    source = PrefetchedSource(SOURCES[session], readers)
    alignment = alignment_path if session == SOURCE_2 else None
    poses = list(pose_rows(source, session, None, alignment is None, alignment, 0))
    sampler = FrameSampler()
    sample_indices = [frame for frame, world_pose, _ in poses if sampler.keep(world_pose)]
    print(session, 'available', len(poses), 'adaptive samples', len(sample_indices), flush=True)
    model = MeasuredTracker(engine, device, session, len(sample_indices))
    filename = output / f'{session}-candidates.json'
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temp_directory:
        scratch = Path(temp_directory) / filename.name
        source.prefetch(sample_indices)
        try:
            counts = run(source, session, model, iter(poses), len(poses), scratch)
        finally:
            source.close()
        if len(poses) != counts['seen_frames'] or source.delivered != len(sample_indices):
            raise RuntimeError('no full-coverage semantic report was produced')
        candidate = json.loads(scratch.read_text())
    elapsed = time.perf_counter() - start
    details = {
        'session_id': session,
        'method': 'TensorRT FP16 YOLO11m-seg + BoT-SORT + metric RGB-D',
        'kind': 'unreviewed_semantic_candidates',
        'candidate_path': filename.name,
        'coordinate_frame': 'map_v1',
        'rgbd_source': str(SOURCES[session].relative_to(REPO)),
        'pose_source': str((SOURCES[session] / 'pose/poses.txt').relative_to(REPO)),
        'pose_sha256': sha256(SOURCES[session] / 'pose/poses.txt'),
        'historical_alignment_sha256': sha256(alignment) if alignment else None,
        'uses_previously_produced_object_predictions': False,
        'model_engine': str(engine.relative_to(REPO)) if engine.is_relative_to(REPO) else str(engine),
        'model_sha256': sha256(engine),
        'model_validation_scope': 'previous 18-image held-out SAM pseudomask set, four supported validation classes',
        'exhaustive_independent_recall_available': False,
        'metrics_eligible_for_formal_ledger': False,
        'dataset_frames': len(poses),
        'dataset_time_span_s': float(source.times[-1] - source.times[0]),
        'sample_indices': sample_indices,
        'semantic_period_covers_full_export': True,
        'sampled_fraction': len(sample_indices) / len(poses),
        'frame_policy': {'translation_m': sampler.distance_m, 'view_rotation_deg': sampler.angle_deg},
        **track_metrics(candidate),
        'wall_s': elapsed,
        'sampled_frames_per_wall_second': len(sample_indices) / elapsed,
        'input_frames_per_wall_second': len(poses) / elapsed,
        'input_read_workers': readers,
        'rgbd_decode_worker_summed_s': source.io_work_s,
        'rgbd_decode_blocked_s': source.io_wait_s,
        'inference_and_tracking_s': sum(model.times_ms) / 1000,
        'inference_and_tracking_p50_ms': float(np.median(model.times_ms)),
        'inference_and_tracking_p95_ms': float(np.quantile(model.times_ms, .95)),
    }
    candidate.update(semantic_rebuild=details)
    atomic_json(filename, candidate)
    atomic_json(output / f'{session}-report.json', details)
    print(json.dumps({key: value for key, value in details.items() if key != 'sample_indices'},
                     ensure_ascii=False, indent=2), flush=True)
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sessions', nargs='+', choices=sorted(SOURCES))
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--device', default='0')
    parser.add_argument('--readers', type=int, default=3)
    parser.add_argument('--engine', type=Path, default=ENGINE)
    parser.add_argument('--historical-alignment', type=Path, default=ALIGNMENT)
    args = parser.parse_args()
    if args.readers < 1:
        parser.error('readers must be positive')
    requested = list(dict.fromkeys(args.sessions))
    for session in requested:
        if (args.output / f'{session}-candidates.json').exists():
            parser.error(f'a semantic report already exists for {session}. Use a fresh output directory.')
    import torch
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    for session in requested:
        process(session, args.output.resolve(), args.device, args.readers, args.engine.resolve(),
                args.historical_alignment)


if __name__ == '__main__':
    main()
