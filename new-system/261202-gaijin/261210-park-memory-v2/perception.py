"""Run tracked segmentation and project measured RGB-D object observations to map_v1."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile
import time
from types import SimpleNamespace

import cv2
import numpy as np

from ingestion import REPO, ROOT, RGBDSource, atomic_json
from reused_localization.live_bridge import pose_matrix, transform_points, unproject

PARK_CLASSES = (
    'barrier', 'bench', 'building', 'bus', 'car', 'cart', 'door', 'drain_grate',
    'electrical_box', 'fire_cabinet', 'furniture', 'lamp_post', 'pillar', 'railing',
    'shelf', 'sign', 'temporary_sign', 'traffic_cone', 'trash_can', 'tree', 'person', 'rider',
)
COCO_ALIASES = {'stop sign': 'sign', 'chair': 'furniture', 'dining table': 'furniture'}
MID_RANGE = {'sign': 12., 'drain_grate': 8.5, 'traffic_cone': 10., 'fire_cabinet': 10., 'bench': 12.}
TRUNCATED_HALF_DEPTH = {'bus': 1.25}
GROUNDING_DINO_MODEL = REPO / 'daaam-runtime/models/grounding-dino-tiny'
SAM2_CHECKPOINT = REPO / 'daaam-runtime/models/sam2/sam2.1_b.pt'
MOVABLE = frozenset({'person', 'rider', 'car', 'bus', 'cart', 'barrier', 'traffic_cone',
                     'temporary_sign', 'trash_can', 'furniture', 'shelf'})


@dataclass(frozen=True)
class Projected:
    frame_id: int
    class_name: str
    position_m: list[float]
    observer_m: list[float]
    confidence: float
    bbox_2d: list[float]
    source_frame_path: str
    is_truncated: bool
    effective_depth_pixels: int
    depth_q35_m: float


class FrameSampler:
    """Keep a frame after cumulative travel or camera rotation."""
    def __init__(self, distance_m=.25, angle_deg=5.):
        self.distance_m = distance_m
        self.angle_deg = angle_deg
        self.last_seen = None
        self.last_kept = None
        self.travel = 0.

    def keep(self, pose):
        pose = pose_matrix(pose).copy()
        if self.last_seen is not None:
            self.travel += np.linalg.norm(pose[:3, 3] - self.last_seen[:3, 3])
        self.last_seen = pose
        angle = 0.
        if self.last_kept is not None:
            rotation = self.last_kept[:3, :3].T @ pose[:3, :3]
            angle = np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
        if self.last_kept is None or self.travel >= self.distance_m or angle > self.angle_deg:
            self.last_kept = pose
            self.travel = 0.
            return True
        return False


def project_mask(class_name, confidence, box, mask, depth, intrinsics, pose, frame_id, source_frame_path):
    depth = np.asarray(depth)
    mask = np.asarray(mask, bool)
    if mask.shape != depth.shape or len(depth.shape) != 2:
        raise ValueError('segmentation mask must align with color-referenced metric depth')
    h, w = depth.shape
    x0, y0, x1, y1 = np.asarray(box, dtype=float)
    truncated = x0 <= 2 or x1 >= w - 2 or y1 >= h - 2
    if not np.isfinite([x0, y0, x1, y1, confidence]).all() or x1 <= x0 or y1 <= y0:
        return None
    if truncated and confidence < .60:
        return None
    upper = 25. if class_name == 'bus' else MID_RANGE.get(class_name, 8.5)
    yy, xx = np.nonzero(mask & np.isfinite(depth) & (depth >= .25) & (depth <= upper))
    if len(xx) < 16:
        return None
    z = depth[yy, xx]
    depth_q35 = float(np.quantile(z, .35))
    difference = np.abs(z - depth_q35)
    near = difference <= max(.20, .075 * depth_q35)
    if not near.any():
        near[np.argmin(difference)] = True
    pixel = np.array([[np.median(xx[near]), np.median(yy[near])]])
    pose = pose_matrix(pose)
    position = transform_points(unproject(pixel, [depth_q35], intrinsics), pose)[0]
    return Projected(frame_id, class_name, position.tolist(), pose[:3, 3].tolist(), float(confidence),
                     [float(v) for v in box], str(source_frame_path), bool(truncated), len(xx), depth_q35)


def summarize_track(track_id, records, session_id, method, movable=MOVABLE):
    labels = Counter(r.class_name for r in records)
    label = labels.most_common(1)[0][0]
    records = [r for r in records if r.class_name == label]
    clear = [r for r in records if not r.is_truncated]
    used = clear or records
    positions = np.array([r.position_m for r in used])
    correction = 0.
    if not clear and label in TRUNCATED_HALF_DEPTH:
        rays = positions - np.array([r.observer_m for r in used])
        rays[:, 2] = 0.
        lengths = np.linalg.norm(rays, axis=1)
        normalized = rays / np.maximum(lengths[:, None], .01)
        correction = TRUNCATED_HALF_DEPTH[label]
        positions += correction * normalized
    position_med = np.median(positions, axis=0)
    dist = np.linalg.norm(positions - position_med, axis=1)
    inliers = dist <= max(.5, 3 * float(np.median(dist)))
    if clear:
        weights = [r.confidence * np.sqrt(r.effective_depth_pixels) for r, keep in zip(used, inliers) if keep]
        position = np.average(positions[inliers], axis=0, weights=weights)
    else:
        position = np.median(positions[inliers], axis=0)
    ordered = sorted(used, key=lambda r: (r.confidence, r.effective_depth_pixels), reverse=True)
    best = ordered[0]
    views = [{'frame': r.frame_id, 'image_path': r.source_frame_path, 'bbox_2d': r.bbox_2d,
              'camera_position_m': r.observer_m, 'box_source': 'tracked_segmentation'}
             for r in ordered[:12]]
    if label == 'drain_grate':
        first = views[0]
        independent = [v for v in views[1:] if np.linalg.norm(
            np.asarray(v['camera_position_m']) - first['camera_position_m']) >= .45]
        views = [first, *independent[:3]]
    return {**asdict(best), 'track_id': str(track_id), 'session_id': session_id, 'map_version': 'map_v1',
            'localization': {'method': method}, 'position_m': position.tolist(),
            'truncated_only': not bool(clear), 'truncation_correction_m': correction,
            'support_frames': [r.frame_id for r in records], 'support_count': len(records),
            'valid_interval': [min(r.frame_id for r in records), max(r.frame_id for r in records)],
            'evidence_paths': [view['image_path'] for view in views], 'review_views': views,
            'mobility': 'movable' if label in movable else 'immovable'}


class SegmentTracker:
    backend = 'yolo'
    classes = frozenset(PARK_CLASSES)
    movable = MOVABLE
    object_threshold = .45

    def __init__(self, weights, device='cpu', imgsz=640):
        from ultralytics import YOLO
        weights = Path(weights)
        if not weights.is_file():
            raise FileNotFoundError(weights)
        self.device, self.imgsz = device, imgsz
        # The task must also be explicit for TensorRT engines.
        self.model = YOLO(str(weights), task='segment')

    def infer(self, rgb, *, tracks=True):
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        options = dict(source=bgr, device=self.device, imgsz=self.imgsz, conf=.25,
                       retina_masks=True, verbose=False)
        if tracks:
            return self.model.track(**options, persist=True, tracker='botsort.yaml')[0]
        return self.model.predict(**options)[0]

    def observe(self, rgb, depth):
        prediction = self.infer(rgb)
        if prediction.masks is None:
            return []
        boxes = prediction.boxes
        ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(boxes)
        labels = (prediction.names[cls] for cls in boxes.cls.int().cpu().tolist())
        return [(track_id, COCO_ALIASES.get(label, label), label, conf, box, mask > .5)
                for track_id, label, conf, box, mask in zip(ids, labels, boxes.conf.cpu().tolist(),
                                                          boxes.xyxy.cpu().numpy(), prediction.masks.data.cpu().numpy())]


class GroundedSegmentTracker:
    backend = 'grounding-dino-sam2'
    object_threshold = .32

    def __init__(self, model_path, sam2_weights, device):
        from ultralytics.trackers.bot_sort import BOTSORT
        from ultralytics.utils import IterableSimpleNamespace, YAML
        from ultralytics.utils.checks import check_yaml

        for path in (str(REPO / 'src'), str(ROOT.parent)):
            if path not in sys.path:
                sys.path.insert(0, path)
        from object_quality import MAPPING_VOCABULARY, OpenVocabularySAM2, _CLASSES, _MOVABLE

        self.vocabulary = MAPPING_VOCABULARY
        self.class_ids = {label: index for index, label in enumerate((*_CLASSES, 'cabinet'))}
        self.classes = frozenset(self.class_ids)
        self.movable = MOVABLE | _MOVABLE
        self.detector = OpenVocabularySAM2(model_path, sam2_weights, device=device,
                                           confidence=self.object_threshold)
        settings = YAML.load(check_yaml('botsort.yaml'))
        # Raw GroundingDINO scores have a different scale from YOLO scores.
        settings.update(device=device, track_high_thresh=self.object_threshold,
                        new_track_thresh=self.object_threshold, with_reid=False)
        self.tracker = BOTSORT(args=IterableSimpleNamespace(**settings))

    @staticmethod
    def people(rows):
        return [(None, 'person', 'person', float(row['confidence']), np.asarray(row['bbox_xyxy']), None)
                for row in rows]

    def observe_people(self, rgb):
        return self.people(self.detector.detect_instances(rgb, vocabulary=('person',))['humans'])

    def observe(self, rgb, depth):
        import torch
        from ultralytics.engine.results import Boxes

        measured = self.detector.detect_instances(rgb, depth=depth, max_depth_m=25.,
                                                   vocabulary=self.vocabulary, subtract_humans=True)
        rows = measured['objects']
        boxes = np.asarray([[*row['bbox_xyxy'], row['confidence'], self.class_ids[row['class_name']]]
                            for row in rows], dtype=np.float32).reshape(-1, 6)
        tracks = self.tracker.update(Boxes(torch.from_numpy(boxes), rgb.shape[:2]).numpy(),
                                     cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        ids = {int(row[-1]): int(row[4]) for row in tracks}
        found = [(ids.get(index), row['class_name'], row['class_name'], float(row['confidence']),
                  np.asarray(row['bbox_xyxy']), row['mask']) for index, row in enumerate(rows)]
        return found + self.people(measured['humans'])


def source_path(source, index):
    path = source.path / 'rgb' / f'{index:06d}.png'
    if not path.exists():
        path = path.with_suffix('.jpg')
    absolute = Path(os.path.abspath(path))
    return str(absolute.relative_to(REPO)) if absolute.is_relative_to(REPO) else str(absolute)


def mesh_xy_index(coverage):
    from scipy.spatial import cKDTree
    with Path(coverage).open('rb') as stream:
        for line in stream:
            if line == b'DATA binary\n':
                break
        vertices = np.fromfile(stream, dtype='<f4').reshape(-1, 3)
    return cKDTree(vertices[:, :2])


def pose_rows(source, session, visual_path, use_reference, historical_alignment, start):
    if use_reference or historical_alignment:
        if source.poses is None:
            raise ValueError('expected dataset poses for historical replay')
        transform = np.eye(4)
        method = 'map_v1_reference'
        if historical_alignment:
            replay = json.loads(historical_alignment.read_text())
            if replay['source_session'] != session or replay['target_session'] != '20260813_152548':
                raise ValueError('historical alignment names do not match this recording and map_v1')
            if not 0 <= replay['median_residual_m'] <= 2.5:
                raise ValueError('historical alignment residual exceeds intake criteria')
            transform = pose_matrix(replay['T_target_from_source'])
            method = 'historical_fixed_alignment_replay'
        for frame in range(start, len(source.poses)):
            yield frame, transform @ source.poses[frame], method
        return
    with Path(visual_path).open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['frame_id'] >= start:
                yield (row['frame_id'], row.get('world_T_camera'),
                       row['localization']['method'] if row.get('world_T_camera') is not None else None)


def entrance_sign_reviews(source, session_id, poses, device):
    sys.path.append(str(ROOT.parent / '261208-cross-session-memory'))
    from sign_group_detection import recover_sign_groups
    from sign_group_memory import load_sites

    def rgb(frame):
        return REPO / source_path(source, frame)

    dataset = SimpleNamespace(root=source.path, session_id=session_id, poses=poses, rgb=rgb,
                              height=source.shape[0], width=source.shape[1], k=source.k)
    return recover_sign_groups(dataset, load_sites(), device=device)


def write_humans_log(path, people):
    frames = defaultdict(list)
    for row in people:
        frames[row['frame_id']].append({'bbox_xyxy': row['bbox_2d'], 'confidence': row['confidence'],
                                        'class_name': row['class_name']})
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            for frame, humans in sorted(frames.items()):
                stream.write(json.dumps({'frame_index': frame, 'humans': humans},
                                        ensure_ascii=False, allow_nan=False) + '\n')
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def run(source, session_id, model, pose_source, limit, output, *, sign_device='cpu', humans_log=None):
    sampler = FrameSampler()
    by_track = defaultdict(list)
    fallback, people = [], []
    metrics = Counter()
    object_latency, people_latency = [], []
    methods = set()
    sign_poses = np.full((len(source.times), 4, 4), np.nan)
    previous_people_frame = float('-inf')
    for frame, pose, method in pose_source:
        if metrics['seen_frames'] >= limit:
            break
        metrics['seen_frames'] += 1
        if pose is not None:
            sign_poses[frame] = pose
        timestamp = float(source.times[frame])
        observe_objects = pose is None or sampler.keep(pose)
        # A stationary camera can still see events. Sample people at 5 Hz when
        # requested, independent of the spatial keyframe policy for objects.
        observe_people = humans_log is not None and timestamp - previous_people_frame >= .2 - .001
        if not observe_objects and not observe_people:
            continue
        if pose is None:
            # Keep anonymous evidence at up to the original RGB-D cadence.
            metrics['unlocalized_frames'] += 1
        else:
            methods.add(method)
        rgb, depth = source.read(frame)
        start = time.perf_counter()
        if observe_objects:
            detections = model.observe(rgb, depth)
            metrics['inferred_frames'] += 1
            object_latency.append((time.perf_counter() - start) * 1000)
        else:
            detections = model.observe_people(rgb)
            metrics['human_only_inferred_frames'] += 1
            people_latency.append((time.perf_counter() - start) * 1000)
        previous_people_frame = timestamp
        evidence_path = source_path(source, frame)
        for track_id, label, original, conf, bbox, mask in detections:
            if label in {'person', 'rider'}:
                people.append({'frame_id': frame, 'timestamp': timestamp,
                               'track_id': track_id, 'bbox_2d': bbox.tolist(), 'confidence': conf,
                               'class_name': label, 'source_frame_path': evidence_path})
                if label == 'person':
                    continue
            if label not in model.classes or conf < model.object_threshold:
                fallback.append({'frame_id': frame, 'source_frame_path': evidence_path, 'track_id': track_id,
                                 'bbox_2d': bbox.tolist(), 'confidence': conf, 'proposed_class': original,
                                 'reason': 'open_vocabulary' if label not in model.classes else 'low_confidence'})
                continue
            if pose is None or track_id is None:
                continue
            result = project_mask(label, conf, bbox, mask, depth, source.k, pose, frame, evidence_path)
            if result is not None:
                by_track[track_id].append(result)
                metrics['projected_detections'] += 1
                metrics['truncated_projections'] += result.is_truncated
    if len(methods) > 1:
        raise ValueError('report mixed localization methods separately')
    method = next(iter(methods), None)
    objects = [summarize_track(track_id, rows, session_id, method, model.movable)
               for track_id, rows in by_track.items() if len(rows) >= 2]
    single_view = [{**asdict(rows[0]), 'track_id': str(track_id), 'reason': 'single_projected_view'}
                   for track_id, rows in by_track.items() if len(rows) == 1]
    if model.backend == 'grounding-dino-sam2':
        single_view.extend({**item, 'reason': 'single_view_of_assigned_class'}
                           for item in objects if item['support_count'] < 2)
        objects = [item for item in objects if item['support_count'] >= 2]
    coverage = ROOT / 'map_v1/map_v1.pcd'
    if objects and coverage.is_file():
        index = mesh_xy_index(coverage)
        for item in objects:
            distances, _ = index.query([item['position_m'][:2], item['observer_m'][:2]])
            item['outside_map_distance_m'] = float(distances[0])
            item['observer_outside_map_distance_m'] = float(distances[1])
    report = {'session_id': session_id, 'map_version': 'map_v1', 'perception_backend': model.backend,
              'observations': objects, 'tracks': objects,
              'single_view_candidates': single_view,
              'anonymous_people': people, 'open_vocab_candidates': fallback,
              'counts': {**metrics, 'object_tracks': len(objects), 'anonymous_detections': len(people),
                         'fallback_detections': len(fallback)},
              'inference_p50_ms': float(np.median(object_latency)) if object_latency else None,
              'metric_accuracy_accepted': False, 'complete_patrol': False}
    report['entrance_sign_reviews'] = entrance_sign_reviews(source, session_id, sign_poses, sign_device)
    if humans_log is not None:
        report['human_only_inference_p50_ms'] = float(np.median(people_latency)) if people_latency else None
        write_humans_log(humans_log, people)
    atomic_json(output, report)
    return report['counts']


def benchmark(sources, model, frames, output):
    import torch
    if frames < len(sources):
        raise ValueError('need at least one sample per source')
    timings, labels = [], Counter()
    first, _ = sources[0].read(0)
    for _ in range(10):
        model.infer(first, tracks=False)
    for j, source in enumerate(sources):
        count = frames // len(sources) + (j < frames % len(sources))
        for frame in np.linspace(0, len(source.times) - 1, count, dtype=int):
            rgb, _ = source.read(frame)
            if model.device != 'cpu':
                torch.cuda.synchronize()
            start = time.perf_counter()
            pred = model.infer(rgb, tracks=False)
            if model.device != 'cpu':
                torch.cuda.synchronize()
            timings.append((time.perf_counter() - start) * 1000)
            labels.update(pred.names[i] for i in pred.boxes.cls.int().cpu().tolist())
    report = {'requested_frames': frames, 'measured_frames': len(timings),
              'includes': 'batch 1 RGB conversion, preprocessing, inference and segmentation postprocess',
              'weights_backend': str(model.model.ckpt_path), 'device': model.device, 'image_size': model.imgsz,
              'fps': 1000 / float(np.mean(timings)), 'p50_ms': float(np.median(timings)),
              'p95_ms': float(np.percentile(timings, 95)), 'detections_by_label': dict(labels),
              'recall': None, 'recall_reason': 'no independent exhaustive ground truth associated with these samples'}
    atomic_json(output, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('yolo', 'grounding-dino-sam2'), default='yolo')
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--sam2-weights', type=Path, default=SAM2_CHECKPOINT)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--imgsz', type=int, default=640)
    actions = parser.add_subparsers(dest='action', required=True)
    bench = actions.add_parser('benchmark')
    bench.add_argument('source', type=Path, nargs='+')
    bench.add_argument('--frames', type=int, default=500)
    bench.add_argument('--output', type=Path, default=ROOT / 'audit/perception-benchmark.json')
    trial = actions.add_parser('replay')
    trial.add_argument('session')
    trial.add_argument('source', type=Path)
    mode = trial.add_mutually_exclusive_group(required=True)
    mode.add_argument('--visual-poses', type=Path)
    mode.add_argument('--reference', action='store_true')
    mode.add_argument('--historical-alignment', type=Path)
    trial.add_argument('--start', type=int, default=0)
    trial.add_argument('--limit', type=int, default=300)
    trial.add_argument('--output', type=Path, required=True)
    trial.add_argument('--humans-log', type=Path, help='Write fresh person detections for Stage 4')
    args = parser.parse_args()
    cv2.setNumThreads(3)
    device = f'cuda:{args.device}' if args.device.isdecimal() else args.device
    humans_log = getattr(args, 'humans_log', None)
    if args.backend == 'yolo':
        if args.weights is None:
            parser.error('--weights is required for the YOLO backend')
        if humans_log is not None:
            parser.error('--humans-log requires the grounding-dino-sam2 backend')
        model = SegmentTracker(args.weights, args.device, args.imgsz)
    else:
        if args.action != 'replay':
            parser.error('grounding-dino-sam2 is available for replay')
        if humans_log is not None and humans_log.resolve() == args.output.resolve():
            parser.error('--humans-log and --output must use distinct paths')
        model = GroundedSegmentTracker(args.weights or GROUNDING_DINO_MODEL, args.sam2_weights, device)
    if args.action == 'benchmark':
        report = benchmark([RGBDSource(p) for p in args.source], model, args.frames, args.output)
    else:
        if args.reference and args.session != '20260813_152548':
            parser.error('reference pose mode is only allowed for the first map session')
        source = RGBDSource(args.source, with_poses=args.reference or args.historical_alignment is not None)
        if not 0 <= args.start < len(source.times) or args.limit <= 0:
            parser.error('invalid frame window')
        poses = pose_rows(source, args.session, args.visual_poses, args.reference, args.historical_alignment, args.start)
        report = run(source, args.session, model, poses, args.limit, args.output,
                     sign_device=device, humans_log=humans_log)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
