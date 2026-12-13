"""Process arriving RGB-D into a persistent first-map branch, with no query poses.

The bundled source replays raw sensor files at their capture cadence. Images are
processed on arrival, not read from a saved localization/detection result. A
JSON-lines producer can use the same process_rgbd function for a live camera.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import threading
import time
import uuid

import numpy as np

from .entity_labels import classify_safety, presentation_fields
from .inspection_focus import inspection_fields, inspection_policy_metadata, is_recordworthy_change
from .live_bridge import intrinsics_matrix, pose_matrix, unproject, transform_points
from .online import OnlineMemory
from .raw_map_context import camera_context


def atomic_json(path, data):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False))
    temporary.replace(path)


def present(entity):
    fields = inspection_fields(entity)
    result = {**entity, **presentation_fields(entity), **classify_safety(entity), **fields}
    if fields['inspection_visible']:
        result.update(display_name=fields['inspection_name'], display_category=fields['inspection_category'])
    return result


def apply_inspection_view(result):
    """Project a native run for patrol use without modifying its evidence.

    Source observations include provisional masks for asynchronous binding.
    Only named, relevant objects belong in the public video/map/list view.
    """
    state = result.get('state') or {}
    raw_entities = [e for e in state.get('entities', []) if e.get('observed_this_run')]
    kept = [present(e) for e in raw_entities if inspection_fields(e)['inspection_visible']]
    identities = {e['entity_id'] for e in kept}
    state['entities'] = kept
    state['recent_events'] = [event for event in state.get('recent_events', [])
                              if event.get('entity_id') in identities]
    state.setdefault('counts', {})['inspection_entities'] = len(kept)
    frame = result.get('latest_frame')
    raw_annotations = kept_annotations = 0
    if frame:
        for shape in ('boxes', 'points'):
            rows = frame.get(shape, [])
            raw_annotations += len(rows)
            # Current-frame semantics take precedence over a final entity
            # caption. Never name a live region using a future description.
            def visible(item):
                if 'inspection_visible' in item:
                    return item['inspection_visible'] is True
                if item.get('semantic_status') == 'awaiting_dam_description':
                    return False
                return item.get('entity_id') in identities
            frame[shape] = [item for item in rows if visible(item)]
            kept_annotations += len(frame[shape])
    result['state'] = state
    result['focus_policy'] = {
        **inspection_policy_metadata(),
        'counts': {'entities': {'raw': len(raw_entities), 'visible': len(kept),
                     'hidden': len(raw_entities)-len(kept)},
        'annotations': {'raw': raw_annotations, 'visible': kept_annotations,
                        'hidden': raw_annotations-kept_annotations}},
    }
    result['task_filter'] = result['focus_policy']
    return result


def preview_snapshot(memory, *, map_limit=4000, event_limit=30):
    """Small view projection; full embeddings/provenance stay in the history DB."""
    snapshot = memory.snapshot(entity_ids=[], map_limit=0, event_limit=event_limit)
    fields = ('entity_id', 'category', 'description', 'position', 'reported_position', 'identity_status',
              'localization_status', 'observation_count', 'first_seen', 'last_seen', 'last_session_id', 'attributes')
    projection = ','.join("'"+key+"',json_extract(data,'$."+key+"')" for key in fields)
    snapshot['entities'] = [present(json.loads(row[0])) for row in memory.db.execute(
        "SELECT json_object("+projection+") FROM online_entities WHERE identity_status!='aliased' ORDER BY last_seen DESC")]
    snapshot['map_cells'] = [{'position': [round(float(v), 3) for v in json.loads(row[0])]} for row in memory.db.execute(
        "SELECT json_extract(data,'$.position') FROM online_map_cells ORDER BY last_seen DESC,cell_key LIMIT ?", (map_limit,))]
    return snapshot


def save_image(directory, rgb):
    import cv2
    ok, encoded = cv2.imencode('.jpg', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise ValueError('image encoding failed')
    content = encoded.tobytes()
    key = hashlib.sha256(content).hexdigest()
    path = Path(directory)/f'{key}.jpg'
    if not path.exists():
        path.write_bytes(content)
    return path, key


def frame_evidence(observation, entity_id=None):
    evidence = observation.get('evidence', {})
    key = evidence.get('sha256')
    if not key:
        return None
    label = present(observation)
    annotation = {'entity_id': entity_id, 'track_id': observation.get('track_id'),
                  'display_name': label['display_name'], 'safety_priority': label['safety_priority'],
                  'display_category': label['display_category'],
                  'inspection_visible': label['inspection_visible'],
                  'inspection_category': label['inspection_category'],
                  'semantic_status': observation.get('attributes', {}).get('semantic_status'),
                  'detector_score': evidence.get('detector_score'), 'bbox_source': evidence.get('bbox_source'),
                  'semantic_source_frame_id': evidence.get('semantic_source_frame_id')}
    boxes, points = [], []
    if evidence.get('bbox'):
        boxes = [{**annotation, 'bbox_xyxy': evidence['bbox']}]
    elif evidence.get('pixel'):
        points = [{**annotation, 'pixel': evidence['pixel']}]
    return {'image_url': '/raw-evidence/'+key, 'frame_id': evidence.get('frame_id'),
            'observed_at': evidence.get('observed_at', observation.get('timestamp')),
            'image_width': evidence.get('image_width'), 'image_height': evidence.get('image_height'),
            'boxes': boxes, 'points': points, 'annotation_status': 'box' if boxes else 'point' if points else 'not_saved'}


def prepare_reference(config, output):
    """Historical first-session-only seed, reprojected in its own native frame.

    The reference may have been built before startup. No held-out session pose,
    26-session alignment, or latest-session entity is imported into this map.
    """
    import cv2
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    images = output/'evidence'
    images.mkdir(exist_ok=True)
    database = output/'baseline.sqlite3'
    if database.exists() and (output/'baseline.json').exists():
        return database
    root = Path(config['reference_dataset'])
    times = np.asarray(json.loads((root/'timestamps.json').read_text()), float)
    k = intrinsics_matrix(json.loads((root/'camera_info.json').read_text())['intrinsics'])
    poses = np.loadtxt(root/'pose/poses.txt').reshape(-1, 4, 4)
    if len(times) != len(poses):
        raise ValueError('historical map pose/timestamp length mismatch')
    reference = config['reference_session']
    annotations = {}
    if config.get('reference_annotations'):
        sidecar = json.loads(Path(config['reference_annotations']).read_text())
        if sidecar['reference_session'] != reference:
            raise ValueError('reference annotation session differs from historical first map')
        annotations = sidecar.get('annotations', {})
    with OnlineMemory(database, coordinate_frame=config['coordinate_frame']) as memory, Path(config['seed_file']).open() as source:
        surface_saved = False
        for line in source:
            packet = json.loads(line)
            if packet['session_id'] != reference:
                continue
            frame = int(np.argmin(abs(times-float(packet['timestamp']))))
            observations = []
            for old in packet['observations']:
                if not classify_safety(old)['safety_relevant']:
                    continue
                evidence = dict(old['evidence'])
                category = presentation_fields(old)['display_category']
                evidence['original_category'] = old['category']
                source_frame = int(evidence['frame_id'])
                uv = evidence.get('pixel')
                d = evidence.get('current_patch_depth_m')
                if uv is None or d is None or not 0 <= source_frame < len(poses):
                    continue
                rgb_path = root/'rgb'/f'{source_frame:06d}.png'
                rgb = cv2.cvtColor(cv2.imread(str(rgb_path)), cv2.COLOR_BGR2RGB)
                path, key = save_image(images, rgb)
                position = transform_points(unproject(np.asarray([uv]), np.asarray([d]), k), poses[source_frame])[0]
                evidence.update(rgb_path=str(path), sha256=key, image_width=rgb.shape[1], image_height=rgb.shape[0],
                                position_method='historical_first_session_native_rgbd', historical_reference_only=True)
                observation = {**old, 'category': category, 'position': position.tolist(), 'evidence': evidence}
                annotation = annotations.get(str(source_frame)+':'+str(old['track_id']))
                if annotation:
                    if annotation['category'] != category or annotation['evidence']['source_rgb_sha256'] != hashlib.sha256(rgb_path.read_bytes()).hexdigest():
                        raise ValueError('reference annotation does not match original object/image')
                    observation.update(embedding=annotation['embedding'], embedding_kind=annotation['embedding_kind'])
                    observation['evidence'].update(annotation['evidence'])
                observations.append(observation)
            # Sample only historical RGB-D surface, with historical native poses.
            points = []
            if frame % 30 == 0 or not surface_saved:
                depth = np.load(root/'depth'/f'{frame:06d}.npy', allow_pickle=False)
                yy, xx = np.mgrid[12:depth.shape[0]:24, 12:depth.shape[1]:24]
                z = depth[yy, xx]
                valid = np.isfinite(z) & (z > .3) & (z < 20)
                points = transform_points(unproject(np.c_[xx[valid], yy[valid]], z[valid], k), poses[frame]).tolist()
                surface_saved = bool(points)
            memory.ingest({'session_id': reference, 'frame_id': packet['frame_id'], 'timestamp': packet['timestamp'],
                'coordinate_frame': config['coordinate_frame'], 'localization': {'status': 'localized',
                    'version': 'first-native-reference-v1', 'method': 'historical_first_session_map'},
                'observations': observations, 'map_points': points}, mission='safety')
        snapshot = preview_snapshot(memory, event_limit=0)
    snapshot['map_axes'] = config.get('map_axes', [0, 2])
    snapshot['camera_position'], snapshot['trajectory'] = None, []
    atomic_json(output/'baseline.json', snapshot)
    return database


def process_rgbd(memory, tracker, perception, rgb, depth, k, timestamp, frame_id, session_id, evidence_dir, perception_executor=None, semantic_bridge=None):
    """The reusable camera callback: current RGB-D only, no input pose argument."""
    started = time.perf_counter()
    future = perception_executor.submit(perception.process, rgb, frame_id, timestamp, depth=depth, camera_intrinsics=k) if perception_executor else None
    located = tracker.process(rgb, depth, k, timestamp, frame_id)
    found = future.result() if future else perception.process(rgb, frame_id, timestamp, depth=depth, camera_intrinsics=k)
    native = found.get('semantic_backend') == 'daaam_native_dam'
    if semantic_bridge is not None:
        semantic_bridge.annotate(found['observations'])
    pose = pose_matrix(located['world_T_camera']) if located['world_T_camera'] is not None else None
    path, image_hash = save_image(evidence_dir, rgb)
    observations = []
    for item in found['observations']:
        item = dict(item)
        camera_point = item.get('position')
        item['position'] = transform_points([camera_point], pose)[0].tolist() if pose is not None and camera_point is not None else None
        item['evidence'] = {**item.get('evidence', {}), 'rgb_path': str(path), 'sha256': image_hash,
            'frame_id': frame_id, 'observed_at': timestamp, 'available_at': timestamp,
            'image_width': rgb.shape[1], 'image_height': rgb.shape[0], 'pose_source': 'current_raw_rgbd'}
        item['evidence']['camera_position'] = camera_point
        observations.append(item)
    points = []
    if pose is not None and frame_id % 5 == 0:
        yy, xx = np.mgrid[12:depth.shape[0]:24, 12:depth.shape[1]:24]
        z = depth[yy, xx]
        valid = np.isfinite(z) & (z > .3) & (z < 12)
        points = transform_points(unproject(np.c_[xx[valid], yy[valid]], z[valid], k), pose).tolist()
    packet = {'session_id': session_id, 'frame_id': frame_id, 'timestamp': timestamp,
        'coordinate_frame': memory.coordinate_frame, 'localization': located['localization'],
        'observations': observations, 'map_points': points,
        'camera_position': pose[:3, 3].tolist() if pose is not None else None,
        'source': {'mode': 'raw_rgbd_current_pixels', 'query_pose_files_used': False}}
    delta = memory.ingest(packet, mission='all' if native else 'safety')
    associations = {str(association['track_id']): association for association in delta['associations']}
    boxes, markpoints = [], []
    for item in observations:
        # Unnamed regions remain internal source observations so delayed DAM
        # results can bind to the exact track, but are not published as assets.
        if native and not inspection_fields(item)['inspection_visible']:
            continue
        association = associations.get(str(item['track_id']), {})
        if native and not association:
            continue
        frame = frame_evidence(item, association.get('entity_id'))
        if frame:
            for annotation in frame['boxes']+frame['points']:
                annotation['status'] = association.get('status', 'unresolved')
            boxes.extend(frame['boxes']); markpoints.extend(frame['points'])
    if semantic_bridge is not None:
        # Submit only after the source observations have committed, so even an
        # immediate caption must bind to an immutable recorded source frame.
        accepted_tracks = set(associations)
        semantic_bridge.submit(rgb, [track for track in found.get('native_tracks', [])
            if str(track.get('track_id')) in accepted_tracks], frame_id, timestamp)
    return {'packet': packet, 'delta': delta, 'pose': located,
            'latest_frame': {'image_url': '/raw-evidence/'+image_hash, 'frame_id': frame_id,
                'observed_at': timestamp, 'image_width': rgb.shape[1], 'image_height': rgb.shape[0],
                'boxes': boxes, 'points': markpoints},
            'latency_ms': (time.perf_counter()-started)*1000,
            'timings': {'localization_ms': located['processing_ms'], **found.get('timings', {}),
                        'memory_ms': delta['processing_ms']}}


def run_worker(config_path, run_dir, *, paced=True, limit=None):
    worker_started = time.perf_counter()
    from contextlib import closing
    import cv2
    import torch
    from .online_localization import LearnedLandmarkLocalizer, StreamingRGBDTracker
    from .realtime_perception import SafetyPerception
    cv2.setNumThreads(2); torch.set_num_threads(2)
    config, run_dir = json.loads(Path(config_path).read_text()), Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    output = run_dir.parent
    evidence_dir = output/'evidence'
    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    base_status = {'status': 'starting', 'running': True, 'processed_frames': 0, 'dropped_frames': 0,
                   'coordinate_frame': config['coordinate_frame'], 'source_session': config['query_session'],
                   'pose_input': 'raw_rgbd_only', 'historical_pose_source': 'first_session_native_map',
                   'run_id': run_dir.name, 'branch_purpose': 'causal_validation_replay',
                   'paced': bool(paced), 'semantic_model':config.get('semantic_model', 'grounding_dino'),
                   'timing_definitions': {
                       'latency_ms': 'process_rgbd callback only; existing metric unchanged',
                       'frame_total_ms': 'RGB/depth read through callback and any snapshot/status publication; excludes trailing telemetry append',
                       'status_publish_ms': 'snapshot preparation and atomic status-file publication',
                       'source_to_memory_ms': 'paced source capture schedule to callback completion',
                       'source_to_publish_ms': 'paced source capture schedule to completed status-file publication; excludes HTTP/browser',
                       'wall_s': 'stream loop through final snapshot publication, including pacing and telemetry; excludes final timing receipt write',
                       'metrics': 'running snapshots summarize already completed frame/publication samples'}}
    status_file = run_dir/'status.json'
    atomic_json(status_file, base_status)
    memory, localizer, executor, semantic_stream, semantic_bridge = None, None, None, None, None
    try:
        baseline = prepare_reference(config, output)
        with closing(sqlite3.connect(baseline)) as source, closing(sqlite3.connect(run_dir/'live.sqlite3')) as target:
            source.backup(target)
        localizer = LearnedLandmarkLocalizer(config['landmarks'], device=config.get('localization_device', 'cuda:0'),
            weights_dir=config['localization_weights'], max_features=config.get('max_features', 2048),
            retrieval_count=config.get('retrieval_count', 10), guided_retrieval_count=config.get('guided_retrieval_count', 0),
            match_score_threshold=.3)
        sessions = {row[0] for row in localizer.db.execute('SELECT DISTINCT session_id FROM learned_keyframes')}
        if sessions != {config['reference_session']}:
            raise ValueError('raw replay requires a historical first-session-only landmark index')
        # Model weights and historical descriptors are startup work. No query
        # image is loaded until the sensor stream clock starts below.
        localizer._load()
        odometry = None
        if config.get('odometry') == 'droid':
            from .online_droid_odometry import CausalDroidOdometry
            odometry = CausalDroidOdometry(image_width=config.get('odometry_width', 384))
            if config.get('droid_warmup', False):
                base_status['message'] = '正在预热视觉模型，尚未开始接收画面'
                atomic_json(status_file, base_status)
                base_status['warmup'] = odometry.warmup()
                base_status.pop('message', None)
        tracker = StreamingRGBDTracker(localizer, config['query_session']+'-'+run_dir.name, odometry=odometry)
        backend = config.get('perception_backend', 'thread')
        base_status['perception_backend'] = backend
        semantic_model = config.get('semantic_model', 'grounding_dino')
        base_status['semantic_model'] = semantic_model
        options = {'semantic_model':semantic_model} if semantic_model != 'grounding_dino' else {}
        if backend == 'process':
            from .perception_worker import SpawnSafetyPerception
            perception = SpawnSafetyPerception(device=config.get('perception_device', 'cuda:1'),
                startup_timeout_s=config.get('perception_startup_timeout_s', 180.),
                request_timeout_s=config.get('perception_request_timeout_s', 120.), **options)
            executor = perception
            base_status['perception_worker'] = perception.ready
        elif backend == 'thread':
            perception = SafetyPerception(device=config.get('perception_device', 'cuda:1'), **options)
            from concurrent.futures import ThreadPoolExecutor
            executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='safety-perception')
        else:
            raise ValueError('perception_backend must be thread or process')
        memory = OnlineMemory(run_dir/'live.sqlite3', coordinate_frame=config['coordinate_frame'])
        if semantic_model == 'daaam_native_dam':
            from .native_semantics import NativeSemanticStream
            from .raw_semantics import RawSemanticBridge
            semantic_stream = NativeSemanticStream(config.get('native_semantics', {}),
                device=config.get('semantic_device', config.get('perception_device', 'cuda:1')))
            semantic_bridge = RawSemanticBridge(semantic_stream, memory, tracker.session_id, evidence_dir, image_saver=save_image)
            base_status['semantics'] = semantic_bridge.status()
        baseline_counts = memory.snapshot(map_limit=0, event_limit=0)['counts']
        base_status['baseline_counts'] = baseline_counts
        root = Path(config['query_dataset'])
        times = np.asarray(json.loads((root/'timestamps.json').read_text()), float)
        if limit is not None:
            times = times[:limit]
        k = intrinsics_matrix(json.loads((root/'camera_info.json').read_text())['intrinsics'])
        base_status['input_frames'] = len(times)
        base_status['source_duration_s'] = float(times[-1]-times[0]) if len(times) else 0.
        trajectory, latencies, localized, dropped = [], [], 0, 0
        frame_totals, publication_times, memory_ages, publication_ages = [], [], [], []
        metric_frame_id, publication_frame_id, last_result, last_offset = None, None, None, 0.
        index, last_publish, last_snapshot = 0, 0., 0.
        snapshot = preview_snapshot(memory)
        stream_start = time.perf_counter()
        base_status['startup_s'] = stream_start-worker_started

        def update_metrics():
            def latest(values):
                return float(values[-1]) if values else None
            def p95(values):
                return float(np.percentile(values, 95)) if values else None
            base_status.update(metrics_frame_id=metric_frame_id, metrics_completed_frames=len(frame_totals),
                frame_total_ms=latest(frame_totals), frame_total_p95_ms=p95(frame_totals),
                status_publish_ms=latest(publication_times), status_publish_p95_ms=p95(publication_times),
                status_publications=len(publication_times), publication_frame_id=publication_frame_id,
                source_to_memory_ms=latest(memory_ages), source_to_memory_p95_ms=p95(memory_ages),
                source_to_publish_ms=latest(publication_ages), source_to_publish_p95_ms=p95(publication_ages))

        def refresh_snapshot():
            current = preview_snapshot(memory)
            current['entities'] = [{**e, 'observed_this_run': e.get('last_session_id') == tracker.session_id}
                                   for e in current['entities']]
            current['counts']['observations_this_run'] = current['counts']['observations']-baseline_counts['observations']
            current.update(camera_position=last_result['packet']['camera_position'] if last_result else None,
                           trajectory=trajectory[-3000:], map_axes=config.get('map_axes', [0, 2]),
                           camera=camera_context(last_result, k, (last_result or {}).get('latest_frame', {}).get('image_width', int(k[0,2]*2)), config.get('map_axes', [0,2])))
            return current

        def update_current_state(current_snapshot):
            now = time.perf_counter()
            base_status.update(processed_frames=len(latencies), dropped_frames=dropped,
                sensor_elapsed_s=last_offset, fps=len(latencies)/max(now-stream_start, .001),
                processing_fps=1000/float(np.mean(latencies)) if latencies and np.mean(latencies)>0 else None,
                latency_ms=latencies[-1] if latencies else None,
                latency_p95_ms=float(np.percentile(latencies, 95)) if latencies else None,
                localized_frames=localized, state=current_snapshot, updated_at=time.time())
            if last_result:
                base_status.update(localization=last_result['pose']['localization'],
                    latest_frame=last_result['latest_frame'], timings=last_result['timings'])
            update_metrics()
            if semantic_bridge is not None:
                base_status['semantics'] = semantic_bridge.status()

        with (run_dir/'frames.ndjson').open('w') as log, (run_dir/'timeline.ndjson').open('w') as timeline:
            while index < len(times) and not stopping.is_set():
                offset = float(times[index]-times[0])
                if paced:
                    elapsed = time.perf_counter()-stream_start
                    if offset > elapsed:
                        stopping.wait(min(offset-elapsed, .1))
                        continue
                    # Bound processing backlog. Skipped frames are counted; no
                    # stale image is silently labelled as a current detection.
                    if elapsed-offset > .6 and index > 0:
                        new_index = min(len(times)-1, int(np.searchsorted(times-times[0], elapsed-.15)))
                        dropped += max(0, new_index-index)
                        index = new_index
                        offset = float(times[index]-times[0])
                frame_started = time.perf_counter()
                rgb = cv2.imread(str(root/'rgb'/f'{index:06d}.png'))
                if rgb is None:
                    raise FileNotFoundError(f'RGB frame {index}')
                rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
                depth = np.load(root/'depth'/f'{index:06d}.npy', allow_pickle=False).astype(np.float32)
                semantic_args = {'semantic_bridge':semantic_bridge} if semantic_bridge is not None else {}
                result = process_rgbd(memory, tracker, perception, rgb, depth, k, float(times[index]), index,
                                      tracker.session_id, evidence_dir, executor, **semantic_args)
                if semantic_bridge is not None:
                    available = max(float(times[index]), float(times[0])+time.perf_counter()-stream_start)
                    semantic_bridge.poll(available)
                callback_finished = time.perf_counter()
                last_result, last_offset = result, offset
                if paced:
                    memory_ages.append(max(0., (callback_finished-stream_start-offset)*1000))
                latency = result['latency_ms']; latencies.append(latency)
                position = result['packet']['camera_position']
                if position is not None:
                    trajectory.append(position); localized += 1
                elif trajectory and trajectory[-1] is not None:
                    trajectory.append(None)
                now = time.perf_counter()
                published = now-last_publish >= .5 or index == len(times)-1
                publication_ms, publication_age_ms = None, None
                if published:
                    publish_started = time.perf_counter()
                    if now-last_snapshot >= 1. or index == len(times)-1:
                        snapshot = refresh_snapshot()
                        last_snapshot = now
                    snapshot.update(camera_position=position, trajectory=trajectory[-3000:], map_axes=config.get('map_axes', [0, 2]),
                                    camera=camera_context(result, k, rgb.shape[1], config.get('map_axes', [0,2])))
                    base_status['status'] = 'running'
                    update_current_state(snapshot)
                    atomic_json(status_file, base_status)
                    publish_finished = time.perf_counter()
                    publication_ms = (publish_finished-publish_started)*1000
                    publication_times.append(publication_ms)
                    publication_frame_id = index
                    if paced:
                        publication_age_ms = max(0., (publish_finished-stream_start-offset)*1000)
                        publication_ages.append(publication_age_ms)
                    last_publish = publish_finished
                frame_totals.append((time.perf_counter()-frame_started)*1000)
                metric_frame_id = index
                result_log = {'frame_id': index, 'timestamp': float(times[index]), 'latency_ms': latency,
                    'frame_total_ms': frame_totals[-1], 'status_publish_ms': publication_ms,
                    'source_to_memory_ms': memory_ages[-1] if paced else None,
                    'source_to_publish_ms': publication_age_ms,
                    'localization': result['pose']['localization'], 'odometry': result['pose']['odometry'],
                    'timings': result['timings'], 'delta': result['delta']}
                log.write(json.dumps(result_log, ensure_ascii=False)+'\n')
                timeline.write(json.dumps(dict(frame_id=index, timestamp=float(times[index]),
                    camera_position=position,
                    camera=camera_context(result, k, rgb.shape[1], config.get('map_axes', [0,2])),
                    latest_frame=result['latest_frame'], localization=result['pose']['localization']),
                    ensure_ascii=False)+'\n')
                if published:
                    log.flush()
                    timeline.flush()
                index += 1
        if semantic_bridge is not None:
            base_status['status'] = 'draining'
            base_status['semantics'] = {**semantic_bridge.status(), 'draining':True}
            atomic_json(status_file, base_status)
            # Caption inference has its own bounded closing phase. It must not
            # be hidden in the input throughput or wait indefinitely on stop.
            drain_started = time.perf_counter()
            grace = min(5., config.get('semantic_drain_timeout_s', 15.)) if stopping.is_set() else config.get('semantic_drain_timeout_s', 15.)
            updates = semantic_stream.drain(timeout=grace)
            available = max(float(times[0])+last_offset, float(times[0])+time.perf_counter()-stream_start)
            semantic_bridge.apply(updates, available)
            base_status['semantic_drain_s'] = time.perf_counter()-drain_started
            semantic_stream.close(timeout=2.)
            semantic_bridge.apply(semantic_stream.poll(),
                max(float(times[0])+last_offset, float(times[0])+time.perf_counter()-stream_start))
            semantic_stream = None
        # A stop can arrive between the periodic publications. Read the actual
        # committed database and the last completed frame, never the old UI
        # projection. This also correctly handles a stop before the first frame.
        final_snapshot_started = time.perf_counter()
        snapshot = refresh_snapshot()
        base_status['final_snapshot_ms'] = (time.perf_counter()-final_snapshot_started)*1000
        update_current_state(snapshot)
        base_status.update(status='stopped' if stopping.is_set() else 'completed', running=False,
                           wall_s=time.perf_counter()-stream_start)
        atomic_json(status_file, base_status)
        # Capture the publication containing the last committed frame as well.
        # A final receipt persists these measured values; its own write is not
        # recursively presented as a measured publication.
        final_published = time.perf_counter()
        base_status['final_publication_ms'] = (final_published-final_snapshot_started)*1000
        publication_times.append(base_status['final_publication_ms'])
        publication_frame_id = metric_frame_id
        if paced and last_result is not None:
            publication_ages.append(max(0., (final_published-stream_start-last_offset)*1000))
        update_metrics()
        base_status.update(wall_s=final_published-stream_start,
                           fps=len(latencies)/max(final_published-stream_start, .001))
        atomic_json(status_file, base_status)
    except Exception as error:
        base_status.update(status='error', running=False, error=str(error))
        atomic_json(status_file, base_status)
        raise
    finally:
        if semantic_stream is not None:
            semantic_stream.close(timeout=2.)
        if executor is not None:
            executor.shutdown(wait=True)
        if localizer is not None:
            localizer.close()
        if memory is not None:
            memory.close()


class RawStreamManager:
    """Own one raw-source validation worker and retain each replay branch.

    The PID and exact command are checked after a server restart. Starting a
    completed recording creates a new validation branch seeded from the first
    session; old branch databases remain on disk. It never presents that action
    as continuing the old live memory.
    """
    def __init__(self, folder):
        self.folder = (Path(folder)/'raw-stream').resolve()
        self.config_path = self.folder/'config.json'
        self.process = None
        self.run_dir = None
        self.log = None
        self.lock = threading.RLock()
        self.source_duration = None
        self._current_record()

    def _current_record(self):
        checkpoint = self.folder/'current.json'
        if not checkpoint.exists():
            self.run_dir = None
            return {}
        record = json.loads(checkpoint.read_text())
        run_name = record.get('run_id', '')
        if (not isinstance(run_name, str) or not run_name.startswith('run-')
                or Path(run_name).name != run_name or run_name in {'.', '..'}):
            self.run_dir = None
            return {}
        self.run_dir = self.folder/run_name
        return record

    @staticmethod
    def _process_start_ticks(pid):
        try:
            # /proc stat's command name may itself contain spaces or parentheses.
            tail = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
            return tail[19]  # Field 22: start time since boot.
        except (OSError, IndexError):
            return None

    def _verified_pid(self, record=None):
        record = self._current_record() if record is None else record
        pid = record.get('worker_pid')
        if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1 or self.run_dir is None:
            return None
        try:
            command = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
            command = [part.decode() for part in command if part]
        except (OSError, UnicodeError):
            return None
        expected = ['-m', 'park_memory.raw_stream', '--config', str(self.config_path), '--run', str(self.run_dir)]
        actual = command[1:]
        if actual not in (expected, expected+['--unpaced']):
            return None
        started = record.get('worker_start_ticks')
        if started is not None and str(started) != self._process_start_ticks(pid):
            return None
        return pid

    def status(self):
        with self.lock:
            record = self._current_record()
            pid = self._verified_pid(record)
            result = {'status': 'idle', 'running': False, 'configured': self.config_path.exists(),
                      'branch_purpose': 'causal_validation_replay',
                      'restart_behavior': 'new_validation_branch_previous_results_retained',
                      'worker_pid': pid}
            if self.config_path.exists():
                result['configured_semantic_model'] = json.loads(self.config_path.read_text()).get('semantic_model', 'grounding_dino')
            if self.run_dir and (self.run_dir/'status.json').exists():
                result.update(json.loads((self.run_dir/'status.json').read_text()))
                if result.get('running') and pid is None:
                    result.update(status='stopped', running=False)
                result['worker_pid'] = pid
            elif (self.folder/'baseline.json').exists():
                result['state'] = json.loads((self.folder/'baseline.json').read_text())
            # Presentation flags include all changes in this run, not just the
            # last 30 events. This read-only projection never changes identity.
            run_session = str(result.get('source_session', ''))+'-'+str(result.get('run_id', ''))
            database = self.run_dir/'live.sqlite3' if self.run_dir else None
            native = result.get('semantic_model') == 'daaam_native_dam'
            changes = {}
            semantic_sources = {}
            if database and database.exists():
                from contextlib import closing
                from .replay_changes import is_change
                with closing(sqlite3.connect(database.resolve().as_uri()+'?mode=ro', uri=True)) as db:
                    if native:
                        for eid, source in db.execute("""SELECT entity_id,json_object(
                            'bbox',json_extract(data,'$.semantic_evidence.bbox'),
                            'mask_area',json_extract(data,'$.semantic_evidence.mask_area'),
                            'image_width',json_extract(data,'$.semantic_evidence.image_width'),
                            'image_height',json_extract(data,'$.semantic_evidence.image_height'))
                            FROM online_entities
                            WHERE json_extract(data,'$.semantic_evidence.mask_area') IS NOT NULL"""):
                            semantic_sources[eid] = json.loads(source)
                    for (blob,) in db.execute("SELECT data FROM online_events WHERE json_extract(data,'$.session_id')=?", (run_session,)):
                        event = json.loads(blob)
                        if (is_recordworthy_change(event) if native else is_change(event, run_session)):
                            changes.setdefault(event.get('entity_id'), []).append(event)
            for entity in result.get('state', {}).get('entities', []):
                if entity['entity_id'] in semantic_sources:
                    entity['semantic_source_evidence'] = semantic_sources[entity['entity_id']]
                entity['observed_this_run'] = entity.get('last_session_id') == run_session
                entity['change_events'] = [event for event in changes.get(entity['entity_id'], [])
                                           if not native or is_recordworthy_change(event, entity)]
                entity['has_change'] = bool(entity['change_events'])
            if native:
                apply_inspection_view(result)
            if self.source_duration is None and self.config_path.exists():
                config = json.loads(self.config_path.read_text())
                source = Path(config.get('query_dataset', ''))/'timestamps.json'
                if source.exists():
                    times = json.loads(source.read_text())
                    self.source_duration = times[-1]-times[0] if times else 0.
            if 'source_duration_s' not in result and self.source_duration is not None:
                result['source_duration_s'] = self.source_duration
            return result

    def start(self, *, paced=True):
        import fcntl
        with self.lock:
            self.folder.mkdir(parents=True, exist_ok=True)
            # This lock also covers independent managers in a restarted server.
            # Only the verified durable PID can suppress or receive a stop.
            with (self.folder/'manager.lock').open('a') as gate:
                fcntl.flock(gate, fcntl.LOCK_EX)
                record = self._current_record()
                if self._verified_pid(record) is not None:
                    return self.status()
                if not self.config_path.exists():
                    raise ValueError('raw RGB-D source and historical landmarks have not been configured')
                config = json.loads(self.config_path.read_text())
                self.run_dir = self.folder/('run-'+time.strftime('%Y%m%d-%H%M%S')+'-'+uuid.uuid4().hex[:6])
                self.run_dir.mkdir(parents=True)
                record = {'run_id': self.run_dir.name, 'branch_purpose': 'causal_validation_replay'}
                atomic_json(self.folder/'current.json', record)
                atomic_json(self.run_dir/'status.json', {'status': 'starting', 'running': True})
                if self.log:
                    self.log.close()
                self.log = (self.run_dir/'worker.log').open('w')
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=config.get('cuda_visible_devices', '4,5'),
                           HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1')
                try:
                    command = [sys.executable, '-m', 'park_memory.raw_stream', '--config',
                        str(self.config_path), '--run', str(self.run_dir)]
                    if not paced:
                        command.append('--unpaced')
                    self.process = subprocess.Popen(command, env=env, stdout=self.log, stderr=subprocess.STDOUT,
                        start_new_session=True)
                    record.update(worker_pid=self.process.pid,
                                  worker_start_ticks=self._process_start_ticks(self.process.pid))
                    atomic_json(self.folder/'current.json', record)
                except Exception as error:
                    atomic_json(self.run_dir/'status.json', {'status': 'error', 'running': False, 'error': str(error)})
                    self.log.close(); self.log = None
                    raise
                return self.status()

    def stop(self):
        import fcntl
        with self.lock:
            if not self.folder.exists():
                return {'status': 'stopped', 'running': False}
            with (self.folder/'manager.lock').open('a') as gate:
                fcntl.flock(gate, fcntl.LOCK_EX)
                pid = self._verified_pid(self._current_record())
                if pid is not None:
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pid = None
                return {'status': 'stopping' if pid else 'stopped', 'running': pid is not None}

    def resource(self, key):
        if len(key) == 64 and all(c in '0123456789abcdef' for c in key):
            path = self.folder/'evidence'/(key+'.jpg')
            if path.is_file() and path.resolve().parent == (self.folder/'evidence').resolve():
                return path
        return None

    def history(self, entity_id):
        from contextlib import closing
        with self.lock:
            self._current_record()
            path = self.run_dir/'live.sqlite3' if self.run_dir else self.folder/'baseline.sqlite3'
            if not path.exists():
                path = self.folder/'baseline.sqlite3'
            if not path.exists():
                raise KeyError(entity_id)
            # A history request must not initialize schema, switch journal mode,
            # update settings, or contend with the frame writer as another writer.
            with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True)) as database:
                database.row_factory = sqlite3.Row
                database.execute('BEGIN')
                requested = str(entity_id)
                link = database.execute('SELECT entity_id FROM online_aliases WHERE alias_id=?', (requested,)).fetchone()
                canonical = link[0] if link else requested
                row = database.execute('SELECT data FROM online_entities WHERE entity_id=?', (canonical,)).fetchone()
                if row is None:
                    raise KeyError(entity_id)
                entity = json.loads(row[0])
                aliases = [dict(row) for row in database.execute(
                    'SELECT * FROM online_aliases WHERE entity_id=? ORDER BY linked_at,alias_id', (canonical,))]
                identifiers = [canonical]+[row['alias_id'] for row in aliases]
                placeholders = ','.join('?' for _ in identifiers)
                observations = [{'observation_id': row['observation_id'], **json.loads(row['data']),
                                 'association': json.loads(row['association'])} for row in database.execute(
                    f'SELECT * FROM online_observations WHERE entity_id IN ({placeholders}) ORDER BY timestamp,observation_id', identifiers)]
                events = [json.loads(row[0]) for row in database.execute(
                    f'SELECT data FROM online_events WHERE entity_id IN ({placeholders}) ORDER BY timestamp,event_id', identifiers)]
                semantics = [json.loads(row[0]) for row in database.execute(
                    f'SELECT data FROM online_semantic_revisions WHERE entity_id IN ({placeholders}) ORDER BY available_at,revision_id', identifiers)]
            frames = []
            for observation in observations:
                frame = frame_evidence(observation, canonical)
                evidence = observation.get('evidence', {})
                if frame and self.resource(evidence.get('sha256', '')) is not None:
                    frame.update(session_id=observation.get('session_id'), archive=True,
                        available_at=evidence.get('available_at', observation.get('timestamp')),
                        same_replay_session=False, offset_s=None, entity_id=canonical,
                        observation_id=observation['observation_id'])
                    for annotation in frame['boxes']+frame['points']:
                        annotation.update(identity_confirmed=False,
                            status=observation.get('association', {}).get('status', 'unresolved'))
                    frames.append(frame)
                else:
                    frame = None
                observation.update(present(observation), overlay_frame=frame)
            for revision in semantics:
                evidence = revision.get('evidence', {})
                frame = frame_evidence(dict(revision, attributes={'semantic_status':'dam_description_unverified'}), canonical)
                if frame and self.resource(evidence.get('sha256', '')) is not None:
                    frame.update(archive=True, entity_id=canonical, revision_id=revision.get('revision_id'),
                        session_id=revision.get('session_id'), available_at=revision.get('available_at'),
                        observed_at=revision.get('observed_at'))
                else:
                    frame = None
                revision['overlay_frame'] = frame
            return {'entity': present(entity), 'observations': observations, 'states': observations,
                    'events': events, 'aliases': aliases, 'semantic_revisions': semantics,
                    'requested_entity_id': requested, 'evidence_frames': frames,
                    'first_evidence_frame': frames[0] if frames else None,
                    'latest_evidence_frame': frames[-1] if frames else None}

    def close(self):
        self.stop()
        if self.log:
            self.log.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--unpaced', action='store_true')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    run_worker(args.config, args.run, paced=not args.unpaced, limit=args.limit)
