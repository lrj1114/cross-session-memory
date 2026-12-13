"""Causal, bounded adapter for DAAAM's native frame selection and DAM grounding.

Only frames passed to ``submit`` can be selected.  CUDA and the DAAAM model are
loaded in a spawned process; a slow caption never blocks RGB-D ingestion.  A
caption is tied to its selected track, image, box and sensor timestamp, rather
than to whichever frame happens to be on screen when it finishes.
"""
from __future__ import annotations

from collections import Counter, deque
import logging
import math
import multiprocessing as mp
import os
from pathlib import Path
import queue
import sys
import threading
import time
import uuid

import numpy as np


DEFAULT_MODEL = '/home/jialianzheng/DAAAM/checkpoints/dam/DAM-3B'
DEFAULT_DAAAM_SOURCE = '/home/jialianzheng/DAAAM/src'


def _defaults(config):
    values = dict(model_path=DEFAULT_MODEL, daaam_source=DEFAULT_DAAAM_SOURCE,
                min_observations=8, history_frames=24, history_bytes=96*1024*1024,
                selection_interval=12, max_masks_per_batch=4,
                max_tracks_per_frame=64, input_queue_size=4,
                max_pending_batches=2, max_new_tokens=128,
                min_mask_region_area=75, selection_mode='native_mip',
                max_attempts=2)
    values.update(config or {})
    return values


class NativeFrameSelector:
    """Call the existing DAAAM selector, mapping local indices to source frames."""
    def __init__(self, config):
        source = config['daaam_source']
        if source not in sys.path:
            sys.path.insert(0, source)
        from daaam.assignment.workers.min_frames_max_size import MinFramesMaxSizeAssignmentWorker
        from daaam.tracking.models import SimplifiedTrack
        self.track_class = SimplifiedTrack
        # The selection methods are pure with respect to the worker's queues.
        # Do not create or start a second multiprocessing WorkerProcess.
        self.worker = MinFramesMaxSizeAssignmentWorker.__new__(MinFramesMaxSizeAssignmentWorker)
        self.worker.config = dict(min_obs_per_track=config['min_observations'],
                                  N_masks_per_batch=config['max_masks_per_batch'],
                                  min_mask_region_area=config['min_mask_region_area'],
                                  min_frame_margin_slack=1,
                                  position_score_weight=.5, size_score_weight=.5)
        self.worker.min_obs_per_track = config['min_observations']
        self.worker.N_masks_per_batch = config['max_masks_per_batch']
        self.worker.worker_logger = logging.getLogger('park_memory.native_selection')
        self.mode = config['selection_mode']
        self.minimum = config['min_observations']

    def select(self, history, prompted):
        counts = Counter(t['track_id'] for frame in history for t in frame['tracks']
                         if t.get('depth_valid', True) and t['track_id'] not in prompted)
        if not any(count >= self.minimum for count in counts.values()):
            return []
        ids = sorted({t['track_id'] for frame in history for t in frame['tracks']})
        indices = {tid: index for index, tid in enumerate(ids)}
        tracks = [[self.track_class(id=indices[t['track_id']],
                                     bbox=np.asarray(t['bbox']),
                                     depth_valid=t.get('depth_valid', True),
                                     region_area=t['region_area'])
                   for t in frame['tracks']] for frame in history]
        args = (tracks, {}, history[-1]['rgb'].shape[:2], {},
                {indices[tid] for tid in prompted if tid in indices}, 0)
        if self.mode == 'native_greedy':
            result = self.worker.select_prompt_images_greedy(*args)
            groups = result[0] if result else []
        else:
            groups = self.worker.select_prompt_images(*args) or []
        return [dict(frame_id=history[g.global_frame_id]['frame_id'],
                     track_ids=[ids[tid] for tid in g.track_ids]) for g in groups]


def _local_dam(config):
    model_path = Path(config['model_path'])
    if not model_path.is_dir():
        raise FileNotFoundError(f'Local DAM checkpoint missing: {model_path}')
    source = config['daaam_source']
    if source not in sys.path:
        sys.path.insert(0, source)
    import torch
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if str(config['device']).startswith('cuda'):
        torch.cuda.set_device(config['device'])
    from daaam.query_manager.dam import DAMAgentPanoptic
    return DAMAgentPanoptic(model_path=str(model_path), conv_mode='v1',
                            prompt_mode='focal_prompt', device=config['device'],
                            device_map={'': config['device']})


def _decode_mask(track):
    return np.unpackbits(track['mask_bits'], count=int(np.prod(track['mask_shape']))).reshape(track['mask_shape']).astype(bool)


def _ground_batch(model, job, config):
    from PIL import Image
    start = time.monotonic()
    frame, tracks = job['frame'], job['tracks']
    masks = [Image.fromarray(_decode_mask(t).astype(np.uint8)*255, mode='L') for t in tracks]
    descriptions = model.query_multi_image_multi_mask(
        image_mask_pairs=[(Image.fromarray(frame['rgb'], mode='RGB'), masks)],
        query='Describe what you see in this region.',
        batch_size=config['max_masks_per_batch'], auto_batch=True,
        temperature=.2, top_p=.9, max_new_tokens=config['max_new_tokens'])
    if not isinstance(descriptions, (list, tuple)) or len(descriptions) != 1:
        raise ValueError('DAM returned an invalid image result count')
    descriptions = descriptions[0]
    if not isinstance(descriptions, (list, tuple)) or len(descriptions) != len(tracks):
        raise ValueError('DAM returned a different description count than submitted masks')
    source_path = None
    if config.get('output_dir'):
        folder = Path(config['output_dir'])
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"source-{frame['frame_id']:08d}-{job['request_id']}.png"
        Image.fromarray(frame['rgb'], mode='RGB').save(path)
        source_path = str(path)
    updates = []
    for track, description in zip(tracks, descriptions):
        if not isinstance(description, str) or not description.strip():
            continue
        update = dict(track_id=track['track_id'], description=description.strip(),
                      category='other', frame_id=frame['frame_id'],
                      observed_at=frame['timestamp'], timestamp=frame['timestamp'],
                      bbox=list(track['bbox']), source_bbox=list(track['bbox']),
                      metadata=dict(semantic_source='daaam_native_dam',
                                    model_path=config['model_path'],
                                    selection_method=config['selection_mode'],
                                    request_id=job['request_id'],
                                    selected_at_frame_id=job['selected_at_frame_id'],
                                    source_frame_id=frame['frame_id'],
                                    source_observed_at=frame['timestamp'],
                                    description_generated_at=time.time(),
                                    grounding_latency_s=time.monotonic()-start,
                                    mask_area=track['region_area'],
                                    verified=False))
        if source_path:
            update['source_rgb_path'] = source_path
        else:
            update['source_rgb'] = frame['rgb']
        updates.append(update)
    return updates


def _semantic_worker(inputs, outputs, stop, config, model_factory, selector_factory):
    """Spawn entry point. The model thread lets frame reception continue during DAM."""
    if config.get('cuda_visible_devices') is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(config['cuda_visible_devices'])
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    stats = dict(ready=False, model_ready=False, accepted=0, selected=0,
                 completed=0, failed=0, pending=0, history_frames=0,
                 history_bytes=0, error='')
    jobs = queue.Queue(maxsize=int(config['max_pending_batches']))
    results = queue.Queue()

    def emit(kind, **values):
        while not stop.is_set():
            try:
                outputs.put(dict(kind=kind, **values), timeout=.1)
                return
            except queue.Full:
                continue

    def ground():
        try:
            model = (model_factory or _local_dam)(config)
            results.put(dict(kind='model_ready'))
        except Exception as exc:
            results.put(dict(kind='model_error', error=f'{type(exc).__name__}: {exc}'))
            return
        while not stop.is_set():
            try:
                job = jobs.get(timeout=.1)
            except queue.Empty:
                continue
            if job is None:
                return
            try:
                updates = _ground_batch(model, job, config)
                results.put(dict(kind='batch', job=job, updates=updates))
            except Exception as exc:
                results.put(dict(kind='batch', job=job, updates=[],
                                 error=f'{type(exc).__name__}: {exc}'))

    try:
        selector = (selector_factory or NativeFrameSelector)(config)
    except Exception as exc:
        stats['error'] = f'{type(exc).__name__}: {exc}'
        emit('status', stats=stats)
        return
    threading.Thread(target=ground, name='DAM-inference', daemon=True).start()
    stats['ready'] = True
    history, labelled, pending, attempts = deque(), set(), set(), Counter()
    history_bytes = 0
    last_selection = 0
    draining = False
    emit('status', stats=dict(stats))
    while not stop.is_set():
        while True:
            try:
                result = results.get_nowait()
            except queue.Empty:
                break
            if result['kind'] == 'model_ready':
                stats['model_ready'] = True
            elif result['kind'] == 'model_error':
                stats['error'] = result['error']
                stats['failed'] += 1
                emit('status', stats=dict(stats))
                return
            else:
                job = result['job']
                ids = {t['track_id'] for t in job['tracks']}
                pending.difference_update(ids)
                completed = {u['track_id'] for u in result['updates']}
                labelled.update(completed)
                stats['completed'] += len(completed)
                stats['failed'] += len(ids-completed)
                stats['error'] = result.get('error', '')
                stats['pending'] = len(pending)
                if result['updates']:
                    emit('updates', updates=result['updates'], stats=dict(stats))
            stats['pending'] = len(pending)
            emit('status', stats=dict(stats))
        frame = None
        try:
            frame = inputs.get(timeout=.03)
        except queue.Empty:
            pass
        if frame is not None:
            if frame.get('drain'):
                draining = True
            else:
                history.append(frame)
                frame_bytes = frame['rgb'].nbytes + sum(t['mask_bits'].nbytes for t in frame['tracks'])
                frame['_bytes'] = frame_bytes
                history_bytes += frame_bytes
                while len(history) > int(config['history_frames']) or history_bytes > int(config['history_bytes']):
                    history_bytes -= history.popleft()['_bytes']
                stats['accepted'] += 1
                stats['history_frames'] = len(history)
                stats['history_bytes'] = history_bytes
        if history and (draining or stats['accepted']-last_selection >= int(config['selection_interval'])) and not jobs.full():
            last_selection = stats['accepted']
            blocked = labelled | pending | {tid for tid, count in attempts.items()
                                           if count >= int(config['max_attempts'])}
            try:
                groups = selector.select(list(history), blocked)
                frames = {item['frame_id']: item for item in history}
                for group in groups or []:
                    source = frames.get(group['frame_id'])
                    if source is None:
                        continue
                    tracks = [t for t in source['tracks'] if t['track_id'] in group['track_ids']
                              and t['track_id'] not in blocked]
                    for start in range(0, len(tracks), int(config['max_masks_per_batch'])):
                        batch = tracks[start:start+int(config['max_masks_per_batch'])]
                        job = dict(frame=source, tracks=batch, request_id=uuid.uuid4().hex,
                                   selected_at_frame_id=history[-1]['frame_id'])
                        try:
                            jobs.put_nowait(job)
                        except queue.Full:
                            break
                        for track in batch:
                            pending.add(track['track_id'])
                            blocked.add(track['track_id'])
                            attempts[track['track_id']] += 1
                        stats['selected'] += len(batch)
                stats['error'] = ''
            except Exception as exc:
                stats['error'] = f'Selection {type(exc).__name__}: {exc}'
            stats['pending'] = len(pending)
            emit('status', stats=dict(stats))
            if draining and not pending:
                emit('drained', stats=dict(stats))
                draining = False
        elif draining and not history:
            emit('drained', stats=dict(stats))
            draining = False


class NativeSemanticStream:
    """Nonblocking native DAAAM captions for a single ordered sensor stream.

    ``submit`` returns whether the bounded input queue accepted that frame.
    ``poll`` returns completed descriptions only; errors are available in stats.
    Model/selector factories are injectable, top-level callables for CPU fixtures.
    """
    def __init__(self, config=None, *, device='cuda:1', output_dir=None,
                 model_factory=None, selector_factory=None):
        self.config = _defaults(config)
        self.config.setdefault('device', device)
        if output_dir is not None:
            self.config['output_dir'] = str(output_dir)
        for name in ('min_observations', 'history_frames', 'history_bytes',
                     'selection_interval', 'max_masks_per_batch',
                     'max_tracks_per_frame', 'input_queue_size',
                     'max_pending_batches', 'max_new_tokens', 'max_attempts'):
            if int(self.config[name]) <= 0:
                raise ValueError(f'{name} must be positive')
        if self.config['selection_mode'] not in ('native_mip', 'native_greedy'):
            raise ValueError('selection_mode must be native_mip or native_greedy')
        ctx = mp.get_context('spawn')
        self._inputs = ctx.Queue(maxsize=int(self.config['input_queue_size']))
        self._outputs = ctx.Queue(maxsize=32)
        self._stop = ctx.Event()
        self._process = ctx.Process(target=_semantic_worker,
                                    args=(self._inputs, self._outputs, self._stop,
                                          self.config, model_factory, selector_factory),
                                    name='DAAAM-native-semantics', daemon=True)
        self._stats = dict(submitted=0, dropped=0, ready=False, model_ready=False,
                           accepted=0, selected=0, completed=0, failed=0,
                           pending=0, cancelled=0, unfinished=0, error='')
        self._last_timestamp = -math.inf
        self._last_frame_id = -1
        self._closed = False
        self._closing = False
        self._drained = False
        self._buffered_updates = []
        self._process.start()

    @property
    def stats(self):
        return dict(self._stats, alive=self._process.is_alive(),
                    pid=self._process.pid, closed=self._closed)

    def status(self):
        return self.stats

    def submit(self, rgb, tracks, frame_id, timestamp):
        if self._closed:
            raise RuntimeError('NativeSemanticStream is closed')
        rgb = np.asarray(rgb)
        frame_id, timestamp = int(frame_id), float(timestamp)
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError('rgb must be an H×W×3 uint8 array')
        if not math.isfinite(timestamp) or timestamp < self._last_timestamp or frame_id <= self._last_frame_id:
            raise ValueError('frame IDs must increase and sensor timestamps must be finite and ordered')
        prepared, seen = [], set()
        for track in list(tracks)[:int(self.config['max_tracks_per_frame'])]:
            tid = str(track['track_id'])
            if tid in seen:
                raise ValueError(f'duplicate track ID in frame: {tid}')
            seen.add(tid)
            if 'mask' in track:
                mask = np.asarray(track['mask'], dtype=bool)
            else:
                shape = tuple(track['mask_shape'])
                mask = np.unpackbits(np.asarray(track['mask_bits'], dtype=np.uint8),
                                     count=int(np.prod(shape))).reshape(shape).astype(bool)
            if mask.shape != rgb.shape[:2]:
                raise ValueError('track mask shape must match the source RGB frame')
            area = int(mask.sum())
            if not area:
                continue
            box = np.asarray(track['bbox'], dtype=float)
            if (box.shape != (4,) or not np.isfinite(box).all() or
                    box[0] < 0 or box[1] < 0 or box[2] > rgb.shape[1] or box[3] > rgb.shape[0] or
                    box[2] <= box[0] or box[3] <= box[1]):
                raise ValueError('track bbox must be a finite xyxy box inside the source image')
            prepared.append(dict(track_id=tid, bbox=box.tolist(),
                                 mask_bits=np.packbits(mask), mask_shape=mask.shape,
                                 region_area=area, depth_valid=bool(track.get('depth_valid', True))))
        self._last_timestamp, self._last_frame_id = timestamp, frame_id
        self._stats['submitted'] += 1
        self._drained = False
        packet = dict(rgb=rgb.copy(), tracks=prepared, frame_id=frame_id, timestamp=timestamp)
        try:
            self._inputs.put_nowait(packet)
            return True
        except queue.Full:
            self._stats['dropped'] += 1
            return False

    def poll(self):
        updates, self._buffered_updates = self._buffered_updates, []
        if self._closed:
            return updates
        while True:
            try:
                item = self._outputs.get_nowait()
            except queue.Empty:
                break
            if item['kind'] == 'updates':
                updates.extend(item['updates'])
                self._stats.update(item.get('stats', {}))
            else:
                if item['kind'] == 'drained':
                    self._drained = True
                self._stats.update(item.get('stats', {}))
        if not self._closing and not self._process.is_alive() and not self._stats['error']:
            self._stats['error'] = f'Native semantic worker exited ({self._process.exitcode})'
        return updates

    def drain(self, timeout=5.):
        """Finish accepted eligible observations until deadline; never wait forever."""
        deadline = time.monotonic()+max(0., float(timeout))
        updates, sent = [], False
        self._drained = False
        while time.monotonic() < deadline and self._process.is_alive():
            updates.extend(self.poll())
            if not sent:
                try:
                    self._inputs.put_nowait(dict(drain=True))
                    sent = True
                except queue.Full:
                    pass
            if sent and self._drained:
                break
            time.sleep(.01)
        updates.extend(self.poll())
        return updates

    def close(self, timeout=2.):
        """Stop within the supplied grace period, terminating a hung model if needed."""
        if self._closed:
            return
        buffered = self.poll()
        self._buffered_updates.extend(buffered)
        self._closing = True
        self._stop.set()
        self._process.join(max(0., float(timeout)))
        if self._process.is_alive():
            self._process.terminate()
            self._process.join(.5)
        # Keep completions already delivered to the output pipe available to a
        # caller's final poll. Never silently turn a completed result into a
        # cancelled one merely because close followed a drain deadline.
        buffered = self.poll()
        self._buffered_updates.extend(buffered)
        unfinished = int(self._stats.get('pending', 0))
        self._stats.update(cancelled=self._stats.get('cancelled', 0)+unfinished,
                           unfinished=unfinished, pending=0, ready=False,
                           model_ready=False, stopped=True)
        self._closed = True
        for resource in (self._inputs, self._outputs):
            resource.cancel_join_thread()
            resource.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
