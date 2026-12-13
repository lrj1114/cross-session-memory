"""Persistent frame ingestion and a clock-driven replay of recorded DAAAM evidence.

Replay is an isolated writable branch of the historical database. Advancing the
video actually calls OnlineMemory.ingest; rewinding only resets that branch.
Live ingestion uses another database and is never affected by replay controls.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, OrderedDict
from http.server import ThreadingHTTPServer
from .online_proxy import ForwardedRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote
import hashlib
import gzip
import json
import math
import mimetypes
import os
import sqlite3
import threading
import time

from .online import OnlineMemory, _id
from .entity_labels import presentation_fields, classify_safety
from .online_overlay import OverlayIndex


def _accepts_gzip(value):
    """Respect an explicit gzip exclusion even when a wildcard is allowed."""
    qualities = {}
    for item in (value or '').split(','):
        parts = [part.strip() for part in item.split(';')]
        coding = parts[0].lower()
        quality = 1.0
        for parameter in parts[1:]:
            name, _, raw = parameter.partition('=')
            if name.strip().lower() == 'q':
                try:
                    quality = float(raw.strip())
                except ValueError:
                    quality = 0.0
                if not math.isfinite(quality) or not 0 <= quality <= 1:
                    quality = 0.0
        # Duplicate exclusions are handled conservatively rather than allowing
        # a later duplicate to override an explicit q=0.
        qualities[coding] = min(quality, qualities.get(coding, quality))
    return qualities.get('gzip', qualities.get('*', 0)) > 0


def _send_json(handler, data, status=200):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode()
    encoding = None
    if len(raw) >= 1024 and _accepts_gzip(handler.headers.get('Accept-Encoding')):
        compressed = gzip.compress(raw, compresslevel=1, mtime=0)
        if len(compressed) < len(raw):
            raw, encoding = compressed, 'gzip'
    handler.send_response(status)
    handler.send_header('Content-Type', 'application/json; charset=utf-8')
    handler.send_header('Content-Length', str(len(raw)))
    handler.send_header('Cache-Control', 'no-store')
    handler.send_header('Vary', 'Accept-Encoding')
    if encoding:
        handler.send_header('Content-Encoding', encoding)
    handler.end_headers()
    if handler.command != 'HEAD':
        handler.wfile.write(raw)


def read_packets(path):
    with Path(path).open() as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def backup_database(source, destination):
    source = sqlite3.connect(Path(source).resolve().as_uri() + '?mode=ro', uri=True)
    destination = sqlite3.connect(destination)
    try:
        source.backup(destination)
    finally:
        source.close()
        destination.close()


def build_baseline(folder):
    """Bootstrap once, chronologically, with precisely the production ingest API."""
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text())
    if not manifest.get('prepared', True):
        raise ValueError('replay inputs are still being prepared')
    path = folder / 'baseline.sqlite3'
    source = folder / manifest.get('seed_file', 'seed.ndjson')
    fingerprint = hashlib.sha256(source.read_bytes()).hexdigest()
    stamp = folder / 'baseline-build.json'
    if path.exists():
        if not stamp.exists() or json.loads(stamp.read_text())['seed_sha256'] != fingerprint:
            raise ValueError('baseline input changed; prepare a new output directory')
        return json.loads(stamp.read_text())
    temporary = folder / 'baseline-building.sqlite3'
    if temporary.exists():
        raise ValueError('unfinished bootstrap exists; inspect baseline-building.sqlite3 before retrying')
    start = time.perf_counter()
    frames = 0
    actions = Counter()
    with OnlineMemory(temporary, coordinate_frame=manifest.get('coordinate_frame', 'world')) as memory:
        for packet in read_packets(source):
            result = memory.ingest(packet)
            frames += 1
            actions.update({key: len(result.get(key, [])) for key in
                            ('created_entity_ids', 'reused_entity_ids', 'quarantined_entity_ids')})
        snapshot = memory.snapshot()
    temporary.replace(path)
    result = dict(seed_sha256=fingerprint, frames=frames, counts=snapshot['counts'],
                  actions=dict(actions), elapsed_s=round(time.perf_counter()-start, 3))
    stamp.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    return result


class ReplayController:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.manifest = json.loads((self.folder / 'manifest.json').read_text())
        if self.manifest.get('prepared') is False:
            raise ValueError('replay inputs are still being prepared')
        self.baseline = build_baseline(self.folder)
        self.packets = list(read_packets(self.folder / self.manifest.get('replay_file', 'replay.ndjson')))
        first = self.manifest.get('start_timestamp', self.packets[0]['timestamp'] if self.packets else 0)
        self.overlay = OverlayIndex(self.folder, start_timestamp=first)
        self.times = [float(p.get('replay_time', p['timestamp'] - first)) for p in self.packets]
        if any(b < a for a, b in zip(self.times, self.times[1:])):
            raise ValueError('replay packets must be chronological')
        self.duration = float(self.manifest.get('duration', self.manifest.get('duration_s', max(self.times, default=0))))
        self.lock = threading.RLock()
        self.memory = None
        self.live_memory = None
        self.active = self.folder / 'replay.sqlite3'
        self.checkpoint = self.folder / 'replay-cursor.json'
        self.index, self.time, self.last_delta = 0, 0., {}
        self.created, self.reused, self.quarantined = set(), set(), set()
        self.mission = 'safety'
        self.mission_runs = [{'index': 0, 'mission': self.mission}]
        self.mission_stats = Counter(received=0, processed=0, deferred=0, safety_priority=0)
        self.pending_reason_by_id = {}
        self.latest_observed_packet, self.latest_observed_delta = None, {}
        self.last_timings = {}
        self._label_cache = {}
        self.trajectory = []
        self.evidence = {}
        self._evidence_prefix = {}
        self._observation_tracks = {}
        self._index_evidence()
        with OnlineMemory(self.folder / 'baseline.sqlite3', coordinate_frame=self.manifest.get('coordinate_frame', 'world')) as base:
            self.baseline_ids = {e['entity_id'] for e in base.snapshot(map_limit=0, event_limit=0)['entities']}
            self.baseline_frames = {(r[0], r[1]): r[2] for r in base.db.execute('SELECT session_id,frame_id,packet_hash FROM online_frames')}
        if self.active.exists() and self.checkpoint.exists():
            cursor = json.loads(self.checkpoint.read_text())
            # Old cursors processed every observation. Never silently reinterpret
            # a user's existing history as the new safety mission.
            self.mission = cursor.get('mission', 'all')
            self.mission_runs = cursor.get('mission_runs', [{'index': 0, 'mission': 'all'}])
            if self.mission not in {'all', 'safety'} or any(r.get('mission') not in {'all', 'safety'} for r in self.mission_runs):
                raise ValueError('invalid durable replay mission')
            index, at = int(cursor['index']), float(cursor['time'])
            if not 0 <= index <= len(self.packets) or not math.isfinite(at) or not 0 <= at <= self.duration:
                raise ValueError('invalid durable replay cursor')
            self.memory = OnlineMemory(self.active, coordinate_frame=self.manifest.get('coordinate_frame', 'world'))
            if self._branch_matches_cursor(index):
                self.index, self.time = index, at
                self.created = set(cursor.get('created', []))
                self.reused = set(cursor.get('reused', []))
                self.quarantined = set(cursor.get('quarantined', []))
                # Older cursor files may predate alias cleanup. Derive this
                # list from durable entity status before returning any state.
                self.quarantined.intersection_update(e['entity_id'] for e in self.memory.snapshot(
                    entity_ids=self.quarantined, map_limit=0, event_limit=0)['entities'] if e['identity_status'] == 'quarantined')
                self.trajectory = [p['camera_position'] for p in self.packets[:self.index] if p.get('camera_position')]
                for packet in self.packets[:self.index]:
                    row = self.memory.db.execute('SELECT delta FROM online_frames WHERE session_id=? AND frame_id=?',
                        (str(packet['session_id']), str(packet['frame_id']))).fetchone()
                    self.last_delta = json.loads(row[0])
                    self._record_mission_progress(packet, self.last_delta)
                self._save_cursor()
            else:
                # A process can die between a frame commit and the cursor-file
                # rename. Rebuild exactly the acknowledged prefix, keeping
                # future committed observations invisible after restart.
                self.reset(preserve_schedule=True)
                self._consume_until(index)
                self.time = at
                self._save_cursor()
        else:
            self.reset()

    def _branch_matches_cursor(self, index):
        expected = dict(self.baseline_frames)
        for packet in self.packets[:index]:
            raw = json.dumps(packet, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
            expected[(str(packet['session_id']), str(packet['frame_id']))] = hashlib.sha256(raw.encode()).hexdigest()
        actual = {(r[0], r[1]): r[2] for r in self.memory.db.execute('SELECT session_id,frame_id,packet_hash FROM online_frames')}
        return actual == expected

    def _consume_until(self, target):
        deltas = []
        while self.index < target:
            packet = self.packets[self.index]
            delta = self.memory.ingest(packet, mission=self._mission_for_index(self.index))
            self.last_delta = delta
            self._record_mission_progress(packet, delta)
            self.created.update(delta.get('created_entity_ids', []))
            self.reused.update(eid for eid in delta.get('reused_entity_ids', []) if eid in self.baseline_ids)
            self.quarantined.update(delta.get('quarantined_entity_ids', []))
            self.quarantined.difference_update(a['entity_id'] for a in delta.get('associations', []) if a['status'] != 'quarantined')
            removed = {link['alias_id'] for link in delta.get('identity_links', [])}
            self.quarantined.difference_update(removed)
            self.created.difference_update(removed)
            self.reused.difference_update(removed)
            if packet.get('camera_position'):
                self.trajectory.append(packet['camera_position'])
            deltas.append(delta)
            self.index += 1
        return deltas

    def _mission_for_index(self, index):
        return next((run['mission'] for run in reversed(self.mission_runs) if run['index'] <= index), 'all')

    def _record_mission_progress(self, packet, delta):
        fallback = dict(received=len(packet.get('observations', [])),
                        processed=len(delta.get('associations', [])), deferred=0, safety_priority=0)
        metrics = delta.get('mission', fallback)
        self.mission_stats.update({key: metrics.get(key, 0) for key in fallback})
        for association in delta.get('associations', []):
            eid = association['entity_id']
            if association['status'] == 'quarantined':
                self.pending_reason_by_id[eid] = association.get('reasons', [])
            else:
                self.pending_reason_by_id.pop(eid, None)
        for link in delta.get('identity_links', []):
            self.pending_reason_by_id.pop(link['alias_id'], None)
        if packet.get('observations'):
            self.latest_observed_packet, self.latest_observed_delta = packet, delta

    def set_mission(self, mission):
        if mission not in {'all', 'safety'}:
            raise ValueError('mission must be all or safety')
        with self.lock:
            self.mission = mission
            self.mission_runs = [run for run in self.mission_runs if run['index'] < self.index]
            self.mission_runs.append({'index': self.index, 'mission': mission})
            self._save_cursor()
            return self.state()

    def _index_evidence(self):
        # Only paths explicitly named in prepared input may be served.
        for is_replay, filename in enumerate((self.manifest.get('seed_file', 'seed.ndjson'), self.manifest.get('replay_file', 'replay.ndjson'))):
            for packet_index, packet in enumerate(read_packets(self.folder / filename)):
                for observation_index, observation in enumerate(packet.get('observations', [])):
                    # The initial normalized state schema omitted track IDs.
                    # Restore that source identifier only for evidence lookup;
                    # never use the prepared input to add future observations.
                    observation_id = _id('obs', str(packet['session_id']), str(packet['frame_id']), observation_index)
                    self._observation_tracks[observation_id] = observation.get('track_id')
                    evidence = observation.get('evidence') or {}
                    for key in ('rgb_path', 'image_path', 'crop_path'):
                        value = evidence.get(key)
                        if value:
                            path = Path(value).resolve()
                            token = hashlib.sha256(str(path).encode()).hexdigest()[:24]
                            self.evidence[token] = path
                            prefix = packet_index + 1 if is_replay else 0
                            self._evidence_prefix[token] = min(prefix, self._evidence_prefix.get(token, prefix))

    def evidence_resource(self, token):
        """Serve only seeded or already-consumed image paths, including URLs guessed by a client."""
        if self._evidence_prefix.get(token, math.inf) <= self.index:
            return self.evidence.get(token)
        return None

    def public_manifest(self):
        return {**self.manifest, 'video_url': '/video', 'duration': self.duration,
                'last_session': self.manifest.get('session_id', self.manifest.get('last_session')),
                'baseline_counts': self.baseline['counts'], 'total_frames': len(self.packets),
                'ingest_endpoint': '/api/ingest', 'history_mode': 'persistent_incremental',
                'missions': ['safety', 'all'], 'default_mission': 'safety',
                'replay_mode': 'recorded_evidence_clocked_ingestion'}

    def _save_cursor(self):
        target = self.checkpoint.with_suffix('.tmp')
        target.write_text(json.dumps(dict(index=self.index, time=self.time,
            created=sorted(self.created), reused=sorted(self.reused), quarantined=sorted(self.quarantined),
            mission=self.mission, mission_runs=self.mission_runs)))
        target.replace(self.checkpoint)

    def reset(self, *, preserve_schedule=False):
        with self.lock:
            if self.memory:
                self.memory.close()
            # This is the replay branch only. Never remove the live or baseline DB.
            for suffix in ('', '-wal', '-shm'):
                Path(str(self.active) + suffix).unlink(missing_ok=True)
            backup_database(self.folder / 'baseline.sqlite3', self.active)
            self.memory = OnlineMemory(self.active, coordinate_frame=self.manifest.get('coordinate_frame', 'world'))
            self.index, self.time, self.last_delta = 0, 0., {}
            self.created, self.reused, self.quarantined = set(), set(), set()
            if not preserve_schedule:
                self.mission_runs = [{'index': 0, 'mission': self.mission}]
            self.mission_stats = Counter(received=0, processed=0, deferred=0, safety_priority=0)
            self.pending_reason_by_id = {}
            self.latest_observed_packet, self.latest_observed_delta = None, {}
            self.last_timings = {}
            self.trajectory = []
            self._save_cursor()
            return self.state()

    def advance(self, at):
        if not isinstance(at, (float, int)) or not math.isfinite(at):
            raise ValueError('time must be a finite number of video seconds')
        with self.lock:
            at = min(self.duration, max(0., float(at)))
            rewound = at < self.time - .05
            if rewound:
                self.reset(preserve_schedule=True)
            target = bisect_right(self.times, at)
            started = time.perf_counter()
            deltas = self._consume_until(target)
            ingest_ms = (time.perf_counter()-started)*1000
            self.time = at
            if rewound:
                self.mission_runs = [run for run in self.mission_runs if run['index'] < target]
                self.mission_runs.append({'index': target, 'mission': self.mission})
            cursor_started = time.perf_counter()
            self._save_cursor()
            cursor_ms = (time.perf_counter()-cursor_started)*1000
            changed_ids = {a['entity_id'] for d in deltas for a in d.get('associations', [])}
            if rewound:
                return self.state()
            snapshot_started = time.perf_counter()
            snapshot = self.state(entity_ids=changed_ids)
            snapshot_ms = (time.perf_counter()-snapshot_started)*1000
            snapshot['incremental'] = True
            snapshot['entity_updates'] = snapshot.pop('entities')
            snapshot['entity_remove_ids'] = [link['alias_id'] for d in deltas for link in d.get('identity_links', [])]
            snapshot.pop('map_cells', None)
            # Send only cells touched by this batch. Full baseline is loaded once.
            cells = {}
            for packet in self.packets[target-len(deltas):target]:
                if packet.get('localization', {}).get('status') != 'localized':
                    continue
                for raw in packet.get('map_points', []):
                    point = raw if isinstance(raw, dict) else {'position': raw}
                    cell = [math.floor(v/self.memory.cell_size) for v in point['position']]
                    cells[tuple(cell)] = {**point, 'cell': cell, 'status': 'new', 'session_id': packet['session_id']}
            snapshot['map_updates'] = list(cells.values())
            snapshot['replay']['processing_ms'] = round((time.perf_counter()-started)*1000, 2)
            self.last_timings = dict(ingest_ms=round(ingest_ms, 2), snapshot_ms=round(snapshot_ms, 2),
                cursor_ms=round(cursor_ms, 2), total_ms=snapshot['replay']['processing_ms'],
                association_ms=round(sum(d.get('association_ms', 0) for d in deltas), 2))
            snapshot['replay']['timings'] = self.last_timings
            snapshot['replay']['ingested_now'] = len(deltas)
            snapshot['deltas'] = deltas[-20:]
            return snapshot

    def _image_urls(self, value):
        if isinstance(value, list):
            return [self._image_urls(v) for v in value]
        if not isinstance(value, dict):
            return value
        result = {k: self._image_urls(v) for k, v in value.items()}
        evidence = value.get('evidence') or value
        for source, target in [('rgb_path', 'image_url'), ('image_path', 'image_url'), ('crop_path', 'crop_url')]:
            if evidence.get(source):
                token = hashlib.sha256(str(Path(evidence[source]).resolve()).encode()).hexdigest()[:24]
                if self.evidence_resource(token) is not None:
                    result[target] = '/evidence/' + token
        return result

    def _present_entity(self, entity):
        key = (entity.get('category'), entity.get('description'))
        if key not in self._label_cache:
            self._label_cache[key] = presentation_fields(entity)
        return {**entity, **self._label_cache[key], **classify_safety(entity)}

    def state(self, entity_ids=None):
        with self.lock:
            snapshot = self._image_urls(self.memory.snapshot(entity_ids=entity_ids,
                map_limit=12000 if entity_ids is None else 0))
            snapshot['entities'] = [self._present_entity({k:v for k,v in entity.items() if k not in
                ('embedding', 'evidence', 'attribute_observed_at')}) for entity in snapshot['entities']]
            for entity in snapshot['entities']:
                if entity['entity_id'] in self.pending_reason_by_id:
                    entity['identity_reasons'] = self.pending_reason_by_id[entity['entity_id']]
            latest = self.packets[self.index-1] if self.index else {}
            associations = self.last_delta.get('associations', [])
            snapshot['replay'] = dict(time=self.time, frame_id=latest.get('frame_id'),
                camera_position=latest.get('camera_position'), trajectory=self.trajectory[-3000:],
                active_entity_ids=[a['entity_id'] for a in associations],
                created_entity_ids=sorted(self.created), reused_entity_ids=sorted(self.reused),
                quarantined_entity_ids=sorted(self.quarantined), processed_frames=self.index,
                total_frames=len(self.packets), processing_ms=self.last_delta.get('processing_ms', 0),
                localization=latest.get('localization'), observations=latest.get('observations', []),
                mission=self.mission, mission_stats=dict(self.mission_stats),
                mission_effect='future_observations_only; deferred inputs retained without association',
                timings=self.last_timings, pending_reasons=[{'reason': reason, 'count': count}
                    for reason, count in Counter(reason for reasons in self.pending_reason_by_id.values() for reason in reasons).most_common()])
            frames = self.overlay.decorate(self.latest_observed_packet,
                self.latest_observed_delta.get('associations', []),
                self.latest_observed_delta.get('deferred_observations', []))
            for frame in frames:
                for kind in ('boxes', 'points'):
                    frame[kind] = [self._present_entity(item) for item in frame[kind]]
            snapshot['replay']['overlay_frames'] = self._image_urls(frames)
            return snapshot

    def history(self, entity_id):
        with self.lock:
            result = self.memory.history(entity_id)
            result['entity'] = self._present_entity(result['entity'])
            frames = []
            replay_session = self.manifest.get('session_id', self.manifest.get('last_session'))
            for observation in result['observations']:
                observation.setdefault('track_id', self._observation_tracks.get(observation.get('observation_id')))
                frame = self.overlay.history_frame(observation, replay_session_id=replay_session,
                    entity_id=result['entity']['entity_id'])
                if frame:
                    for kind in ('boxes', 'points'):
                        frame[kind] = [self._present_entity(item) for item in frame[kind]]
                    # No frame URL is advertised unless its actual source is
                    # authorized by the consumed prefix of the prepared input.
                    frame = self._image_urls(frame)
                    if frame.get('image_url'):
                        observation['overlay_frame'] = frame
                        frames.append(frame)
            result['observations'] = [self._present_entity(obs) for obs in result['observations']]
            result['states'] = result['observations']
            result['evidence_frames'] = frames
            result['first_evidence_frame'] = frames[0] if frames else None
            result['latest_evidence_frame'] = frames[-1] if frames else None
            if result['observations']:
                result['entity']['identity_reasons'] = result['observations'][-1].get('association', {}).get('reasons', [])
            return self._image_urls(result)

    def evidence_example(self):
        """Choose an inspectable committed example without moving video or memory time."""
        with self.lock:
            replay_session = self.manifest.get('session_id', self.manifest.get('last_session'))
            candidates = [self._present_entity(entity) for entity in self.memory._entities.values()
                          if entity.get('identity_status') != 'aliased' and entity.get('evidence')]
            def priority(entity):
                return (entity.get('safety_group') in {'fire', 'fire_safety'},
                        entity.get('safety_priority') in {'critical', 'focus'})
            candidates.sort(key=lambda entity: (*priority(entity),
                entity.get('last_session_id') == replay_session, entity.get('last_seen', 0)), reverse=True)
            examples, chosen_priority = [], None
            for entity in candidates:
                if chosen_priority is not None and priority(entity) != chosen_priority:
                    break
                history = self.history(entity['entity_id'])
                frames = history['evidence_frames']
                if not frames:
                    continue
                chosen_priority = priority(entity)
                examples.extend((frame, entity['entity_id']) for frame in frames)
            if examples:
                frame, entity_id = max(examples, key=lambda pair: (bool(pair[0]['boxes']),
                    pair[0]['same_replay_session'], pair[0]['observed_at']))
                return {'frame': frame, 'entity_id': entity_id,
                        'source': 'current_replay' if frame['same_replay_session'] else 'historical_baseline',
                        'replay_time': self.time, 'status': 'available'}
            return {'frame': None, 'entity_id': None, 'source': None,
                    'replay_time': self.time, 'status': 'no_committed_image_evidence'}

    def ingest_live(self, packet, *, mission='all'):
        with self.lock:
            if self.live_memory is None:
                self.live_memory = OnlineMemory(self.folder / 'live.sqlite3')
            return self.live_memory.ingest(packet, mission=mission)

    def live_state(self):
        with self.lock:
            path = self.folder / 'live.sqlite3'
            if self.live_memory is None and not path.exists():
                return {'mode': 'live', 'coordinate_frame': 'world', 'entities': [], 'sessions': [],
                        'recent_events': [], 'map_cells': [],
                        'counts': {key: 0 for key in ('entities', 'canonical_entities', 'quarantined_entities',
                            'aliased_entities', 'frames', 'observations', 'events', 'sessions', 'map_cells')}}
            if self.live_memory is None:
                self.live_memory = OnlineMemory(path)
            return {'mode': 'live', **self.live_memory.snapshot()}

    def live_history(self, entity_id):
        with self.lock:
            path = self.folder / 'live.sqlite3'
            if self.live_memory is None:
                if not path.exists():
                    raise KeyError(entity_id)
                self.live_memory = OnlineMemory(path)
            return self.live_memory.history(entity_id)

    def close(self):
        with self.lock:
            self.memory.close()
            if self.live_memory:
                self.live_memory.close()


def serve(folder, host='127.0.0.1', port=8768):
    controller = ReplayController(folder)
    from .saved_replay import SavedReplay
    saved_replay = SavedReplay(controller)
    from .replay_map_context import ReplayMapContext
    map_context = ReplayMapContext(folder, controller.manifest)
    saved_replay.map_context = map_context
    from .description_translations import DescriptionTranslations
    translations = DescriptionTranslations(folder, seed_path='/home/jialianzheng/daaam-runtime/unified-safety-20261114/unified-translations.json')
    from .raw_stream import RawStreamManager
    raw_stream = RawStreamManager(folder)
    from .raw_map_context import RawMapContext
    raw_map_context = RawMapContext(folder)
    from .raw_comparison import RawComparison
    comparison = RawComparison(folder)
    from .memory_storage import MemoryStorage
    memory_storage = MemoryStorage(comparison)
    from .episode_history import EpisodeHistory
    episodes = EpisodeHistory(folder)
    from .entity_history import EntityHistory
    entity_history = EntityHistory(episodes, comparison)
    from .result_catalog import ResultCatalog
    result_catalog = ResultCatalog(comparison, episodes)
    from .cumulative_update import CumulativeResult
    cumulative_result = CumulativeResult(folder)
    comparison_images, comparison_image_lock = OrderedDict(), threading.Lock()
    comparison_video_receipt = Path(folder)/'raw-stream/comparison-video.json'
    comparison_video_path = Path(folder)/'raw-stream/comparison-playback.mp4'
    page = Path(__file__).with_name('online.html')
    video = controller.manifest.get('video', {})
    video_path = Path(video.get('path', controller.manifest.get('video_path', '')))

    class Handler(ForwardedRequestHandler):
        def log_message(self, format, *args):
            if args and str(args[0]).startswith('POST /api/replay/advance'):
                return
            super().log_message(format, *args)

        def send_json(self, data, status=200):
            return _send_json(self, data, status)

        def file(self, path, kind=None, download_name=None, cache_control=None):
            if not path.is_file():
                return self.send_json({'error': 'resource unavailable'}, 404)
            size = path.stat().st_size
            start, end, status = 0, size-1, 200
            header = self.headers.get('Range')
            if header:
                try:
                    if not header.startswith('bytes=') or ',' in header:
                        raise ValueError()
                    a, b = header[6:].split('-')
                    if a:
                        start, end = int(a), min(int(b), size-1) if b else size-1
                    else:
                        start = max(0, size-int(b))
                    if start < 0 or start > end or start >= size:
                        raise ValueError()
                    if kind == 'video/mp4' and a and not b:
                        # Browsers otherwise request the entire 84 MB remainder.
                        # Short, correctly framed ranges leave room for memory
                        # updates on a forwarded connection with limited bandwidth.
                        end = min(end, start + 1024*1024 - 1)
                    status = 206
                except (ValueError, TypeError):
                    self.send_response(416)
                    self.send_header('Content-Range', f'bytes */{size}')
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
            self.send_response(status)
            self.send_header('Content-Type', kind or mimetypes.guess_type(str(path))[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(end-start+1))
            self.send_header('Accept-Ranges', 'bytes')
            if cache_control:
                self.send_header('Cache-Control', cache_control)
            if download_name:
                self.send_header('Content-Disposition', 'attachment; filename="' + download_name + '"')
            if status == 206:
                self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
            self.end_headers()
            if self.command == 'HEAD':
                return
            try:
                with path.open('rb') as source:
                    source.seek(start)
                    remaining = end-start+1
                    while remaining:
                        block = source.read(min(262144, remaining))
                        if not block:
                            break
                        self.wfile.write(block)
                        remaining -= len(block)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True

        def do_HEAD(self):
            self.do_GET()

        def comparison_source(self, frame_id):
            source = comparison.source_image(frame_id)
            query = parse_qs(urlparse(self.path).query)
            if query.get('format') == ['png']:
                return self.file(source, 'image/png')
            # This is a display encoding of the exact source frame, never a
            # resize or a model input. A bounded cache avoids rereading frames.
            key = (str(source), source.stat().st_mtime_ns)
            with comparison_image_lock:
                encoded = comparison_images.get(key)
                if encoded is None:
                    import cv2
                    rgb = cv2.imread(str(source))
                    if rgb is None:
                        raise ValueError('comparison source image is unavailable')
                    ok, data = cv2.imencode('.jpg', rgb, [cv2.IMWRITE_JPEG_QUALITY, 82])
                    if not ok:
                        raise ValueError('comparison image encoding failed')
                    encoded = data.tobytes()
                    comparison_images[key] = encoded
                    while len(comparison_images) > 64:
                        comparison_images.popitem(last=False)
                else:
                    comparison_images.move_to_end(key)
            tag = '"'+hashlib.sha256(encoded).hexdigest()+'"'
            if self.headers.get('If-None-Match') == tag:
                self.send_response(304)
                self.send_header('Content-Length', '0')
                self.end_headers()
                return
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(encoded)))
            self.send_header('Cache-Control', 'private, max-age=86400')
            self.send_header('ETag', tag)
            self.end_headers()
            if self.command != 'HEAD':
                self.wfile.write(encoded)

        def do_GET(self):
            path = unquote(urlparse(self.path).path)
            try:
                if path in ('/', '/index.html', '/online.html'):
                    return self.file(page, 'text/html; charset=utf-8')
                if path == '/realtime.html':
                    return self.file(Path(__file__).with_name('realtime.html'), 'text/html; charset=utf-8')
                if path == '/comparison.html':
                    return self.file(Path(__file__).with_name('comparison.html'), 'text/html; charset=utf-8')
                if path in ('/episode-history.html', '/memory-mechanism.html', '/portal.html'):
                    return self.file(Path(__file__).with_name(path[1:]), 'text/html; charset=utf-8')
                if path == '/entity-memory.js':
                    return self.file(Path(__file__).with_name('entity-memory.js'), 'text/javascript; charset=utf-8')
                if path == '/results-workspace.js':
                    return self.file(Path(__file__).with_name('results-workspace.js'), 'text/javascript; charset=utf-8')
                if path.startswith('/static-campus-crops/'):
                    name = path[len('/static-campus-crops/'):]
                    stem = name.removesuffix('.jpg')
                    if len(stem) != 24 or name != stem+'.jpg' or any(c not in '0123456789abcdef' for c in stem):
                        return self.send_json({'error': 'unknown static crop'}, 404)
                    crop_root = episodes.runtime/'multi-session-20261031/technical-guide/unified-appearance-crops'
                    return self.file(crop_root/name, 'image/jpeg', cache_control='private, max-age=60')
                if path == '/current-pipeline.html':
                    return self.file(Path(__file__).with_name('current-pipeline.html'), 'text/html; charset=utf-8')
                if path == '/cumulative-update.html':
                    return self.file(Path(__file__).with_name('cumulative-update.html'), 'text/html; charset=utf-8')
                if path == '/api/cumulative25/report':
                    return self.send_json(cumulative_result.report())
                if path.startswith('/api/cumulative25/entity/'):
                    return self.send_json(cumulative_result.entity(path[len('/api/cumulative25/entity/'):]))
                if path.startswith('/api/cumulative25/evidence/'):
                    query = parse_qs(urlparse(self.path).query)
                    resource = cumulative_result.evidence(path[len('/api/cumulative25/evidence/'):], query.get('stage', ['after'])[0])
                    return self.file(resource, 'image/png' if resource.suffix.lower() == '.png' else 'image/jpeg')
                if path in ('/current-pipeline.svg', '/current-pipeline-details.svg', '/current-pipeline.png', '/current-pipeline.md'):
                    stem = 'CURRENT_PIPELINE_DETAILS' if path == '/current-pipeline-details.svg' else 'CURRENT_PIPELINE'
                    resource = Path(__file__).parents[2]/'docs'/(stem+Path(path).suffix)
                    mime = {'.svg': 'image/svg+xml', '.png': 'image/png', '.md': 'text/plain; charset=utf-8'}[Path(path).suffix]
                    return self.file(resource, mime)
                if path == '/api/results/summary':
                    return self.send_json(result_catalog.summary())
                if path == '/api/results/pipeline':
                    from .pipeline_content import STEPS, OVERVIEW
                    return self.send_json(dict(updated='2026-11-17', steps=STEPS, overview=OVERVIEW))
                if path.startswith('/api/episodes/memory/'):
                    return self.send_json(entity_history.archive(path[len('/api/episodes/memory/'):]))
                if path.startswith('/api/comparison/memory/'):
                    run, entity_id = path[len('/api/comparison/memory/'):].split('/', 1)
                    return self.send_json(entity_history.replay(run, entity_id))
                if path == '/api/episodes':
                    return self.send_json(episodes.catalog())
                if path == '/api/episodes/state':
                    query = parse_qs(urlparse(self.path).query)
                    return self.send_json(episodes.state(query['session'][0], float(query.get('time', ['0'])[0]),
                        mode=query.get('mode', ['observed'])[0]))
                if path == '/api/episodes/map':
                    query = parse_qs(urlparse(self.path).query)
                    data, _ = episodes.geometry(query['session'][0], float(query.get('time', ['0'])[0]))
                    return self.send_json(data)
                if path.startswith('/api/episodes/map-image/'):
                    sid, stage = path[len('/api/episodes/map-image/'):].split('/')
                    stage = int(stage)
                    if not 0 <= stage <= 20: raise ValueError('invalid map stage')
                    duration = episodes._session(sid)['last']-episodes._session(sid)['first']
                    _, resource = episodes.geometry(sid, duration*stage/20)
                    return self.file(resource, 'image/png')
                if path.startswith('/api/episodes/frame/'):
                    sid, frame = path[len('/api/episodes/frame/'):].split('/')
                    return self.file(episodes.frame_resource(sid, frame), 'image/png')
                if path.startswith('/api/episodes/evidence/'):
                    resource = episodes.evidence_resource(path[len('/api/episodes/evidence/'):])
                    if resource: return self.file(resource, 'image/png')
                    return self.send_json({'error':'source image not saved'}, 404)
                if path in ('/api/comparison/status', '/api/comparison/meta'):
                    return self.send_json(comparison.status())
                if path in ('/api/comparison/playback', '/api/comparison/playback-manifest'):
                    query = parse_qs(urlparse(self.path).query)
                    data = comparison.playback_manifest(int(query.get('chunk_size', ['300'])[0]))
                    receipt = json.loads(comparison_video_receipt.read_text()) if comparison_video_receipt.is_file() else {}
                    available = (comparison_video_path.is_file()
                                 and receipt.get('session_id') == data.get('session_id')
                                 and receipt.get('source_frames') == len(data.get('timeline', [])))
                    if available:
                        data['video'] = {key: receipt[key] for key in
                            ('duration', 'width', 'height', 'frames', 'exact_source_alignment', 'cadence_mode')}
                        data['video'].update(available=True, src='/comparison-video?session='+str(receipt['session_id'])+'&v='+receipt['sha256'][:16])
                        encoded_pts = {row['frame_id']: row['video_time_s'] for row in receipt['frames']}
                        for row in data['timeline']:
                            row['video_time'] = encoded_pts.get(row['frame_id'])
                    else:
                        data['video'] = {'available':False, 'src':None}
                    return self.send_json(data)
                if path == '/api/comparison/playback-chunk':
                    query = parse_qs(urlparse(self.path).query)
                    return self.send_json(comparison.playback_chunk(
                        int(query.get('start_frame', ['0'])[0]), int(query.get('count', ['300'])[0])))
                if path == '/comparison-video':
                    return self.file(comparison_video_path, 'video/mp4', cache_control='private, max-age=86400')
                if path == '/api/comparison/state':
                    query = parse_qs(urlparse(self.path).query)
                    return self.send_json(comparison.state(float(query.get('time', ['0'])[0]),
                        include_entities=query.get('scope') != ['frame']))
                if path.startswith('/api/comparison/entities/'):
                    run, entity_id = path[len('/api/comparison/entities/'):].split('/', 1)
                    return self.send_json(translations.decorate(comparison.history(run, entity_id)))
                if path.startswith('/api/comparison/storage/'):
                    run, entity_id = path[len('/api/comparison/storage/'):].split('/', 1)
                    query = parse_qs(urlparse(self.path).query)
                    return self.send_json(memory_storage.entity(run, entity_id,
                        query.get('offset', ['0'])[0], query.get('limit', ['20'])[0]))
                if path.startswith('/api/comparison/translations/'):
                    run, entity_id = path[len('/api/comparison/translations/'):].split('/', 1)
                    return self.send_json(translations.bundle(comparison.history(run, entity_id)))
                if path.startswith('/comparison-source/'):
                    return self.comparison_source(path[len('/comparison-source/'):])
                if path == '/api/comparison/report':
                    report = Path(folder)/'raw-stream/comparison-report.json'
                    return self.send_json(json.loads(report.read_text()) if report.exists() else {'status':'pending'})
                if path == '/realtime-pipeline.svg':
                    return self.file(Path(__file__).parents[2] / 'docs/REALTIME_PIPELINE.svg', 'image/svg+xml')
                if path == '/api/raw-stream/status':
                    return self.send_json(raw_stream.status())
                if path == '/api/raw-stream/map-context':
                    return self.send_json(raw_map_context.metadata())
                if path == '/raw-reference-top.png':
                    return self.file(raw_map_context.image, 'image/png')
                if path.startswith('/api/raw-stream/translations/'):
                    return self.send_json(translations.bundle(raw_stream.history(path[len('/api/raw-stream/translations/'):])) )
                if path.startswith('/api/raw-stream/entities/'):
                    return self.send_json(translations.decorate(raw_stream.history(path[len('/api/raw-stream/entities/'):])) )
                if path.startswith('/raw-thumbnail/'):
                    resource = raw_stream.resource(path[len('/raw-thumbnail/'):])
                    if resource is None: return self.send_json({'error':'source image not saved'},404)
                    query = parse_qs(urlparse(self.path).query)
                    box = [float(v) for v in query['box'][0].split(',')] if query.get('box') else None
                    key = ('thumbnail',str(resource),resource.stat().st_mtime_ns,tuple(box) if box else None)
                    with comparison_image_lock:
                        encoded=comparison_images.get(key)
                    if encoded is None:
                        from .evidence_thumbnail import encode_thumbnail
                        encoded=encode_thumbnail(resource,box)
                        with comparison_image_lock:
                            comparison_images[key]=encoded
                            while len(comparison_images)>256:comparison_images.popitem(last=False)
                    self.send_response(200)
                    self.send_header('Content-Type','image/jpeg')
                    self.send_header('Content-Length',str(len(encoded)))
                    self.send_header('Cache-Control','private, max-age=86400')
                    self.end_headers()
                    if self.command!='HEAD':self.wfile.write(encoded)
                    return
                if path.startswith('/raw-evidence/'):
                    resource = raw_stream.resource(path[len('/raw-evidence/'):])
                    if resource:
                        return self.file(resource)
                if path == '/video-download':
                    return self.file(video_path, 'video/mp4', download_name=video_path.name)
                if path == '/video':
                    return self.file(video_path, 'video/mp4')
                if path == '/api/manifest':
                    return self.send_json(controller.public_manifest())
                if path == '/api/saved/map-context':
                    return self.send_json(map_context.metadata)
                if path == '/campus-top.png':
                    return self.file(Path(folder)/'campus-top.png', 'image/png')
                if path == '/api/saved/status':
                    return self.send_json(saved_replay.status())
                if path == '/api/saved/state':
                    query = parse_qs(urlparse(self.path).query)
                    at = float(query.get('time', ['0'])[0])
                    previous = float(query['from'][0]) if 'from' in query else None
                    return self.send_json(saved_replay.view(at, previous))
                if path.startswith('/api/saved/translations/'):
                    return self.send_json(translations.bundle(saved_replay.history(path[len('/api/saved/translations/'):])) )
                if path.startswith('/api/saved/entities/'):
                    return self.send_json(translations.decorate(saved_replay.history(path[len('/api/saved/entities/'):])) )
                if path == '/api/saved/evidence-example':
                    return self.send_json(saved_replay.example())
                if path.startswith('/saved-evidence/'):
                    resource = saved_replay.evidence_resource(path[len('/saved-evidence/'):])
                    if resource:
                        return self.file(resource)
                if path == '/api/state':
                    return self.send_json(controller.state())
                if path == '/api/replay/deferred':
                    return self.send_json({'observations': controller.memory.deferred_observations(limit=1000),
                                           'status': 'retained_without_entity_association'})
                if path == '/api/replay/evidence-example':
                    return self.send_json(controller.evidence_example())
                if path == '/api/live/state':
                    return self.send_json(controller.live_state())
                if path.startswith('/api/live/entities/'):
                    return self.send_json(controller.live_history(path[len('/api/live/entities/'):]))
                if path == '/api/health':
                    return self.send_json({'status': 'ready', 'replay': True, 'live_ingestion': True})
                if path == '/api/client-status':
                    fields = parse_qs(urlparse(self.path).query)
                    diagnostic = {key: str(fields[key][0])[:300] for key in
                                  ('phase', 'method', 'path', 'elapsed_ms', 'status', 'error', 'host')
                                  if key in fields}
                    self.log_message('Client transport status %s', json.dumps(diagnostic, ensure_ascii=False))
                    return self.send_json({'received': True})
                if path.startswith('/api/entities/'):
                    return self.send_json(controller.history(path[len('/api/entities/'):]))
                if path.startswith('/evidence/'):
                    resource = controller.evidence_resource(path[len('/evidence/'):])
                    if resource:
                        return self.file(resource)
                if path == '/pipeline.svg':
                    return self.file(Path(__file__).parents[2] / 'docs/ONLINE_PIPELINE.svg', 'image/svg+xml')
                return self.send_json({'error': 'not found'}, 404)
            except (ValueError, KeyError) as exc:
                return self.send_json({'error': str(exc)}, 400)

        def do_POST(self):
            try:
                # Loopback service: reject browser cross-origin mutation, avoid CORS.
                origin = self.headers.get('Origin')
                if origin and urlparse(origin).netloc != self.headers.get('Host'):
                    return self.send_json({'error': 'same-origin request required'}, 403)
                if self.headers.get('Content-Type', '').split(';')[0] != 'application/json':
                    raise ValueError('application/json required')
                length = int(self.headers.get('Content-Length', 0))
                if not 0 < length <= 8*1024*1024:
                    raise ValueError('invalid request size')
                data = json.loads(self.rfile.read(length))
                if self.path == '/api/raw-stream/start':
                    return self.send_json(raw_stream.start())
                if self.path == '/api/raw-stream/stop':
                    return self.send_json(raw_stream.stop())
                if self.path == '/api/replay/advance':
                    return self.send_json(controller.advance(data['time']))
                if self.path == '/api/replay/reset':
                    return self.send_json(controller.reset())
                if self.path == '/api/replay/mission':
                    return self.send_json(controller.set_mission(data['mission']))
                if self.path == '/api/ingest':
                    return self.send_json(controller.ingest_live(data, mission=data.get('mission', 'all')))
                return self.send_json({'error': 'not found'}, 404)
            except (ValueError, KeyError, TypeError) as exc:
                return self.send_json({'error': str(exc)}, 400)

    server = ThreadingHTTPServer((host, port), Handler)
    print(f'Park Memory online replay: http://{host}:{port}', flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        controller.close()
        raw_stream.close()
