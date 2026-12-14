"""Read-only, source-frame aligned inspection of two completed RGB-D branches.

This is an archive viewer, not another ingestion path.  Delayed DAM captions
are deliberately shown retrospectively and carry their source and return
times; this must never be presented as what the live pipeline knew then.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict, OrderedDict
from contextlib import closing
from copy import deepcopy
import json
import math
from pathlib import Path
import sqlite3
import threading
from urllib.parse import urlencode

from .entity_labels import classify_safety, presentation_fields
from .inspection_focus import inspection_fields, inspection_policy_metadata, is_recordworthy_change
from .evidence_quality import assess_evidence


def _json_file(path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {} if default is None else default


def _present(row):
    return {**row, **presentation_fields(row), **classify_safety(row)}


def _finite_time(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError('comparison time must be finite')
    return value


def _change(event):
    return is_recordworthy_change(event)


def _map_location(row, estimate=None):
    """Explain the saved observation's map eligibility without inventing depth."""
    def valid(point):
        return (isinstance(point, (list, tuple)) and len(point) == 3
                and all(isinstance(x, (int, float)) and math.isfinite(x) for x in point))
    if valid(row.get('position')):
        return dict(map_position=row['position'], map_status='located', map_reason='已保存地图坐标', map_position_source='saved_world_position')
    # Identity quarantine is independent of geometric localization. During
    # delayed captions OnlineMemory preserves measured world coordinates here.
    if row.get('localization_status') == 'localized' and valid(row.get('reported_position')):
        return dict(map_position=row['reported_position'], map_status='located',
                    map_reason='已测得地图坐标；原始身份或描述尚待确认', map_position_source='saved_reported_world_position')
    evidence = row.get('evidence') or {}
    if not valid(evidence.get('camera_position')):
        return dict(map_position=None, map_status='depth_unavailable', map_reason='目标深度未通过 0.3–12 米范围及像素支持校验，只有画面识别框')
    if estimate and estimate.get('world_T_camera'):
        import numpy as np
        pose = np.asarray(estimate['world_T_camera'], float)
        point = pose[:3,:3]@evidence['camera_position']+pose[:3,3]
        return dict(map_position=point.tolist(), map_status='estimated',
                    map_reason='实测目标深度与本轮里程计推算位置；尚未通过当前地图复核',
                    map_position_source='saved_depth_with_causal_odometry', map_position_verified=False)
    return dict(map_position=None, map_status='pose_unavailable', map_reason='有目标深度，但本帧未通过地图定位')


class _RunArchive:
    """Small row-id indexes, incrementally refreshed while a branch is running."""

    def __init__(self, folder, run_id, session, *, inspection_focus=False):
        if not run_id or Path(str(run_id)).name != str(run_id):
            raise ValueError('comparison run must be a local run-directory name')
        self.folder, self.run_id, self.source_session = Path(folder)/run_id, run_id, session
        self.inspection_focus = inspection_focus
        self.database = self.folder/'live.sqlite3'
        self.session = None
        self.frame_rows, self.frame_times = {}, {}
        self.observation_rows = defaultdict(list)
        self.entity_rows = defaultdict(list)
        self.aliases = {}
        self.revisions, self.track_semantics = [], {}
        self.events = []
        self.change_times = defaultdict(list)
        self.change_records = defaultdict(list)
        self.observation_frontier = self.semantic_frontier = self.event_frontier = 0
        self.frame_frontier = 0
        self.timeline_frontier = 0
        self.timeline_rows = {}
        self.trajectory = []
        self.trajectory_frames = []
        self.stat = {}
        self._motion_signature = None
        self._motion_estimates = {}
        self._motion_summary = {}
        self.geometry_revision = None
        self.quality_cache = {}
        self.group_index = None

    def refined_camera(self, frame, axes=(0,1)):
        revision = self.geometry_revision or {}
        row = revision.get('_frames', {}).get(int(frame))
        pose = row.get('world_T_camera') if row else None
        if pose is None:
            return None
        import numpy as np
        pose = np.asarray(pose, float)
        forward = pose[list(axes), 2]; forward /= max(np.linalg.norm(forward), 1e-9)
        return dict(position=pose[:3,3].tolist(), forward=forward.tolist(), hfov_deg=revision.get('hfov_deg',89.68),
                    source='retrospective_rgbd_pose_graph', frame_id=int(frame), timestamp=row['timestamp'],
                    world_T_camera=pose.tolist(), future_frames_used=True, refined=True)

    def refined_observation(self, row):
        camera = self.refined_camera(int(row['frame_id']))
        point = (row.get('evidence') or {}).get('camera_position')
        if camera is None or point is None:
            return dict(refined_map_position=None)
        import numpy as np
        pose = np.asarray(camera['world_T_camera']); point = np.asarray(point)
        return dict(refined_map_position=(pose[:3,:3]@point+pose[:3,3]).tolist(),
                    refined_map_source='measured_depth_with_retrospective_rgbd_pose_graph',
                    refined_future_frames_used=True)

    def _connect(self):
        # mode=ro does not create a database, initialize schema or alter WAL mode.
        db = sqlite3.connect(self.database.resolve().as_uri()+'?mode=ro', uri=True, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    def refresh(self):
        self.stat = _json_file(self.folder/'status.json')
        if not self.database.is_file():
            return False
        with closing(self._connect()) as db:
            db.execute('BEGIN')
            if self.session is None:
                sessions = [row[0] for row in db.execute('SELECT session_id FROM online_sessions')
                            if row[0] == self.source_session or row[0].startswith(self.source_session+'-')]
                if not sessions:
                    return False
                expected = self.source_session+'-'+self.run_id
                self.session = expected if expected in sessions else sorted(sessions)[-1]
            for row in db.execute('SELECT rowid,frame_id,timestamp FROM online_frames WHERE rowid>? AND session_id=? ORDER BY rowid',
                                  (self.frame_frontier, self.session)):
                frame = int(row['frame_id'])
                self.frame_rows[frame] = row['rowid']
                self.frame_times[frame] = row['timestamp']
                self.frame_frontier = row['rowid']
            for row in db.execute('SELECT rowid,entity_id,frame_id,timestamp FROM online_observations WHERE rowid>? AND session_id=? ORDER BY rowid',
                                  (self.observation_frontier, self.session)):
                self.observation_rows[int(row['frame_id'])].append(row['rowid'])
                self.entity_rows[row['entity_id']].append((row['timestamp'], row['rowid']))
                self.observation_frontier = row['rowid']
            self.aliases = {row['alias_id']: row['entity_id'] for row in db.execute('SELECT alias_id,entity_id FROM online_aliases')}
            tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if 'online_semantic_revisions' in tables:
                for row in db.execute('SELECT rowid,data FROM online_semantic_revisions WHERE rowid>? ORDER BY rowid',
                                      (self.semantic_frontier,)):
                    self.semantic_frontier = row['rowid']
                    revision = json.loads(row['data'])
                    if revision.get('session_id') != self.session:
                        continue
                    self.revisions.append(revision)
                    if revision.get('current_applied'):
                        track = str(revision.get('track_id'))
                        previous = self.track_semantics.get(track)
                        if previous is None or (revision['observed_at'], revision['available_at']) >= (previous['observed_at'], previous['available_at']):
                            self.track_semantics[track] = revision
            for row in db.execute('SELECT rowid,data FROM online_events WHERE rowid>? ORDER BY rowid', (self.event_frontier,)):
                self.event_frontier = row['rowid']
                event = json.loads(row['data'])
                if event.get('session_id') == self.session:
                    self.events.append(event)
                    if _change(event):
                        self.change_records[event['entity_id']].append(event)
                        times = self.change_times[event['entity_id']]
                        at = float(event['timestamp'])
                        if times and at < times[-1]:
                            times.insert(bisect_right(times, at), at)
                        else:
                            times.append(at)
        self._refresh_timeline()
        return True

    def _refresh_timeline(self):
        path = self.folder/'timeline.ndjson'
        if not path.is_file():
            return
        with path.open('rb') as source:
            source.seek(self.timeline_frontier)
            while True:
                offset = source.tell()
                line = source.readline()
                if not line or not line.endswith(b'\n'):
                    break  # A live writer may not have finished its trailing row.
                try:
                    row = json.loads(line)
                    frame = int(row['frame_id'])
                except (ValueError, KeyError, TypeError):
                    break
                self.timeline_rows[frame] = offset
                self.trajectory.append((float(row['timestamp']), row.get('camera_position')))
                self.trajectory_frames.append(frame)
                self.timeline_frontier = source.tell()

    def canonical(self, entity):
        seen = set()
        while entity in self.aliases and entity not in seen:
            seen.add(entity)
            entity = self.aliases[entity]
        return entity

    def has_change(self, entity, cutoff):
        canonical = entity['entity_id']
        return any(is_recordworthy_change(event, entity)
                   for eid, records in self.change_records.items()
                   if self.canonical(eid) == canonical
                   for event in records if event.get('timestamp', float('inf')) <= cutoff)

    def _timeline(self, frame):
        if frame not in self.timeline_rows:
            return {}
        with (self.folder/'timeline.ndjson').open('rb') as source:
            source.seek(self.timeline_rows[frame])
            return json.loads(source.readline())

    def motion_display(self, axes=(0,1)):
        """Read a separate, explicitly unverified camera display projection."""
        path = self.folder/'frames.ndjson'
        if not path.is_file() or not self.timeline_rows:
            return {}, {}
        info = path.stat()
        signature = (self.timeline_frontier, info.st_size, info.st_mtime_ns, tuple(axes))
        if signature != self._motion_signature:
            from .replay_odometry import derive_motion_display
            timeline = self._timelines(list(self.timeline_rows))
            with path.open() as source:
                def rows():
                    for line in source:
                        if not line.endswith('\n'): break
                        yield json.loads(line)
                self._motion_estimates, self._motion_summary = derive_motion_display(rows(), timeline, axes)
            self._motion_signature = signature
        return self._motion_estimates, self._motion_summary

    def _timelines(self, frames):
        """Read a contiguous playback range in one pass, not one open per frame."""
        wanted = {frame for frame in frames if frame in self.timeline_rows}
        if not wanted:
            return {}
        first_offset = min(self.timeline_rows[frame] for frame in wanted)
        last_offset = max(self.timeline_rows[frame] for frame in wanted)
        rows = {}
        with (self.folder/'timeline.ndjson').open('rb') as source:
            source.seek(first_offset)
            while source.tell() <= last_offset:
                line = source.readline()
                if not line:
                    break
                row = json.loads(line)
                if int(row['frame_id']) in wanted:
                    rows[int(row['frame_id'])] = row
        return rows

    def playback(self, first, last, timestamps, start, duration, axes):
        """Exact frame-only results with bounded batched reads for video playback."""
        frames = list(range(first, last))
        rowids = [rowid for frame in frames for rowid in self.observation_rows.get(frame, [])]
        timelines = self._timelines(frames)
        observations = defaultdict(list)
        localizations = {}
        missing_localization = [frame for frame in frames if frame in self.frame_rows
                                and timelines.get(frame, {}).get('localization') is None]
        with closing(self._connect()) as db:
            db.execute('BEGIN')
            for rowid, observation in self._observations(db, rowids):
                observations[int(observation['frame_id'])].append((rowid, observation))
            for offset in range(0, len(missing_localization), 500):
                part = missing_localization[offset:offset+500]
                marks = ','.join('?' for _ in part)
                for row in db.execute('SELECT frame_id,delta FROM online_frames WHERE rowid IN ('+marks+')',
                                      [self.frame_rows[frame] for frame in part]):
                    localizations[int(row['frame_id'])] = json.loads(row['delta']).get('localization', {})
        result = []
        for frame in frames:
            timeline = timelines.get(frame, {})
            timestamp = timestamps[frame]
            end = timestamps[frame+1]-start if frame+1 < len(timestamps) else duration+.1
            snapshot = dict(observations=observations.get(frame, []), timeline=timeline,
                            localization=timeline.get('localization', localizations.get(frame, {})))
            result.append(self.state(frame, timestamp, start, end, axes,
                                     include_entities=False, _snapshot=snapshot))
        return result

    def _observations(self, db, rowids):
        result = []
        for offset in range(0, len(rowids), 500):
            chunk = rowids[offset:offset+500]
            marks = ','.join('?' for _ in chunk)
            for row in db.execute('SELECT rowid,observation_id,data,association FROM online_observations WHERE rowid IN ('+marks+')', chunk):
                data = json.loads(row['data'])
                data.update(observation_id=row['observation_id'], association=json.loads(row['association']))
                result.append((row['rowid'], data))
        return result

    def described(self, observation):
        row = dict(observation)
        evidence = dict(row.get('evidence', {}))
        revision = self.track_semantics.get(str(row.get('track_id')))
        if revision:
            source = revision.get('evidence', {})
            row.update(description=revision['description'], category=revision['category'],
                       semantic_mode='final_saved_description', semantic_revision_id=revision['revision_id'],
                       description_source_frame_id=source.get('source_frame_id', source.get('frame_id')),
                       semantic_observed_at=revision['observed_at'], semantic_available_at=revision['available_at'],
                       semantic_source_evidence=source,
                       semantic_source_image_url='/raw-evidence/'+source['sha256'] if source.get('sha256') else None,
                       semantic_not_available_at_frame=revision['available_at'] > float(row['timestamp']))
        else:
            row.update(semantic_mode='saved_observation',
                       description_source_frame_id=evidence.get('semantic_source_frame_id', evidence.get('frame_id')),
                       semantic_observed_at=evidence.get('semantic_observed_at', row.get('timestamp')),
                       semantic_available_at=evidence.get('semantic_available_at', row.get('timestamp')),
                       semantic_not_available_at_frame=False)
        row['recorded_description'] = observation.get('description', '')
        row['recorded_category'] = observation.get('category', 'unknown')
        row['entity_id'] = self.canonical(row['entity_id'])
        row = _present(row)
        if self.inspection_focus:
            row.update(inspection_fields(row))
            if row['inspection_visible']:
                row.update(display_name=row['inspection_name'], display_category=row['inspection_category'])
                source = revision.get('evidence', {}) if revision else evidence
                cache_key = (source.get('sha256'), tuple(source.get('bbox_xyxy') or source.get('bbox') or []))
                quality = self.quality_cache.get(cache_key)
                if quality is None:
                    quality = assess_evidence(source, self.folder.parent/'evidence')
                    if quality['status'] != 'unassessed':
                        self.quality_cache[cache_key] = quality
                row['evidence_quality'] = quality
                if quality['status'] == 'rejected':
                    row.update(inspection_visible=False, inspection_reason='invalid_visual_evidence')
        return row

    def visible(self, observation):
        return not self.inspection_focus or bool(observation.get('inspection_visible'))

    def frame_evidence(self, observation, *, final_description=True):
        evidence = observation.get('evidence', {})
        key = evidence.get('sha256', '')
        if not (len(key) == 64 and all(c in '0123456789abcdef' for c in key)
                and (self.folder.parent/'evidence'/(key+'.jpg')).is_file()):
            return None
        row = self.described(observation) if final_description else _present(observation)
        annotation = {key: row.get(key) for key in ('entity_id', 'track_id', 'display_name', 'display_category',
                      'category', 'description', 'semantic_mode', 'description_source_frame_id',
                      'semantic_observed_at', 'semantic_available_at', 'semantic_not_available_at_frame')}
        annotation.update(observation_id=row.get('observation_id'), detector_score=evidence.get('detector_score'),
                          status=row.get('association', {}).get('status', row.get('identity_status')))
        boxes, points = [], []
        if evidence.get('bbox'):
            boxes.append({**annotation, 'bbox_xyxy': evidence['bbox']})
        elif evidence.get('pixel'):
            points.append({**annotation, 'pixel': evidence['pixel']})
        return dict(image_url='/raw-evidence/'+evidence['sha256'], frame_id=int(evidence['frame_id']),
                    observed_at=evidence.get('observed_at', observation.get('timestamp')),
                    available_at=evidence.get('available_at', observation.get('timestamp')),
                    image_width=evidence.get('image_width'), image_height=evidence.get('image_height'),
                    boxes=boxes, points=points, archive=True, annotation_status='box' if boxes else 'point' if points else 'not_saved',
                    entity_id=row.get('entity_id'), observation_id=row.get('observation_id'))

    def metadata(self, start, total):
        ids = sorted(self.frame_rows)
        stat = self.stat
        metrics = {key: stat.get(key) for key in ('fps', 'processing_fps', 'latency_ms', 'latency_p95_ms',
                   'frame_total_ms', 'frame_total_p95_ms', 'wall_s', 'startup_s', 'localized_frames',
                   'sensor_elapsed_s', 'dropped_frames', 'semantics', 'semantic_backend', 'semantic_summary')
                   if key in stat}
        report = _json_file(self.folder/'report.json')
        if report:
            metrics['report'] = {key: value for key, value in report.items() if key not in {'config', 'state', 'latest_frame'}}
        return dict(id=self.run_id, run_id=self.run_id, status=stat.get('status', 'pending' if not ids else 'saved'),
                    running=bool(stat.get('running')), processed_frames=len(ids), total_frames=total,
                    input_frames=stat.get('input_frames', total), dropped_frames=stat.get('dropped_frames', 0),
                    available_until=max(0., self.frame_times[ids[-1]]-start) if ids else 0.,
                    first_frame_id=ids[0] if ids else None, last_frame_id=ids[-1] if ids else None,
                    metrics=metrics, semantic_revisions=len(self.revisions), track_count=len(self.entity_rows),
                    pose_available=any(point is not None for _, point in self.trajectory), accuracy_validated=False,
                    focus_policy=inspection_policy_metadata() if self.inspection_focus else None)

    @staticmethod
    def thumbnail_fields(observation):
        ev=observation.get('evidence', {})
        sha=ev.get('sha256', '')
        if len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):
            return dict(thumbnail_url=None)
        box=ev.get('bbox_xyxy') or (ev.get('bbox') if ev.get('bbox_format')=='xyxy' else None)
        if box is not None and (len(box)!=4 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in box)
                               or box[2]<=box[0] or box[3]<=box[1]):
            box=None
        query='?box='+','.join(str(float(v)) for v in box) if box else ''
        return dict(thumbnail_url='/raw-thumbnail/'+sha+query,thumbnail_kind='object_crop' if box else 'source_frame',
                    thumbnail_frame_id=observation.get('frame_id'),thumbnail_timestamp=observation.get('timestamp'))

    def state(self, frame, timestamp, start, end_time, axes, *, include_entities=True, _snapshot=None):
        exact = frame in self.frame_rows
        motion_estimates = self.motion_display(axes)[0]
        cutoff = timestamp
        newest = {}
        raw_entity_ids = set()
        counts = defaultdict(int)
        first = {}
        if include_entities:
            for entity, samples in self.entity_rows.items():
                count = bisect_right(samples, (cutoff, float('inf')))
                if not count:
                    continue
                canonical = self.canonical(entity)
                raw_entity_ids.add(canonical)
                counts[canonical] += count
                first[canonical] = min(first.get(canonical, samples[0][0]), samples[0][0])
                sample = samples[count-1]
                # Keep a representative for every source identity before
                # canonical merging. A later background/unnamed mask linked
                # to the same canonical entity must not erase an earlier
                # useful object from the map, or donate its caption to it.
                newest[entity] = sample
        if _snapshot is None:
            with closing(self._connect()) as db:
                db.execute('BEGIN')
                latest_rows = self._observations(db, [sample[1] for sample in newest.values()]) if include_entities else []
                current_rows = self._observations(db, self.observation_rows.get(frame, [])) if exact else []
                timeline = self._timeline(frame) if exact else {}
                localization = timeline.get('localization')
                if exact and localization is None:
                    delta = db.execute('SELECT delta FROM online_frames WHERE rowid=?', (self.frame_rows[frame],)).fetchone()
                    localization = json.loads(delta[0]).get('localization', {})
        else:
            if include_entities:
                raise ValueError('playback snapshots do not contain full entity history')
            latest_rows = []
            current_rows = _snapshot['observations'] if exact else []
            timeline = _snapshot['timeline'] if exact else {}
            localization = _snapshot['localization'] if exact else {}
        events = [dict(event, entity_id=self.canonical(event['entity_id'])) for event in self.events
                  if event.get('timestamp', float('inf')) <= cutoff] if include_entities else []
        changed = {event['entity_id'] for event in events if _change(event)}
        if not include_entities:
            # Only the active entities' pre-indexed event times are consulted;
            # no historical observation/event list is reconstructed or copied.
            active = {self.canonical(row['entity_id']) for _, row in current_rows}
            for entity, times in self.change_times.items():
                canonical = self.canonical(entity)
                if canonical in active and bisect_right(times, cutoff):
                    changed.add(canonical)
        entities = []
        hidden_entity_reasons = defaultdict(int)
        visible_latest, hidden_latest = {}, {}
        for rowid, observation in latest_rows:
            row = self.described(observation)
            eid = row['entity_id']
            candidate = (float(observation['timestamp']), rowid)
            if not self.visible(row):
                if eid not in hidden_latest or candidate > hidden_latest[eid][0]:
                    hidden_latest[eid] = (candidate, row['inspection_reason'])
                continue
            if eid not in visible_latest or candidate > visible_latest[eid][0]:
                visible_latest[eid] = (candidate, row, observation)
        for eid, (_, reason) in hidden_latest.items():
            if eid not in visible_latest:
                hidden_entity_reasons[reason] += 1
        for eid, (_, row, observation) in visible_latest.items():
            row.update(first_seen=first[eid], last_seen=observation['timestamp'], observation_count=counts[eid],
                       observed_this_run=True, has_change=eid in changed and self.has_change(row, cutoff), last_session_id=self.session,
                       identity_mode='final_saved_association', source_time_s=observation['timestamp']-start)
            # Map/list payloads stay small. Full descriptions, original fields,
            # evidence and every revision are available from history(run,id).
            fields = ('entity_id', 'display_name', 'category', 'position', 'reported_position',
                      'identity_status', 'first_seen', 'last_seen', 'observation_count',
                      'observed_this_run', 'has_change', 'inspection_visible', 'inspection_category',
                      'inspection_name', 'inspection_reason')
            source = observation.get('evidence', {})
            if (self.inspection_focus and assess_evidence(source, self.folder.parent/'evidence')['status']=='rejected'
                    and row.get('semantic_observed_at',float('inf'))<=cutoff):
                source = row.get('semantic_source_evidence') or source
            thumbnail = dict(evidence=source, frame_id=source.get('frame_id', observation.get('frame_id')),
                             timestamp=source.get('observed_at', observation['timestamp']))
            entities.append({**{key: row.get(key) for key in fields},
                             **self.thumbnail_fields(thumbnail),
                             'evidence_quality':row.get('evidence_quality'),
                             **_map_location(row, motion_estimates.get(int(observation["frame_id"]))),
                             **self.refined_observation(observation),
                             'has_description': bool(row.get('description')),
                             'description_preview': str(row.get('description', ''))[:140]})
        entities.sort(key=lambda row: (-row['last_seen'], row['entity_id']))
        current = []
        hidden_annotation_reasons = defaultdict(int)
        for _, observation in current_rows:
            row = self.described(observation)
            if not self.visible(row):
                hidden_annotation_reasons[row['inspection_reason']] += 1
                continue
            if self.inspection_focus and assess_evidence(observation.get('evidence', {}), self.folder.parent/'evidence')['status'] == 'rejected':
                hidden_annotation_reasons['invalid_visual_evidence'] += 1
                continue
            evidence = row.get('evidence', {})
            annotation = {key: row.get(key) for key in ('entity_id', 'track_id', 'observation_id', 'display_name',
                          'category', 'display_category', 'description', 'recorded_description', 'recorded_category',
                          'semantic_mode', 'description_source_frame_id', 'semantic_observed_at',
                          'semantic_available_at', 'semantic_source_image_url', 'semantic_not_available_at_frame',
                          'inspection_visible', 'inspection_category', 'inspection_name', 'inspection_reason')}
            annotation.update(bbox=evidence.get('bbox'), bbox_xyxy=evidence.get('bbox'), pixel=evidence.get('pixel'),
                              position=row.get('position'), **_map_location(row, motion_estimates.get(int(observation["frame_id"]))),
                              **self.refined_observation(observation),
                              detector_score=evidence.get('detector_score'), bbox_source=evidence.get('bbox_source'),
                              status=row.get('association', {}).get('status'), has_change=row['entity_id'] in changed and self.has_change(row, cutoff),
                              source_time_s=row['semantic_observed_at']-start if row.get('semantic_observed_at') is not None else None,
                              available_time_s=row['semantic_available_at']-start if row.get('semantic_available_at') is not None else None)
            current.append(annotation)
        image = timeline.get('latest_frame', {})
        if not image and current_rows:
            evidence = current_rows[0][1].get('evidence', {})
            image = dict(image_url='/raw-evidence/'+evidence['sha256'] if evidence.get('sha256') else None,
                         image_width=evidence.get('image_width'), image_height=evidence.get('image_height'))
        display_frame = dict(frame_id=frame, timestamp=timestamp, frame_time_s=timestamp-start,
                             frame_end_time_s=end_time, image_url=image.get('image_url'),
                             width=image.get('image_width', 640), height=image.get('image_height', 360),
                             annotations=current) if exact else None
        camera = None
        if timeline.get('camera_position') is not None:
            camera = {**(timeline.get('camera') or {}), 'position': timeline['camera_position']}
        last_reliable = None
        if camera is None:
            for source_frame, (at, position) in reversed(list(zip(self.trajectory_frames, self.trajectory))):
                if at <= cutoff and position is not None:
                    last_reliable = dict(position=position, frame_id=source_frame,
                        time_s=at-start, age_s=max(0., cutoff-at), source='last_saved_reliable_pose')
                    break
        # An old run without persisted world poses has no exact camera history.
        # Never reconstruct it from held-out offline poses or local odometry.
        trajectory = [point for at, point in self.trajectory if at <= cutoff] if include_entities else []
        event_fields = ('event_id', 'entity_id', 'type', 'status', 'timestamp', 'before', 'after',
                        'description', 'category', 'observed_at', 'available_at')
        if self.inspection_focus:
            visible_ids = {row['entity_id'] for row in entities}
            events = [event for event in events if event['entity_id'] in visible_ids]
        visible_changes = {row['entity_id'] for row in entities if row['has_change']}
        result = dict(run_id=self.run_id, frame=display_frame, exact_frame=exact, requested_frame_id=frame,
                    entities=entities, events=[{key: event[key] for key in event_fields if key in event}
                                              for event in events[-100:]], camera=camera,
                    last_reliable_camera=last_reliable, trajectory=trajectory,
                    refined_camera=self.refined_camera(frame,axes),
                    localization=localization or {}, map_axes=axes,
                    coordinate_frame=self.stat.get('coordinate_frame'),
                    counts=dict(entities=len(entities), observations=sum(row['observation_count'] for row in entities),
                                localized_entities=sum(row.get('position') is not None for row in entities),
                                pending_semantics=sum(not row['has_description'] for row in entities),
                                change_entities=len(visible_changes), annotations=len(current),
                                semantic_revisions=len(self.revisions)),
                    semantic_mode='final_saved_description',
                    entity_scope='observed_through_source_time' if include_entities else 'frame_only')
        result['camera_estimate'] = self.motion_display(axes)[0].get(frame) if exact and camera is None else None
        if include_entities and self.inspection_focus:
            result['entity_groups'] = self.groups(cutoff)
        if self.inspection_focus:
            result['focus_policy'] = inspection_policy_metadata()
            result['focus_policy']['counts'] = {
                'annotations': dict(raw=len(current_rows), visible=len(current), hidden=len(current_rows)-len(current)),
            }
            result['focus_policy']['hidden_reasons'] = {'annotations': dict(hidden_annotation_reasons)}
            if include_entities:
                result['focus_policy']['counts']['entities'] = dict(
                    raw=len(raw_entity_ids), visible=len(entities), hidden=len(raw_entity_ids)-len(entities))
                result['focus_policy']['hidden_reasons']['entities'] = dict(hidden_entity_reasons)
        if not include_entities:
            for key in ('entities', 'events', 'trajectory'):
                result.pop(key)
            result['counts'] = dict(annotations=len(current), semantic_revisions=len(self.revisions))
        return result

    def groups(self, cutoff=float('inf')):
        from .entity_groups import GroupIndex, project_group
        if self.group_index is None:
            self.group_index=GroupIndex(self)
        return [p for g in self.group_index.refresh() if (p:=project_group(g,cutoff)) is not None]

    def history(self, entity_id, *, start=0.):
        canonical = self.canonical(str(entity_id))
        identifiers = [eid for eid in self.entity_rows if self.canonical(eid) == canonical]
        if not identifiers:
            raise KeyError(entity_id)
        marks = ','.join('?' for _ in identifiers)
        with closing(self._connect()) as db:
            db.execute('BEGIN')
            record = db.execute('SELECT data FROM online_entities WHERE entity_id=?', (canonical,)).fetchone()
            entity = json.loads(record[0]) if record else {}
            observations = []
            for row in db.execute('SELECT observation_id,data,association FROM online_observations WHERE entity_id IN ('+marks+') AND session_id=? ORDER BY timestamp,observation_id', [*identifiers, self.session]):
                source = json.loads(row['data'])
                source.update(observation_id=row['observation_id'], association=json.loads(row['association']))
                source = self.described(source)
                if not self.visible(source) and source.get('inspection_reason') != 'invalid_visual_evidence':
                    continue
                source.pop('embedding', None)
                source['source_time_s'] = float(source['timestamp'])-start
                source['overlay_frame'] = self.frame_evidence(source)
                observations.append(source)
        if self.inspection_focus and not observations:
            raise KeyError(entity_id)
        revisions = []
        for revision in self.revisions:
            if self.canonical(revision['entity_id']) != canonical:
                continue
            if self.inspection_focus and not inspection_fields(revision)['inspection_visible']:
                continue
            revision = deepcopy(revision)
            revision['source_time_s'] = float(revision['observed_at'])-start
            revision['available_time_s'] = float(revision['available_at'])-start
            # Revision evidence is its selected source image, never latest RGB.
            evidence = revision.get('evidence', {})
            revision['overlay_frame'] = self.frame_evidence(dict(revision, timestamp=revision['observed_at'],
                frame_id=evidence.get('source_frame_id', evidence.get('frame_id'))), final_description=False)
            revisions.append(revision)
        frames = [row['overlay_frame'] for row in observations if row['overlay_frame']]
        if observations:
            visible = observations[-1]
            entity = {**entity, **{key: value for key, value in visible.items() if key not in {'overlay_frame', 'evidence', 'association'}}}
        result = dict(entity=_present(entity), observations=observations, states=observations,
                    events=[event for event in self.events if self.canonical(event['entity_id']) == canonical],
                    aliases=[dict(alias_id=old, entity_id=target) for old, target in self.aliases.items() if self.canonical(old) == canonical],
                    semantic_revisions=revisions, requested_entity_id=entity_id, evidence_frames=frames,
                    first_evidence_frame=frames[0] if frames else None,
                    latest_evidence_frame=frames[-1] if frames else None,
                    run_id=self.run_id, history_scope='current_run_only', semantic_mode='final_saved_description')
        from .memory_presentation import observation_segments
        result['observation_segments'] = observation_segments(observations)
        if self.inspection_focus:
            result['entity_groups'] = [g for g in self.groups() if canonical in g['member_entity_ids']]
            result['group_database'] = str(self.folder/'entity-groups.sqlite3')
        presented = result['entity']
        kind = presentation_fields(presented)['display_category']
        person = kind in {'person', 'pedestrian'}
        session_local = (presented.get('identity_policy') == 'session_local'
                         or kind in {'person', 'pedestrian', 'vehicle', 'car', 'truck', 'motorcycle', 'bicycle'})
        noun = '行人' if person else '物体'
        result['identity_info'] = dict(
            record_id=canonical, record_short_id=canonical[-8:],
            track_ids=sorted({str(row['track_id']) for row in observations if row.get('track_id') is not None}),
            identity_scope='session_local_track' if session_local else 'mapped_entity_record',
            physical_identity_verified=False,
            explanation='这是系统分配的观测／跟踪记录编号，不是已验证的真实身份。同一'+noun+
                        '可能因重复分割或跟踪中断形成多条记录；不能把记录数当作'+('人数。' if person else '实物数量。'))
        if self.inspection_focus:
            result['focus_policy'] = inspection_policy_metadata()
            quality = result['entity'].get('evidence_quality')
            result['entity'].update(inspection_fields(result['entity']))
            if quality and quality['status'] == 'rejected':
                result['entity'].update(inspection_visible=False, inspection_reason='invalid_visual_evidence')
            result['entity'].update(display_name=result['entity']['inspection_name'],
                                    display_category=result['entity']['inspection_category'])
        return result


class RawComparison:
    """Configured old/new RGB-D result viewer; all methods are read-only."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.raw = self.folder if self.folder.name == 'raw-stream' else self.folder/'raw-stream'
        self.lock = threading.RLock()
        self.archives = {}
        self.source_signature = None
        self.timestamps = []
        self.config = {}
        self.raw_config = {}
        self.manifest = {}
        self.playback_cache = OrderedDict()
        self.geometry_signature = None
        self.geometry_revision = None

    def _refresh(self):
        self.config = _json_file(self.raw/'comparison.json')
        self.raw_config = _json_file(self.raw/'config.json')
        self.manifest = _json_file(self.raw.parent/'manifest.json')
        self.session = str(self.config.get('session_id', self.raw_config.get('query_session', self.manifest.get('session_id', ''))))
        dataset = self.config.get('source_dataset', self.raw_config.get('query_dataset'))
        timestamp_path = Path(dataset)/'timestamps.json' if dataset else None
        signature = (str(timestamp_path), timestamp_path.stat().st_mtime_ns if timestamp_path and timestamp_path.exists() else None)
        if signature != self.source_signature:
            self.timestamps = [float(value) for value in _json_file(timestamp_path, [])] if timestamp_path else []
            self.source_signature = signature
        for side, key, fallback in [('old', 'baseline_run', 'final-full-5935'), ('new', 'native_run', None)]:
            run_id = self.config.get(key, fallback)
            if run_id:
                old = self.archives.get(side)
                if old is None or old.run_id != run_id:
                    self.archives[side] = _RunArchive(self.raw, run_id, self.session, inspection_focus=side == 'new')
                self.archives[side].refresh()
            else:
                self.archives.pop(side, None)
        geometry_path = Path(self.config['geometry_revision']) if self.config.get('geometry_revision') else None
        signature = (str(geometry_path), geometry_path.stat().st_mtime_ns) if geometry_path and geometry_path.is_file() else None
        if signature != self.geometry_signature:
            revision = _json_file(geometry_path) if signature else None
            if revision and (revision.get('source_run') != self.config.get('native_run') or revision.get('source_session') != self.session):
                raise ValueError('geometry revision does not belong to the selected source run/session')
            if revision:
                revision['_frames'] = {int(row['frame_id']):row for row in revision['frames']}
            self.geometry_revision = revision
            self.geometry_signature = signature
            self.playback_cache.clear()
        if 'new' in self.archives:
            self.archives['new'].geometry_revision = self.geometry_revision
            self.archives['new'].geometry_signature = self.geometry_signature
        if not self.timestamps:
            times = {frame: at for archive in self.archives.values() for frame, at in archive.frame_times.items()}
            self.timestamps = [times[key] for key in sorted(times)]
        self.start = self.timestamps[0] if self.timestamps else 0.
        self.duration = self.timestamps[-1]-self.start if self.timestamps else 0.
        self.axes = self.raw_config.get('map_axes', [0, 1])

    def _status(self):
        video = self.manifest.get('video', {})
        sync = self.manifest.get('video_sync', {})
        dimensions = self.config.get('input_resolution', [640, 360])
        runs = {}
        for side, label in [('old', 'Grounding DINO Tiny · 八类检测'), ('new', 'DAAAM 原生选帧 + DAM-3B')]:
            archive = self.archives.get(side)
            row = archive.metadata(self.start, len(self.timestamps)) if archive else dict(status='pending', processed_frames=0,
                total_frames=len(self.timestamps), available_until=0., metrics={}, accuracy_validated=False)
            runs[side] = dict(row, label=label)
        coverage = sync.get('last_video_source_timestamp', self.start+self.duration)-self.start
        return dict(session_id=self.session, duration=self.duration, total_frames=len(self.timestamps),
                    start_timestamp=self.start, source_start_timestamp=self.start,
                    video=dict(src=video.get('url', '/video'), session_id=self.session,
                               duration=video.get('duration_s', self.duration), coverage_until=coverage,
                               width=dimensions[0], height=dimensions[1]), runs=runs,
                    coordinate_frame=self.config.get('coordinate_frame', self.raw_config.get('coordinate_frame')),
                    map_axes=self.axes, semantic_mode='final_saved_description', read_only=True,
                    display_source_encoding='jpeg82', model_input_encoding='PNG',
                    comparison_scope=self.config.get('comparison_scope'), accuracy_validated=False,
                    limitations=['描述为本轮最终保存结果，附源帧与返回时间，不代表当帧实时已知。',
                                 '数量是观测、跟踪与描述统计，未经人工标注，不能作为识别准确率。'])

    def status(self):
        with self.lock:
            self._refresh()
            return self._status()

    meta = status

    @staticmethod
    def _chunk_size(value):
        size = int(value)
        if size != value or not 1 <= size <= 600:
            raise ValueError('playback chunk size must be an integer between 1 and 600')
        return size

    def playback_manifest(self, chunk_size=300):
        """Small source-clock index and complete trajectories; no frame queries.

        Encoded-video PTS are intentionally not inferred here.  The server adds
        them from its verified video encoding receipt before serving this index.
        """
        with self.lock:
            self._refresh()
            size = self._chunk_size(chunk_size)
            timeline = [dict(frame_id=frame, time=timestamp-self.start,
                             end=self.timestamps[frame+1]-self.start
                             if frame+1 < len(self.timestamps) else self.duration+.1)
                        for frame, timestamp in enumerate(self.timestamps)]
            runs = {}
            for side in ['old', 'new']:
                archive = self.archives.get(side)
                trajectory = []
                if archive:
                    trajectory = [dict(frame_id=frame, time=at-self.start, position=point)
                                  for frame, (at, point) in zip(archive.trajectory_frames, archive.trajectory)]
                estimates, summary = archive.motion_display(self.axes) if archive else ({}, {})
                from .replay_odometry import trajectory_discontinuities
                display_trajectory = [dict(row, position=row['position'] if row['position'] is not None else
                    estimates.get(row['frame_id'],{}).get('position'), estimated=row['frame_id'] in estimates)
                    for row in trajectory]
                runs[side] = dict(run_id=archive.run_id if archive else None, trajectory=trajectory,
                                  pose_available=any(row['position'] is not None for row in trajectory),
                                  camera_estimates=list(estimates.values()), motion_summary=summary,
                                  display_trajectory=display_trajectory,
                                  trajectory_discontinuities=trajectory_discontinuities(display_trajectory))
                if archive and archive.geometry_revision:
                    revision = archive.geometry_revision
                    cameras = [archive.refined_camera(row['frame_id'],self.axes) for row in revision['frames']]
                    runs[side]['geometry_revision'] = dict(report=revision['report'], future_frames_used=True,
                        method='retrospective_rgbd_pose_graph', cameras=[c for c in cameras if c])
                    runs[side]['refined_trajectory'] = [dict(frame_id=row['frame_id'],time=row['time'],
                        position=camera['position'] if camera else None) for row,camera in zip(revision['frames'],cameras)]
                    runs[side]['refined_trajectory_discontinuities'] = trajectory_discontinuities(runs[side]['refined_trajectory'])
            return dict(version=1, session_id=self.session, source_clock='sensor_elapsed_s',
                        duration=self.duration, total_frames=len(self.timestamps),
                        source_start_timestamp=self.start, map_axes=self.axes,
                        coordinate_frame=self.config.get('coordinate_frame', self.raw_config.get('coordinate_frame')),
                        timeline=timeline, runs=runs, chunk_size=size,
                        chunks=[dict(start_frame=frame, count=min(size, len(self.timestamps)-frame))
                                for frame in range(0, len(self.timestamps), size)],
                        semantic_mode='final_saved_description', read_only=True)

    def playback_chunk(self, start_frame=0, count=300):
        """Return source-aligned overlays without reconstructing map/entity lists."""
        with self.lock:
            self._refresh()
            first = int(start_frame)
            if first != start_frame or not 0 <= first < len(self.timestamps):
                raise ValueError('playback start frame is outside the source timeline')
            size = self._chunk_size(count)
            last = min(first+size, len(self.timestamps))
            signature = tuple((side, archive.run_id, archive.frame_frontier, archive.observation_frontier,
                               archive.semantic_frontier, archive.event_frontier, archive.timeline_frontier)
                              for side, archive in sorted(self.archives.items()))
            cache_key = (self.source_signature, signature, first, last, tuple(self.axes))
            if cache_key in self.playback_cache:
                self.playback_cache.move_to_end(cache_key)
                return deepcopy(self.playback_cache[cache_key])
            per_run = {}
            for side in ['old', 'new']:
                archive = self.archives.get(side)
                if archive and archive.session:
                    per_run[side] = archive.playback(first, last, self.timestamps, self.start, self.duration, self.axes)
            dimensions = self.config.get('input_resolution', [640, 360])
            frames = []
            for offset, frame in enumerate(range(first, last)):
                timestamp = self.timestamps[frame]
                end = self.timestamps[frame+1]-self.start if frame+1 < len(self.timestamps) else self.duration+.1
                runs = {side: per_run[side][offset] if side in per_run else dict(
                    frame=None, exact_frame=False, requested_frame_id=frame, camera=None, localization={},
                    counts={}, entity_scope='frame_only') for side in ['old', 'new']}
                frames.append(dict(frame_id=frame, time=timestamp-self.start, timestamp=timestamp,
                                   frame_time_s=timestamp-self.start, frame_end_time_s=end, runs=runs,
                                   source_frame=dict(frame_id=frame, timestamp=timestamp,
                                       frame_time_s=timestamp-self.start, frame_end_time_s=end,
                                       image_url='/comparison-source/'+str(frame)+'?'+urlencode({'session': self.session}),
                                       width=dimensions[0], height=dimensions[1])))
            result = dict(version=1, session_id=self.session, start_frame=first, count=len(frames),
                          next_start_frame=last if last < len(self.timestamps) else None,
                          total_frames=len(self.timestamps), frames=frames, entity_scope='frame_only',
                          semantic_mode='final_saved_description', source_clock='sensor_elapsed_s')
            # Obsolete live-run snapshots cannot be reused after new frames or
            # asynchronous captions arrive. Bound retention to eight chunks.
            self.playback_cache = OrderedDict((key, value) for key, value in self.playback_cache.items()
                                             if key[1] == signature)
            self.playback_cache[cache_key] = result
            while len(self.playback_cache) > 8:
                self.playback_cache.popitem(last=False)
            return deepcopy(result)

    def source_image(self, frame_id):
        """Return only a configured source RGB frame; never accept a path input."""
        with self.lock:
            self._refresh()
            frame = int(frame_id)
            if str(frame_id) != str(frame) or not 0 <= frame < len(self.timestamps):
                raise KeyError(frame_id)
            dataset = self.config.get('source_dataset', self.raw_config.get('query_dataset'))
            if not dataset:
                raise KeyError(frame_id)
            directory = (Path(dataset)/'rgb').resolve()
            image = (directory/f'{frame:06d}.png').resolve()
            if image.parent != directory or not image.is_file():
                raise KeyError(frame_id)
            return image

    def state(self, time=0., include_entities=True):
        with self.lock:
            self._refresh()
            at = min(max(_finite_time(time), 0.), self.duration)
            frame = max(0, bisect_right(self.timestamps, self.start+at)-1)
            timestamp = self.timestamps[frame] if self.timestamps else self.start
            end = self.timestamps[frame+1]-self.start if frame+1 < len(self.timestamps) else self.duration+.1
            runs = {}
            for side in ['old', 'new']:
                archive = self.archives.get(side)
                runs[side] = archive.state(frame, timestamp, self.start, end, self.axes, include_entities=include_entities) if archive and archive.session else dict(
                    frame=None, exact_frame=False, requested_frame_id=frame, entities=[], events=[], camera=None,
                    trajectory=[], localization={}, counts={})
                if not include_entities:
                    for key in ('entities', 'events', 'trajectory'):
                        runs[side].pop(key, None)
                    runs[side]['entity_scope'] = 'frame_only'
            coverage = self.manifest.get('video_sync', {}).get('last_video_source_timestamp', self.start+self.duration)-self.start
            dimensions = self.config.get('input_resolution', [640, 360])
            source = dict(frame_id=frame, timestamp=timestamp, frame_time_s=timestamp-self.start,
                          frame_end_time_s=end, image_url='/comparison-source/'+str(frame)+'?'+urlencode({'session':self.session}),
                          width=dimensions[0], height=dimensions[1])
            return dict(time=at, frame_id=frame, timestamp=timestamp, frame_time_s=timestamp-self.start,
                        frame_end_time_s=end, runs=runs, semantic_mode='final_saved_description',
                        source_frame=source, video_covered=timestamp-self.start <= coverage,
                        entity_scope='observed_through_source_time' if include_entities else 'frame_only',
                        coordinate_frame=self.config.get('coordinate_frame', self.raw_config.get('coordinate_frame')),
                        map_axes=self.axes, duration=self.duration)

    def history(self, run, entity_id):
        with self.lock:
            self._refresh()
            archive = self.archives.get(str(run))
            if archive is None:
                archive = next((item for item in self.archives.values() if item.run_id == str(run)), None)
            if archive is None or archive.session is None:
                raise KeyError(run)
            return archive.history(entity_id, start=self.start)
