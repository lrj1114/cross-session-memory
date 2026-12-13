"""Read-only bridge from a replay track to archived entity and event evidence.

A source correspondence never upgrades a cross-session retrieval candidate to
physical identity. Candidate edges are direct only; they are not traversed.
"""
from collections import OrderedDict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np


def _caption(value):
    return ' '.join(str(value or '').lower().split()).rstrip('.')


def _signature(rows, frame_key, time_key):
    return tuple(sorted((int(r[frame_key]), round(float(r[time_key])*1e6)) for r in rows))


class EntityHistory:
    def __init__(self, episodes, comparison=None):
        self.episodes = episodes
        self.comparison = comparison
        self.cache = OrderedDict()

    def _connect(self):
        return sqlite3.connect(Path(self.episodes.database).as_uri()+'?mode=ro', uri=True)

    @staticmethod
    def _tables(db):
        return {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}

    def _observation(self, o):
        s = self.episodes.sessions[o['session_id']]
        return dict(id=o['id'], entity_id=o['entity_id'], session_id=o['session_id'],
            episode_number=list(self.episodes.sessions).index(o['session_id'])+1,
            name=self.episodes._name(o), description=o.get('description', ''),
            first=o['first'], last=o['last'], sample_count=len(o.get('samples', [])),
            representative_frame=o.get('representative_frame'),
            image_url='/api/episodes/evidence/'+o['id'],
            archive_url='/episode-history.html?session='+o['session_id']+'&time='+str(o['last']-s['first'])+'&observation='+o['id'],
            identity_confirmed=bool(o.get('identity_confirmed')), source_id=o.get('source_id'))

    def _bridge(self, history, session, dataset):
        rows = history.get('observations', [])
        result = dict(status='unmatched', observation_id=None, physical_identity_confirmed=False,
                      reason='本运行记录尚未对应到历史库；这不表示此前没有出现。')
        if len(rows)<3 or not dataset:
            return result
        signature = _signature(rows, 'frame_id', 'timestamp')
        description = _caption(history.get('entity', {}).get('description'))
        matches = [o for o in self.episodes.observations.values()
                   if o['session_id']==session and o.get('samples') and description
                   and _caption(o.get('description'))==description
                   and _signature(o['samples'], 'frame', 'time')==signature]
        if len(matches)!=1:
            if len(matches)>1:
                result.update(status='ambiguous', reason='多条历史记录具有相同来源签名，暂不自动关联。')
            return result
        o = matches[0]
        frame = o.get('representative_frame')
        row = next((r for r in rows if int(r['frame_id'])==frame), None)
        if row is None or not o.get('rgb_path'):
            return result
        original, archived = Path(dataset)/'rgb'/f'{frame:06d}.png', Path(o['rgb_path'])
        if not original.is_file() or not archived.is_file():
            return result
        digest = hashlib.sha256(original.read_bytes()).hexdigest()
        if digest != hashlib.sha256(archived.read_bytes()).hexdigest():
            return result
        # A whole image hash alone cannot distinguish adjacent objects. Also
        # require the archived native centroid to project into this track's box.
        ev = row.get('evidence', {})
        box = ev.get('bbox_xyxy') or (ev.get('bbox') if ev.get('bbox_format')=='xyxy' else None)
        if not box or len(box)!=4 or o.get('position') is None:
            return result
        try:
            source, stamps, poses = self.episodes._track(session)
            if abs(float(stamps[frame])-float(row['timestamp']))>1e-6:
                return result
            k = np.asarray(json.loads((source/'camera_info.json').read_text())['intrinsics'])
            q = np.linalg.solve(poses[frame], np.r_[o['position'], 1.])[:3]
            pixel = k@q
            pixel = pixel[:2]/pixel[2]
            if q[2]<=0 or not (box[0]<=pixel[0]<=box[2] and box[1]<=pixel[1]<=box[3]):
                return result
        except (OSError, ValueError, IndexError, KeyError, np.linalg.LinAlgError):
            return result
        return dict(status='source_correspondence', observation_id=o['id'],
            physical_identity_confirmed=False, sample_count=len(signature),
            representative_frame=frame, source_rgb_sha256=digest,
            projected_pixel=pixel.tolist(), current_bbox=list(box),
            basis='unique_exact_frame_timestamp_sequence_and_caption; exact_rgb_sha256; native_centroid_inside_current_bbox',
            reason='已核对本期同源归档：逐帧时间、描述、源图及框内投影对应。此对应不证明跨期实物身份。')

    @staticmethod
    def _event(e, origin):
        typ = e.get('type') or e.get('status')
        labels = dict(first_observed='首次归档观测', identity_quarantined='建立本期跟踪记录 · 身份待确认',
                      semantic_updated='DAM 描述写入', reobserved='再次观测',
                      entity_created='建立实体记录', native_motion='原生轨迹位移线索')
        lifecycle = typ in {'first_observed','identity_quarantined','semantic_updated','entity_created'}
        sha = e.get('evidence', {}).get('sha256', '')
        image_url = '/raw-evidence/'+sha if len(sha)==64 and all(c in '0123456789abcdef' for c in sha) else None
        return dict(id=e.get('id') or e.get('event_id'), type=typ, image_url=image_url,
            label=e.get('label') or labels.get(typ, typ), status=e.get('status'),
            kind='memory_operation' if lifecycle else 'change_candidate' if str(e.get('id','')).startswith('transition-') else 'observation_episode',
            start=e.get('start', e.get('observed_at', e.get('timestamp'))),
            end=e.get('end', e.get('observed_at', e.get('timestamp'))),
            available_at=e.get('available_at'), origin=origin,
            model_completed_wall_at=e.get('evidence', {}).get('completed_wall_at'),
            reason=e.get('reason') or e.get('description'),
            observation_ids=list(dict.fromkeys([v for v in e.get('observation_ids', [])+
                [e.get('source_observation_id'),e.get('target_observation_id'),e.get('observation_id')] if v])),
            physical_change_confirmed=False)

    def _archive(self, observation_id):
        obs = self.episodes.observations
        if observation_id not in obs:
            raise KeyError(observation_id)
        anchor = obs[observation_id]
        with closing(self._connect()) as db:
            tables = self._tables(db)
            entity = {}
            if 'entities' in tables:
                r = db.execute('SELECT payload FROM entities WHERE id=?', (anchor['entity_id'],)).fetchone()
                entity = json.loads(r[0]) if r else {}
            group = [o for o in obs.values() if o['entity_id']==anchor['entity_id'] and o['id']!=observation_id]
            confirmed = [anchor]+[o for o in group if entity.get('identity_confirmed') and o.get('identity_confirmed')]
            provisional = [o for o in group if o not in confirmed]
            ids = {o['id'] for o in confirmed}
            candidates = []
            if 'identity_candidates' in tables:
                edges = [json.loads(r[0]) for r in db.execute(
                    'SELECT payload FROM identity_candidates WHERE source_id=? OR target_id=?', (observation_id, observation_id))]
                for edge in edges:
                    other = edge['target_id'] if edge['source_id']==observation_id else edge['source_id']
                    if other not in obs or other in ids:
                        continue
                    candidates.append(dict(observation=self._observation(obs[other]),
                        link={k:edge.get(k) for k in ('id','status','score','distance_m','text_similarity','image_cosine','size_similarity','reason','mutual_best')},
                        identity_confirmed=False))
            events = []
            for e in self.episodes.events:
                refs = set(e.get('observation_ids', [])+[e.get('source_observation_id'),e.get('target_observation_id')])
                if refs & ids:
                    events.append(self._event(e, 'historical_archive'))
            if 'changes' in tables:
                for r in db.execute('SELECT payload FROM changes WHERE entity_id=?', (anchor['entity_id'],)):
                    e = json.loads(r[0])
                    if e.get('source_observation_id') in ids or e.get('target_observation_id') in ids:
                        events.append(self._event(e, 'historical_archive'))
        candidates.sort(key=lambda c:(c['observation']['first'], c['observation']['id']))
        return dict(anchor=self._observation(anchor),
            confirmed_history=[self._observation(o) for o in sorted(confirmed,key=lambda o:o['first'])],
            archive_group_candidates=[self._observation(o) for o in provisional],
            unverified_candidates=candidates, events=events,
            counts=dict(confirmed_cross_episode_sessions=len({o['session_id'] for o in confirmed if o['session_id']!=anchor['session_id']}),
                candidate_records=len(candidates), candidate_sessions=len({c['observation']['session_id'] for c in candidates}),
                archive_group_unverified=len(provisional)),
            physical_identity_confirmed=bool(entity.get('identity_confirmed')))

    def archive(self, observation_id):
        with self.episodes.lock:
            self.episodes._load()
            result = self._archive(observation_id)
            result.update(scope='full_archive', source_bridge=None,
                episode_events_url='/episode-history.html?session='+result['anchor']['session_id']+'&time=end&focus=events&kind=all',
                note='跨期候选仅供对照，未归入该实体历史；观测和描述更新不等于物理变化。')
            return result

    def replay(self, run, entity_id):
        history = self.comparison.history(run, entity_id)
        with self.comparison.lock:
            dataset = self.comparison.config.get('source_dataset') or self.comparison.raw_config.get('query_dataset')
            session = self.comparison.session
        key = (history['run_id'],entity_id,len(history['observations']),len(history.get('semantic_revisions', [])),
               history.get('entity', {}).get('description'))
        with self.episodes.lock:
            self.episodes._load()
            if key in self.cache:
                return self.cache[key]
            bridge = self._bridge(history, session, dataset)
            result = self._archive(bridge['observation_id']) if bridge.get('observation_id') else dict(
                anchor=None, confirmed_history=[],archive_group_candidates=[], unverified_candidates=[],events=[],
                counts=dict(confirmed_cross_episode_sessions=0,candidate_records=0,candidate_sessions=0,archive_group_unverified=0),
                physical_identity_confirmed=False)
            result['events'] += [self._event(e, 'current_dam_run') for e in history.get('events', [])]
            result['events'] = sorted({e['id']:e for e in result['events']}.values(),key=lambda e:e['end'] or 0)
            result.update(source_bridge=bridge, scope='full_archive', run_id=history['run_id'],
                requested_entity_id=entity_id, session_id=session,
                episode_events_url='/episode-history.html?session='+session+'&time=end&focus=events&kind=all',
                note='展示整份归档，可能包含当前播放时刻之后的证据。跨期候选尚未确认同一实物，不计入确认历史，也不沿候选传递关联。')
            self.cache[key] = result
            while len(self.cache)>100:
                self.cache.popitem(last=False)
            return result
