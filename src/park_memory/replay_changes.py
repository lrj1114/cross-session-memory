"""Presentation-only current-video observations and evidence-backed differences."""
from bisect import bisect_right
from copy import deepcopy
import gzip
import json
import sqlite3

from .online import _id
from .entity_labels import presentation_fields, classify_safety

CHANGE_TYPES = {'position_difference', 'description_difference', 'appearance_difference',
                'appearance_changed', 'count_changed', 'moved', 'movement', 'state_changed'}


def is_change(event, session):
    return (event.get('session_id') == session and (event.get('type') in CHANGE_TYPES or str(event.get('type','')).startswith('attribute_difference:'))
            and event.get('before') is not None and event.get('after') is not None
            and event['before'] != event['after'] and event.get('status') not in {'rejected', 'dismissed'})


class ReplayChanges:
    def __init__(self, archive, controller):
        self.session = controller.manifest['session_id']
        self.start = controller.manifest.get('start_timestamp', 0.)
        self.events = {}
        assigned = set()
        with sqlite3.connect(archive.resolve().as_uri()+'?mode=ro', uri=True) as db:
            for (blob,) in db.execute('SELECT data FROM histories'):
                history = json.loads(gzip.decompress(blob))
                for observation in history.get('observations', []):
                    if observation.get('session_id') == self.session:
                        assigned.add(observation['observation_id'])
                for event in history.get('events', []):
                    if is_change(event, self.session):
                        self.events.setdefault(event['entity_id'], {})[event['event_id']] = event
        self.events = {eid: sorted(events.values(), key=lambda e:e['timestamp']) for eid,events in self.events.items()}
        self.markers, self.histories, self.times = [], {}, []
        for packet in controller.packets:
            for i, observation in enumerate(packet.get('observations', [])):
                oid = _id('obs', str(packet['session_id']), str(packet['frame_id']), i)
                if oid in assigned:
                    continue
                eid = 'observation-' + oid.removeprefix('obs-')
                # Retained deferred input is displayed as a standalone sighting,
                # never promoted to a matched persistent identity.
                entity = dict(observation, entity_id=eid, position=None,
                    reported_position=observation.get('position'), identity_status='quarantined',
                    localization_status=packet.get('localization', {}).get('status', 'unlocalized'),
                    last_session_id=self.session, observation_count=1,
                    entity_source='unassociated_observation', display_status='本期观测 · 尚未关联身份',
                    first_seen=packet['timestamp'], last_seen=packet['timestamp'])
                entity.update(presentation_fields(entity));entity.update(classify_safety(entity))
                self.markers.append(entity);self.times.append(packet['timestamp']-self.start)
                obs = dict(observation, observation_id=oid, entity_id=eid, session_id=self.session,
                    frame_id=packet['frame_id'], timestamp=packet['timestamp'])
                frame = controller.overlay.history_frame(obs, replay_session_id=self.session, entity_id=eid)
                frames = []
                if frame:
                    # The allowed source image is already indexed in the prepared
                    # input; serving the saved run does not depend on a live cursor.
                    evidence = observation.get('evidence') or {}
                    import hashlib
                    from pathlib import Path
                    path = evidence.get('rgb_path') or evidence.get('image_path')
                    if path:
                        frame['image_url'] = '/saved-evidence/'+hashlib.sha256(str(Path(path).resolve()).encode()).hexdigest()[:24]
                        frames.append(frame)
                self.histories[eid] = dict(entity=entity, observations=[obs], states=[obs], events=[],
                    evidence_frames=frames, first_evidence_frame=frame, latest_evidence_frame=frame,
                    history_scope='current_video_unassociated_observation')

    def history(self, eid):
        return deepcopy(self.histories[eid])

    def decorate(self, state):
        at = state['replay']['time']
        ids = set(state['replay'].get('active_entity_ids', []))
        entities = []
        highlights = {}
        for entity in state['entities']:
            eid = entity['entity_id']
            if entity.get('last_session_id') != self.session and eid not in ids:
                continue
            events = [e for e in self.events.get(eid, []) if e['timestamp'] <= self.start+at+1e-6]
            if events:
                highlights[eid] = events
            entities.append(dict(entity, change_events=events, has_change=bool(events),
                                 change_status='candidate' if any(e.get('status')=='candidate' for e in events) else 'recorded'))
        entities.extend(self.markers[:bisect_right(self.times, at+1e-6)])
        replay = dict(state['replay'], change_entity_ids=list(highlights),
                      change_events=[event for events in highlights.values() for event in events],
                      observation_only_count=bisect_right(self.times, at+1e-6),
                      entity_scope='observed_in_current_video_up_to_time')
        return {**state, 'entities':entities, 'replay':replay}
