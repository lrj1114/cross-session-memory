"""Bind asynchronous native DAAAM captions to immutable RGB-D observations."""
import json
import math

from .entity_labels import presentation_fields
from .evidence_quality import assess_crop


class RawSemanticBridge:
    def __init__(self, stream, memory, session_id, evidence_dir, *, image_saver):
        self.stream, self.memory = stream, memory
        self.session_id, self.evidence_dir = session_id, evidence_dir
        self.image_saver = image_saver
        self.labels = {}
        self.applied = self.rejected = 0
        self.last_error = None

    def annotate(self, observations):
        """Carry a returned caption forward without inventing another caption."""
        for observation in observations:
            label = self.labels.get(str(observation.get('track_id')))
            if label:
                observation.update(description=label['description'], category=label['category'])
                observation['attributes'] = {**observation.get('attributes', {}),
                    'semantic_status':'dam_description_unverified'}
                observation['evidence'] = {**observation.get('evidence', {}),
                    'semantic_method':'daaam_native_dam',
                    'semantic_source_frame_id':label['frame_id'],
                    'semantic_observed_at':label['observed_at'],
                    'semantic_available_at':label['available_at'],
                    'semantic_revision_id':label['revision_id'],
                    'semantic_source_evidence':label.get('semantic_source_evidence', {}),
                    'identity_policy':label.get('identity_policy','persistent')}

    def submit(self, rgb, tracks, frame_id, timestamp):
        return self.stream.submit(rgb, tracks, frame_id, timestamp)

    def apply(self, updates, available_at):
        results = []
        for update in updates:
            try:
                track = str(update['track_id'])
                frame, observed = int(update['frame_id']), float(update['observed_at'])
                if not math.isfinite(observed) or observed > available_at+1e-6:
                    raise ValueError('caption source lies beyond the received sensor frontier')
                # Require the exact source track/frame, not a nearby/latest
                # entity or another observation with an earlier timestamp.
                row = self.memory.db.execute("""SELECT observation_id,data FROM online_observations
                    WHERE session_id=? AND frame_id=? AND json_extract(data,'$.track_id')=?""",
                    (self.session_id, frame, track)).fetchone()
                if row is None or abs(json.loads(row[1])['timestamp']-observed) > 1e-6:
                    raise ValueError('caption has no exact recorded source track/frame/time')
                source = json.loads(row[1])
                description = str(update['description']).strip()
                if not description:
                    raise ValueError('empty DAM description')
                rgb = update['source_rgb']
                if tuple(rgb.shape[:2]) != (source['evidence']['image_height'], source['evidence']['image_width']):
                    raise ValueError('caption source image dimensions differ from observation')
                path, key = self.image_saver(self.evidence_dir, rgb)
                if key != source['evidence']['sha256']:
                    raise ValueError('caption source image differs from immutable RGB evidence')
                box = list(update['bbox'])
                if box != source['evidence']['bbox']:
                    raise ValueError('caption source mask box differs from immutable observation')
                quality = assess_crop(rgb, box)
                if quality['status'] == 'rejected':
                    # A delayed caption cannot promote unusable pixels to a
                    # named entity. Keep the reason in the existing audit table.
                    with self.memory.db:
                        self.memory.db.execute('INSERT OR IGNORE INTO online_deferred_observations VALUES (?,?,?,?,?,?,?)',
                            ('quality-caption-'+row[0], self.session_id, str(frame), observed, 'all',
                             'invalid_caption_source', json.dumps(dict(source_observation_id=row[0],
                                description=description, evidence_quality=quality), ensure_ascii=False)))
                    raise ValueError('unusable caption source: '+quality['explanation'])
                fields = presentation_fields({'category':'other','description':description})
                category = fields['display_category']
                if category == 'unclassified':
                    category = 'unknown'
                evidence = {**source['evidence'], **update.get('metadata', {}),
                    'rgb_path':str(path), 'sha256':key, 'frame_id':frame, 'observed_at':observed,
                    'completed_wall_at':update.get('metadata', {}).get('description_generated_at'),
                    'bbox':box, 'bbox_format':'xyxy', 'source_observation_id':row[0],
                    'semantic_backend':'daaam_native_dam', 'semantic_method':'daaam_native_dam',
                    'semantic_status':'dam_description_unverified', 'identity_confirmed':False,
                    'evidence_quality':quality}
                if category in {'person','vehicle','motorcycle','bicycle'}:
                    evidence['identity_policy'] = 'session_local'
                result = self.memory.revise_semantics(self.session_id, track, description, category,
                    observed, available_at, evidence)
                if result.get('status') == 'track_not_found':
                    raise ValueError('caption track no longer exists')
                if result.get('current_applied'):
                    self.labels[track] = dict(description=description, category=category, frame_id=frame,
                        observed_at=observed, available_at=available_at, revision_id=result['revision_id'],
                        semantic_source_evidence={key: evidence.get(key) for key in
                            ('frame_id', 'mask_area', 'bbox', 'image_width', 'image_height')},
                        identity_policy=evidence.get('identity_policy','persistent'))
                    self.labels[track]['available_at'] = result['available_at']
                self.applied += 1
                results.append(result)
            except (KeyError, TypeError, ValueError) as error:
                self.rejected += 1
                self.last_error = str(error)
        return results

    def poll(self, available_at):
        return self.apply(self.stream.poll(), available_at)

    def status(self):
        stats = dict(self.stream.stats)
        return dict(stats, backend='daaam_native_dam', enabled=True,
                    applied=self.applied, rejected=self.rejected,
                    errors=stats.get('failed', 0)+self.rejected,
                    last_error=self.last_error or stats.get('error') or stats.get('last_error'))
