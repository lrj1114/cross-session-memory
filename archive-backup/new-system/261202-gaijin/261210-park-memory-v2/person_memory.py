"""Opt-in face track admission with an anonymous ID and a local cold vector store."""
import argparse
import hashlib
import json
import math
import os
import re
import uuid
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from ledger import COLD, DB, connect, digest, json_text, position


def unit_vector(value):
    vector = np.asarray(value, dtype=np.float32)
    if vector.shape != (512,) or not np.isfinite(vector).all():
        raise ValueError('ArcFace samples must be finite 512-dimensional vectors')
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm < 1e-7:
        raise ValueError('ArcFace sample has an invalid norm')
    return vector / norm


def is_qualified(frame, blur_min):
    box = frame['face_bbox_2d']
    landmarks = frame['landmarks']
    if len(box) != 4 or not all(math.isfinite(x) for x in box):
        return False
    left, top, right, bottom = box
    angles = [frame['yaw_deg'], frame['pitch_deg']]
    sharpness = frame['laplacian_variance']
    visible = frame.get('landmarks_visible')
    return (
        right - left >= 64 and bottom - top >= 64 and
        np.asarray(landmarks).shape == (5, 2) and
        all(left <= x <= right and top <= y <= bottom for x, y in landmarks) and
        isinstance(visible, list) and len(visible) == 5 and all(value is True for value in visible) and
        all(math.isfinite(x) for x in angles) and abs(angles[0]) <= 30 and abs(angles[1]) <= 25 and
        math.isfinite(sharpness) and sharpness >= blur_min
    )


class ArcFace:
    """Load caller-supplied SCRFD, 3D-landmark and 512-D ArcFace ONNX models locally."""

    def __init__(self, directory):
        from insightface.app.common import Face
        from insightface.model_zoo import get_model
        from onnxruntime import SessionOptions

        models = {}
        options = SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        paths = {'detector': 'det_10g.onnx', 'pose': '1k3d68.onnx', 'recognition': 'w600k_r50.onnx'}
        for name, filename in paths.items():
            file = directory / filename
            if not file.is_file():
                raise FileNotFoundError(file)
            models[name] = get_model(str(file), providers=['CPUExecutionProvider'], sess_options=options)
            if models[name] is None:
                raise ValueError(f'Unrecognized ArcFace model artifact: {filename}')
        self.detector = models['detector']
        self.detector.prepare(ctx_id=-1, input_size=(640, 640), det_thresh=0.65)
        self.pose = models['pose']
        self.pose.prepare(ctx_id=-1)
        self.recognition = models['recognition']
        self.recognition.prepare(ctx_id=-1)
        self.Face = Face
        with (directory / paths['recognition']).open('rb') as stream:
            self.model_id = 'arcface:' + hashlib.file_digest(stream, 'sha256').hexdigest()

    def observe(self, image, visibility, blur_min, person_bbox=None):
        import cv2

        ox = oy = 0
        area = image
        if person_bbox is not None:
            left, top, right, bottom = [round(x) for x in person_bbox]
            ox, oy = max(0, left), max(0, top)
            area = image[oy:min(image.shape[0], top + round((bottom - top) * 0.55)),
                         ox:min(right, image.shape[1])]
        if area.shape[0] < 64 or area.shape[1] < 64:
            return None
        faces, landmarks = self.detector.detect(area, max_num=0)
        if len(faces) != 1 or landmarks is None:
            return None
        x1, y1, x2, y2, confidence = faces[0]
        if (min(x1, y1) < 1 or x2 >= area.shape[1] - 1 or y2 >= area.shape[0] - 1 or
                min(x2-x1, y2-y1) < 64):
            return None
        crop = area[int(y1):int(y2), int(x1):int(x2)]
        sharpness = cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()
        if sharpness < blur_min:
            return None
        face = self.Face(bbox=faces[0, :4], kps=landmarks[0], det_score=confidence)
        self.pose.get(area, face)
        if face.pose is None:
            return None
        pitch, yaw, _ = face.pose
        obs = {'face_bbox_2d': [float(x1)+ox, float(y1)+oy, float(x2)+ox, float(y2)+oy],
               'landmarks': (landmarks[0] + [ox, oy]).tolist(), 'landmarks_visible': visibility,
               'yaw_deg': float(yaw), 'pitch_deg': float(pitch), 'laplacian_variance': float(sharpness)}
        if is_qualified(obs, blur_min):
            obs['embedding'] = self.recognition.get(area, face)
            return obs
        return None


def prepare_tracks(payload, provider, cold_root, blur_min):
    import cv2

    from ledger import PROJECT, evidence_paths

    tracks = []
    for track in payload['tracks']:
        observed = []
        for frame in track['frames']:
            visibility = frame.get('landmarks_visible')
            if not isinstance(visibility, list) or len(visibility) != 5 or not all(value is True for value in visibility):
                continue
            path = PROJECT / evidence_paths([frame['image_path']])[0]
            if not path.resolve().is_relative_to((cold_root / payload['session_id'] / 'rgb').resolve()):
                raise ValueError('Person evidence must belong to the submitted session RGB directory')
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError('Could not read person frame')
            sample = provider.observe(image, visibility, blur_min, frame['person_bbox_2d'])
            if sample is not None:
                observed.append({**sample, 'frame': frame['frame'], 'position_m': frame['position_m']})
        tracks.append({'track_id': track['track_id'], 'frames': observed,
                       'event_ids': track.get('confirmed_event_ids', [])})
    return tracks


def load_vectors(root, session_id):
    array_path = root / session_id / 'face_emb.npy'
    if not array_path.exists():
        return np.empty((0, 512), dtype=np.float32)
    vectors = np.load(array_path, allow_pickle=False)
    if vectors.ndim != 2 or vectors.shape[1] != 512 or vectors.dtype != np.float32 or not np.isfinite(vectors).all():
        raise ValueError('The face vector store is invalid')
    return vectors


def write_vectors(root, sid, vectors):
    destination = root / sid / 'face_emb.npy'
    destination.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, prefix='.face-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.save(stream, vectors, allow_pickle=False)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def link_events(db, sid, eid, event_ids):
    for event_id in set(event_ids):
        event = db.execute('''SELECT entity_id,event_type FROM events WHERE event_id=? AND session_id=?
                              AND event_type IN ('human_object_interaction','human_activity')''', (event_id, sid)).fetchone()
        if event is None:
            raise ValueError('A confirmed person event must belong to the current session')
        db.execute("INSERT OR IGNORE INTO graph_edges VALUES(?,?,'PARTICIPATED_IN',?,1)", (eid, event_id, sid))
        if event['event_type'] == 'human_object_interaction' and event['entity_id'] and db.execute(
                "SELECT 1 FROM graph_edges WHERE src_id=? AND dst_id=? AND edge_type='INTERACTED_WITH'",
                (event_id, event['entity_id'])).fetchone():
            db.execute("INSERT OR IGNORE INTO graph_edges VALUES(?,?,'INTERACTED_WITH',?,1)", (eid, event['entity_id'], sid))


def ingest(sid, tracks, model_id, *, db_path=DB, cold_root=COLD, enabled=False, cosine_threshold=0.70, blur_min=100):
    if not enabled:
        raise ValueError('Person entity admission is disabled')
    if not 0.65 <= cosine_threshold < 1 or blur_min <= 0:
        raise ValueError('Invalid face quality thresholds')
    if not re.fullmatch(r'[0-9A-Za-z_.:-]{1,96}', model_id):
        raise ValueError('Invalid recognition model ID')
    totals = defaultdict(int)
    with connect(db_path) as db:
        db.execute('BEGIN IMMEDIATE')
        session = db.execute('SELECT seq_no FROM sessions WHERE session_id=?', (sid,)).fetchone()
        if not session:
            raise ValueError('Person tracks need an admitted session')
        seq = session['seq_no']
        existing = {}
        people = defaultdict(list)
        for sample in db.execute('SELECT * FROM face_samples WHERE model_id=? ORDER BY session_id,vector_row', (model_id,)):
            sample_sid = sample['session_id']
            if sample_sid not in existing:
                existing[sample_sid] = load_vectors(cold_root, sample_sid)
            if sample['vector_row'] >= len(existing[sample_sid]):
                raise ValueError('A committed face sample is missing from cold storage')
            people[sample['entity_id']].append(unit_vector(existing[sample_sid][sample['vector_row']]))
        current = existing.get(sid)
        if current is None:
            current = load_vectors(cold_root, sid)
        pending_rows = []
        for track in tracks:
            track_id = track['track_id']
            if not isinstance(track_id, str) or not re.fullmatch(r'[0-9A-Za-z_.:-]{1,128}', track_id):
                raise ValueError('Invalid anonymous track ID')
            repeat = db.execute('SELECT entity_id,model_id FROM face_samples WHERE session_id=? AND track_id=?', (sid, track_id)).fetchone()
            if repeat:
                if repeat['model_id'] != model_id:
                    raise ValueError('Track was already admitted with another recognition model')
                link_events(db, sid, repeat['entity_id'], track.get('event_ids', []))
                totals['already_ingested'] += 1
                continue
            frames = {frame['frame']: frame for frame in track['frames'] if is_qualified(frame, blur_min)}
            if len(frames) < 2:
                totals['anonymous_only'] += 1
                continue
            if any(type(index) is not int or index < 0 for index in frames):
                raise ValueError('Invalid source frame index')
            quality = sorted(frames.values(), key=lambda frame: frame['laplacian_variance'], reverse=True)
            best = quality[0]
            vector = unit_vector(best['embedding'])
            if not any(float(vector @ unit_vector(frame['embedding'])) >= cosine_threshold for frame in quality[1:]):
                totals['inconsistent_track'] += 1
                continue
            hits = sorted(((max(float(vector @ old) for old in known), eid) for eid, known in people.items()), reverse=True)
            best_match = hits[0] if hits else None
            if best_match and best_match[0] >= cosine_threshold and len(hits) > 1 and hits[0][0] - hits[1][0] < .04:
                review_id = 'review:person:' + digest([sid, track_id])[:24]
                db.execute('''INSERT OR IGNORE INTO review_queue (review_id,session_id,change_subtype,proposal_json)
                              VALUES (?,?,'person_identity',?)''', (review_id, sid, json_text({'track_id': track_id})))
                totals['identity_pending'] += 1
                continue
            p = position(best['position_m'])
            if best_match and best_match[0] >= cosine_threshold:
                eid = best_match[1]
                db.execute('''UPDATE entities SET position_m=CASE WHEN last_seen_seq<=? THEN ? ELSE position_m END,
                              first_seen_seq=min(first_seen_seq,?),last_seen_seq=max(last_seen_seq,?),status='live'
                              WHERE entity_id=?''', (seq, json_text(p), seq, seq, eid))
                totals['linked'] += 1
            else:
                eid = f'person:p_{uuid.uuid4().hex}'
                db.execute('''INSERT INTO entities (entity_id,class_name,mobility,status,position_m,first_seen_seq,
                              last_seen_seq,desc_zh,entity_kind) VALUES (?,'person','movable','live',?,?,?,'匿名人物','person')''',
                           (eid, json_text(p), seq, seq))
                totals['created'] += 1
            sample_id = 'face:' + digest([sid, track_id])[:24]
            meta = {key: best[key] for key in ('frame', 'yaw_deg', 'pitch_deg', 'laplacian_variance')}
            meta['passing_frames'] = len(frames)
            db.execute('INSERT INTO face_samples VALUES(?,?,?,?,?,?,?)',
                       (sample_id, eid, sid, track_id, len(current) + len(pending_rows), model_id, json_text(meta)))
            db.execute('''INSERT INTO entity_observations VALUES(?,?,?, ?,NULL,NULL,NULL,NULL,?,'seen','live',?)''',
                       (sample_id, eid, sid, json_text([min(frames), max(frames)]), json_text(p),
                        json_text({'face_quality_passed': True})))
            link_events(db, sid, eid, track.get('event_ids', []))
            people[eid].append(vector)
            pending_rows.append(vector)
        if pending_rows:
            # Existing rows are immutable. A failed DB commit can only leave unused tail rows.
            write_vectors(cold_root, sid, np.concatenate((current, np.stack(pending_rows))))
    return dict(totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--db', type=Path, default=DB)
    parser.add_argument('--cold-root', type=Path, default=COLD)
    parser.add_argument('--enable-person-memory', action='store_true')
    parser.add_argument('--blur-min', type=float, default=100)
    parser.add_argument('--cosine-threshold', type=float, default=.70)
    args = parser.parse_args()
    if not args.enable_person_memory:
        parser.error('Use --enable-person-memory to process person tracks')
    payload = json.loads(args.manifest.read_text())
    if not re.fullmatch(r'\d{8}_\d{6}', payload['session_id']):
        parser.error('Invalid session ID')
    provider = ArcFace(args.models)
    tracks = prepare_tracks(payload, provider, args.cold_root, args.blur_min)
    print(json_text(ingest(payload['session_id'], tracks, provider.model_id, db_path=args.db,
                           cold_root=args.cold_root, enabled=True, blur_min=args.blur_min, cosine_threshold=args.cosine_threshold)))


if __name__ == '__main__':
    main()
