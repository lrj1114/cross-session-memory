"""Migrate the reviewed memory and commit localized observations to map_v1."""
import argparse
import hashlib
import json
import math
import os
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
LEGACY = HERE.parent / '261208-cross-session-memory'
DB = HERE / 'master_memory.sqlite3'
COLD = HERE / 'sessions'
GROUP_CLASSES = {'traffic_cone', 'barrier'}


def json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def connect(path=DB):
    db = sqlite3.connect(f'{Path(path).resolve().as_uri()}?mode=rw', uri=True, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA foreign_keys=ON')
    return db


def digest(value):
    return hashlib.sha256(json_text(value).encode()).hexdigest()


def migrate(target=DB, source=HERE / 'backup/ledger/master_memory-reviewed.sqlite3'):
    if target.exists():
        raise FileExistsError(target)
    with NamedTemporaryFile(dir=target.parent, prefix='.migration-', suffix='.sqlite3') as output:
        with connect(Path(output.name)) as db:
            db.executescript((HERE / 'schema.sql').read_text())
            db.execute('ATTACH DATABASE ? AS legacy', (f'{source.resolve().as_uri()}?mode=ro',))
            for table in ('sessions', 'entities', 'entity_observations', 'events', 'graph_edges'):
                columns = ','.join(x[1] for x in db.execute(f'PRAGMA legacy.table_info({table})'))
                db.execute(f'INSERT INTO {table} ({columns}) SELECT {columns} FROM legacy.{table}')
                if db.execute(f'SELECT {columns} FROM legacy.{table} EXCEPT SELECT {columns} FROM {table}').fetchone():
                    raise RuntimeError(f'Migration changed records in {table}')
            if db.execute('PRAGMA foreign_key_check').fetchone() or db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                raise RuntimeError('Migrated database failed integrity check')
        os.link(output.name, target)
    return ledger_counts(target)


def ledger_counts(path=DB):
    with connect(path) as db:
        return {table: db.execute(f'SELECT count(*) FROM {table}').fetchone()[0]
                for table in ('sessions', 'entities', 'entity_observations', 'events', 'graph_edges', 'review_queue', 'face_samples')}


def stage_cold():
    import shutil

    for source in sorted((LEGACY / 'sessions').iterdir()):
        if not source.is_dir():
            continue
        target = COLD / source.name
        target.mkdir(parents=True, exist_ok=True)
        for asset in sorted(source.iterdir()):
            destination = target / asset.name
            if destination.exists():
                continue
            if asset.is_symlink():
                resolved = asset.resolve(strict=True)
                destination.symlink_to(os.path.relpath(resolved, target), target_is_directory=resolved.is_dir())
            elif asset.name in {'manifest.json', 'clip.npy', 't5.npy'}:
                shutil.copy2(asset, destination)


def position(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3 or not all(
            isinstance(x, (int, float)) and math.isfinite(x) for x in value):
        raise ValueError('position_m must contain three finite numbers')
    return list(value)


def evidence_paths(paths, *, require_files=True):
    # References are project-relative so readers can authorize files against the ledger.
    checked = []
    if not isinstance(paths, list):
        raise ValueError('evidence_paths must be a list')
    for value in paths:
        if not isinstance(value, str):
            raise ValueError(f'Invalid image evidence reference: {value}')
        candidate = Path(value)
        if candidate.is_absolute() or '..' in candidate.parts or candidate.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.webp'}:
            raise ValueError(f'Invalid image evidence reference: {value}')
        if require_files and not (PROJECT / candidate).is_file():
            raise ValueError(f'Evidence file is missing: {value}')
        checked.append(candidate.as_posix())
    return checked


def groups(items, limit=3.75):
    buckets = defaultdict(list)
    ordinary = []
    for item in items:
        (buckets[item['class_name']] if item['class_name'] in GROUP_CLASSES else ordinary).append(item)
    found = []
    for bucket in buckets.values():
        remaining = list(bucket)
        while remaining:
            component = [remaining.pop(0)]
            for member in component:
                nearby = [item for item in remaining if math.dist(member['position_m'][:2], item['position_m'][:2]) <= limit]
                for item in nearby:
                    remaining.remove(item)
                component.extend(nearby)
            if len(component) == 1:
                ordinary.extend(component)
                continue
            found.append(group_track(component))
    return found + ordinary


def group_track(component):
    center = [sum(item['position_m'][i] for item in component) / len(component) for i in range(3)]
    intervals = [item['valid_interval'] for item in component if item.get('valid_interval')]
    return {
        'track_id': 'group:' + digest(sorted(item['track_id'] for item in component))[:20],
        'class_name': component[0]['class_name'], 'kind': 'group', 'mobility': 'movable',
        'position_m': center, **group_evidence(component),
        'valid_interval': [min(row[0] for row in intervals), max(row[1] for row in intervals)] if intervals else None,
        'summary_zh': f"{component[0]['class_name']} 组（{len(component)} 个）",
    }


def group_evidence(members):
    representative = max(members, key=lambda item: (not item.get('truncated_only'), item.get('confidence') or 0))
    return {
        'members': members, 'representative_member_track_id': representative['track_id'],
        'source_frame_path': representative.get('source_frame_path'), 'bbox_2d': representative.get('bbox_2d'),
        'box_source': representative.get('box_source'), 'review_views': representative.get('review_views', []),
        'evidence_paths': list(dict.fromkeys(
            path for item in [representative, *members] for path in item['evidence_paths'])),
    }


def put_observation(db, sid, entity, item, kind='seen', status='live'):
    refs = item.get('evidence_paths', [])
    path = item.get('source_frame_path') or (refs[0] if refs else None)
    views = []
    for view in item.get('review_views', []):
        details = {key: value for key, value in view.items() if key not in {'image_path', 'bbox_2d'}}
        views.append({**details, 'session_id': sid, 'path': view['image_path'], 'box': view['bbox_2d']})
    oid = f"{kind}:{sid}:{entity}:{item['track_id']}"
    db.execute('''INSERT INTO entity_observations VALUES (?,?,?,?,?,?,?,?,?,?,?,?)''', (
        oid, entity, sid, json_text(item['valid_interval']) if item.get('valid_interval') is not None else None,
        path, json_text(item['bbox_2d']) if item.get('bbox_2d') is not None else None,
        item.get('native_dsg_id'), None, json_text(item['position_m']), kind, status, json_text({
            'item_key': item['track_id'], 'source_paths': refs, 'source_class': item.get('class_name'),
            'is_truncated': bool(item.get('is_truncated')), 'truncated_only': bool(item.get('truncated_only')),
            'color': item.get('color'), 'review_id': item.get('review_id'),
            'box_source': item.get('box_source'), 'review_views': views,
            'representative_member_track_id': item.get('representative_member_track_id'),
        })))


def put_event(db, sid, action, p, refs, summary, entity, related=None, review=None, interval=None):
    event_id = f'event:{sid}:{action}:{digest([entity, related, review])[:20]}'
    started = None
    details = {'review_id': review}
    if interval:
        details.update(frame_start=interval[0], frame_end=interval[1])
        ref = db.execute("SELECT json_extract(metadata_json,'$.timestamps_path') FROM sessions WHERE session_id=?",
                         (sid,)).fetchone()[0]
        if ref:
            times = json.loads((PROJECT / ref).read_text())
            if interval[1] < len(times) and all(math.isfinite(times[frame]) for frame in interval):
                started = float(times[interval[0]])
                details.update(timestamp=started, timestamp_end=float(times[interval[1]]))
    db.execute('''INSERT INTO events (event_id,session_id,event_type,change_type,position_m,summary_zh,
                  evidence_paths,confidence,human_review,entity_id,related_entity_id,event_time_s,details_json)
                  VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)''',
               (event_id, sid, 'object_change', action, json_text(p), summary, json_text(refs), None,
                'accepted', entity, related, started, json_text(details)))


def add_entity(db, sid, seq, item):
    entity = f"{item.get('kind', 'object')}:{sid}:{digest(item['track_id'])[:24]}"
    db.execute('''INSERT INTO entities (entity_id,class_name,mobility,status,position_m,first_seen_seq,
                  last_seen_seq,desc_zh,entity_kind) VALUES (?,?,?,?,?,?,?,?,?)''', (
        entity, item['class_name'], item['mobility'], 'live', json_text(item['position_m']), seq, seq,
        item.get('summary_zh', ''), item.get('kind', 'object')))
    observe(db, sid, entity, item)
    return entity


def observe(db, sid, eid, item):
    put_observation(db, sid, eid, item)
    for member in item.get('members', []):
        put_observation(db, sid, eid, member, 'member')


def queue(db, sid, action, item, entity=None, confidence=None):
    review_id = f"review:{sid}:{action}:{digest([item['track_id'],entity])[:20]}"
    db.execute('''INSERT INTO review_queue
        (review_id,session_id,change_subtype,entity_id,confidence,proposal_json) VALUES (?,?,?,?,?,?)''',
               (review_id, sid, action, entity, confidence, json_text(item)))
    return review_id


def group_members(db, eid):
    latest = db.execute('''SELECT o.session_id FROM entity_observations o JOIN sessions s USING(session_id)
                           WHERE o.entity_id=? AND o.observation_kind='member' ORDER BY s.seq_no DESC LIMIT 1''',
                        (eid,)).fetchone()
    if latest is None:
        return []
    return [(json.loads(row['position_m']), row['color']) for row in db.execute(
        '''SELECT position_m,json_extract(evidence_json,'$.color') color FROM entity_observations
           WHERE entity_id=? AND session_id=? AND observation_kind='member' ''', (eid, latest['session_id']))]


def group_changed(members, new):
    if not members:
        return False
    current = new['members']
    if len(members) != len(current):
        return True
    remaining = list(members)
    for item in current:
        i = min(range(len(remaining)), key=lambda i: math.dist(item['position_m'][:2], remaining[i][0][:2]))
        old_p, color = remaining.pop(i)
        new_color = item.get('color')
        if math.dist(item['position_m'][:2], old_p[:2]) > 1.25 or color and new_color and color != new_color:
            return True
    return False


def refresh(db, sid, seq, previous, item):
    center = item['position_m']
    if previous['mobility'] == 'immovable' and not item.get('truncated_only'):
        count = db.execute("SELECT count(*) FROM entity_observations WHERE entity_id=? AND observation_kind='seen'",
                           (previous['entity_id'],)).fetchone()[0]
        old_center = json.loads(previous['position_m'])
        center = [(count * a + b) / (count + 1) for a, b in zip(old_center, center)]
    elif item.get('truncated_only'):
        center = json.loads(previous['position_m'])
    db.execute("UPDATE entities SET last_seen_seq=?,status='live',position_m=? WHERE entity_id=?",
               (seq, json_text(center), previous['entity_id']))
    observe(db, sid, previous['entity_id'], item)


def archive_missed(db, sid, seq, sign_entities=()):
    rows = db.execute("SELECT * FROM entities WHERE status='live' AND entity_kind <> 'person'").fetchall()
    for row in rows:
        if row['entity_id'] in sign_entities:
            continue
        missing = db.execute('''SELECT count(*) FROM sessions WHERE seq_no BETWEEN ? AND ?
                                AND json_extract(metadata_json,'$.complete_patrol')=1''',
                             (row['last_seen_seq'] + 1, seq)).fetchone()[0]
        if missing >= 10:
            db.execute("UPDATE entities SET status='archived' WHERE entity_id=?", (row['entity_id'],))
            put_observation(db, sid, row['entity_id'], {
                'track_id': 'archive', 'class_name': row['class_name'], 'position_m': json.loads(row['position_m']),
            }, 'state', 'archived')


def normalize_item(raw):
    item = dict(raw)
    item['position_m'] = position(item['position_m'])
    item['evidence_paths'] = evidence_paths(item.get('evidence_paths', []), require_files=False)
    if 'comparison_evidence_paths' in item:
        item['comparison_evidence_paths'] = evidence_paths(item['comparison_evidence_paths'])
    if not (item['evidence_paths'] or item.get('source_frame_path') or item.get('review_views')):
        raise ValueError('A track needs source image evidence')
    if not isinstance(item['track_id'], str) or not item['track_id'] or len(item['track_id']) > 128:
        raise ValueError('Invalid track_id')
    if not isinstance(item['class_name'], str) or not item['class_name']:
        raise ValueError('class_name is required')
    if item.get('mobility') not in {'movable', 'immovable'}:
        raise ValueError('mobility must be movable or immovable')
    if item.get('kind', 'object') != 'object' or 'members' in item:
        raise ValueError('Only raw object tracks can be submitted')
    if 'valid_interval' in item and item['valid_interval'] is not None:
        start, end = item['valid_interval']
        if not isinstance(start, int) or not isinstance(end, int) or not 0 <= start <= end:
            raise ValueError('valid_interval expects two ordered frame indexes')
    allowed = {'position_m', 'evidence_paths', 'track_id', 'class_name', 'mobility', 'kind', 'valid_interval',
               'bbox_2d', 'is_truncated', 'truncated_only', 'verified_unchanged', 'grate_review',
               'color', 'summary_zh', 'change_hint', 'confidence', 'outside_map_distance_m', 'native_dsg_id',
               'observer_outside_map_distance_m', 'review_views', 'comparison_evidence_paths',
               'source_frame_path', 'frame_id', 'box_source'}
    for field in ('outside_map_distance_m', 'observer_outside_map_distance_m'):
        if field in item and not (math.isfinite(item[field]) and item[field] >= 0):
            raise ValueError(f'Invalid map coverage distance: {field}')
    if 'grate_review' in item and item['grate_review'] == 'verified_two_views' and len(set(item['evidence_paths'])) < 2:
        raise ValueError('A verified drain grate must include distinct context views')
    return {k: v for k, v in item.items() if k in allowed}


def dataset_rgb(dataset_path):
    if dataset_path is None:
        return None
    path = Path(dataset_path)
    if path.is_absolute() or '..' in path.parts or not (PROJECT / path / 'rgb').is_dir():
        raise ValueError('Object evidence requires a project-relative dataset RGB directory')
    return (PROJECT / path / 'rgb').resolve()


def target_evidence(item, rgb_root):
    """Keep the original image and the measured target box as one pair."""
    if item.get('members'):
        members = [target_evidence(member, rgb_root) for member in item['members']]
        return {**item, **group_evidence(members)}
    if str(LEGACY) not in sys.path:
        sys.path.append(str(LEGACY))
    from object_evidence import validate_image_box

    refs = item['evidence_paths']
    declared = item.get('source_frame_path')
    if declared is None and len(refs) == 1:
        declared = refs[0]
    candidates = item.get('review_views') or []
    if not isinstance(candidates, list):
        raise ValueError('review_views must be a list of image and box pairs')
    candidates = [view for view in candidates if isinstance(view, dict)]
    if declared is not None:
        matching = next((view for view in candidates if view.get('image_path', view.get('path')) == declared
                         and view.get('bbox_2d', view.get('box')) == item.get('bbox_2d')), {})
        candidates.insert(0, {**matching, 'image_path': declared, 'bbox_2d': item.get('bbox_2d'),
                              'frame': item.get('frame_id', matching.get('frame')),
                              'box_source': item.get('box_source', matching.get('box_source'))})
    views = []
    used = set()
    for view in candidates:
        source = view.get('box_source') or 'observation'
        if source in {'projection_for_review', 'projected_context', 'position_projection_crop', 'frame_context', 'projected'}:
            continue
        try:
            ref, = evidence_paths([view.get('image_path', view.get('path'))], require_files=False)
        except ValueError:
            continue
        image = PROJECT / ref
        if (ref in used or PROJECT not in image.resolve().parents or
                (rgb_root is not None and image.parent.resolve() != rgb_root)):
            continue
        frame = int(image.stem) if image.stem.isdecimal() else None
        claimed_frame = view.get('frame')
        if claimed_frame is not None and (type(claimed_frame) is not int or claimed_frame != frame):
            continue
        box = view.get('bbox_2d', view.get('box'))
        if not validate_image_box(image, box):
            continue
        used.add(ref)
        details = {key: view[key] for key in ('camera_position_m', 'anchor_uv') if key in view}
        views.append({**details, 'frame': frame, 'image_path': ref, 'bbox_2d': box, 'box_source': source})
    if not views:
        raise ValueError(f"{item['track_id']}: no readable recording frame with a valid measured target box")
    primary = views[0]
    return {
        **item, 'source_frame_path': primary['image_path'], 'bbox_2d': primary['bbox_2d'], 'frame_id': primary['frame'],
        'box_source': primary['box_source'], 'review_views': views,
        'evidence_paths': list(dict.fromkeys(
            [view['image_path'] for view in views] +
            [ref for ref in refs if (PROJECT / ref).is_file() and
             (rgb_root is None or (PROJECT / ref).parent.resolve() == rgb_root)])),
    }


def coverage_outside_map(item):
    return max(item.get('outside_map_distance_m', 0), item.get('observer_outside_map_distance_m', 0)) > 15


def prepare_tracks(payload, sites, sign_reviews):
    items = [normalize_item(item) for item in payload['tracks']]
    if len({item['track_id'] for item in items}) != len(items):
        raise ValueError('Track identifiers must be unique within a session')
    if payload.get('complete_patrol') is True and not items:
        raise ValueError('An empty snapshot cannot assert a complete patrol')
    from sign_group_memory import route_sign_candidate

    rgb_root = dataset_rgb(payload.get('dataset_path'))
    pending_signs = defaultdict(list)
    ordinary = []
    covered_signs = 0
    missing_boxes = []
    for item in items:
        route = route_sign_candidate(item['class_name'], item['mobility'], item['position_m'], sites, sign_reviews)
        if route is not None:
            site_id, confirmed = route
            if confirmed:
                covered_signs += 1
            else:
                pending_signs[site_id].append(item)
            continue
        if item['class_name'] in {'unclassified', 'person', 'rider'} or coverage_outside_map(item):
            item['evidence_paths'] = evidence_paths(item['evidence_paths'])
        else:
            try:
                item = target_evidence(item, rgb_root)
            except ValueError as exc:
                missing_boxes.append(str(exc))
        ordinary.append(item)
    if missing_boxes:
        raise ValueError('Object evidence needs review before admission:\n' + '\n'.join(missing_boxes))
    return ordinary, pending_signs, covered_signs


def validate_localization(local):

    if local.get('map_version') != 'map_v1' or local.get('accepted') is not True:
        raise ValueError('A reviewed map_v1 localization is required')
    if local.get('method') not in {'lidar_online', 'visual_online', 'lidar_visual_online', 'validated_replay'}:
        raise ValueError('Unsupported localization method')
    audit = Path(local.get('audit_path', ''))
    if audit.is_absolute() or '..' in audit.parts or not (PROJECT / audit).is_file():
        raise ValueError('A project-relative localization audit is required')
    matrix = local['T_master_from_session']
    if len(matrix) != 4 or any(len(row) != 4 or not all(math.isfinite(x) for x in row) for row in matrix):
        raise ValueError('Invalid transform dimensions')
    if matrix[3] != [0, 0, 0, 1]:
        raise ValueError('Invalid homogeneous transform')
    r = [row[:3] for row in matrix[:3]]
    for a in range(3):
        for b in range(3):
            if not math.isclose(sum(x*y for x, y in zip(r[a], r[b])), float(a == b), abs_tol=0.002):
                raise ValueError('Transform is not orthogonal')
    a, b, c = r
    if not math.isclose(a[0]*(b[1]*c[2]-b[2]*c[1])+a[1]*(b[2]*c[0]-b[0]*c[2])+a[2]*(b[0]*c[1]-b[1]*c[0]),
                        1.0, abs_tol=0.002):
        raise ValueError('Transform rotation must have determinant +1')
    if not 0 <= local['median_residual_m'] <= 2.5:
        raise ValueError('Map localization residual exceeded the admission limit')


def entrance_reviews(payload):
    if str(LEGACY) not in sys.path:
        sys.path.append(str(LEGACY))
    from sign_group_memory import load_sites

    sites = load_sites()
    sign_reviews = payload.get('entrance_sign_reviews', {})
    legacy_review = payload.get('entrance_sign_review')
    if legacy_review is not None:
        if sign_reviews:
            raise ValueError('Pass a single format for entrance sign reviews')
        sign_reviews = {'entrance-a-frame': legacy_review}
    if not isinstance(sign_reviews, dict) or sign_reviews.keys() - sites.keys():
        raise ValueError('Entrance sign reviews must use configured site IDs')
    return sites, sign_reviews, legacy_review


def validate_sign_images(root, review):
    if review.get('status') != 'verified':
        return
    from object_evidence import validate_image_box
    from sign_group_memory import frame_ref

    views = [review['thumbnail']]
    for member in review['members']:
        views.append(member)
        views.extend(member['observations'])
    for view in views:
        path = PROJECT / frame_ref(root, view['frame'])
        if PROJECT not in path.resolve().parents or not validate_image_box(path, view['bbox']):
            raise ValueError(f'Unreadable original image or invalid sign box: {path}')


def apply_session(payload, path=DB):
    import re
    from datetime import datetime

    sid = payload['session_id']
    if not re.fullmatch(r'\d{8}_\d{6}', sid):
        raise ValueError('Expect session_id in YYYYMMDD_HHMMSS format')
    captured = datetime.fromisoformat(payload['captured_at'].replace('Z', '+00:00'))
    if captured.tzinfo is None:
        raise ValueError('captured_at requires a timezone')
    local = payload['localization']
    validate_localization(local)
    complete = payload.get('complete_patrol') is True
    payload_digest = digest(payload)
    with connect(path) as db:
        db.execute('BEGIN IMMEDIATE')
        existing = db.execute("SELECT json_extract(metadata_json,'$.payload_digest') FROM sessions WHERE session_id=?", (sid,)).fetchone()
        if existing:
            if existing[0] == payload_digest:
                return {'session_id': sid, 'already_applied': True}
            raise ValueError('This session was committed from a different payload')
        sites, sign_reviews, legacy_review = entrance_reviews(payload)
        from sign_group_memory import apply_group, scope_entities
        ordinary, pending_signs, covered_signs = prepare_tracks(payload, sites, sign_reviews)
        sign_root = PROJECT / payload['dataset_path'] if sign_reviews else None
        seq = db.execute('SELECT coalesce(max(seq_no),0)+1 FROM sessions').fetchone()[0]
        metadata = {'complete_patrol': complete, 'payload_digest': payload_digest, 'localization': local}
        # Cold paths and timestamps are stored exactly as approved by preprocessing.
        metadata.update({key: payload[key] for key in ('dataset_path', 'poses_path', 'timestamps_path', 'frames') if key in payload})
        db.execute('INSERT INTO sessions VALUES (?,?,?,?,?,?,?)', (sid, seq, captured.isoformat(), 'map_v1',
                   json_text(local['T_master_from_session']), local['median_residual_m'], json_text(metadata)))
        counts = defaultdict(int)
        if sign_reviews:
            states = {}
            for site_id, review in sign_reviews.items():
                validate_sign_images(sign_root, review)
                if site_id in pending_signs:
                    review = {**review, 'ordinary_candidates': pending_signs[site_id]}
                states[site_id] = apply_group(db, sid, seq, sign_root, sites[site_id], review)
            if legacy_review is not None:
                counts['entrance_sign_review'] = states['entrance-a-frame']
            else:
                counts['entrance_sign_reviews'] = states
            if covered_signs:
                counts['entrance_sign_candidates'] = covered_signs
            if pending_signs:
                counts['entrance_sign_unresolved_candidates'] = {
                    site_id: len(rows) for site_id, rows in pending_signs.items()
                }
        sign_entities = scope_entities(db)
        active = defaultdict(list)
        prior_members = {}
        for row in db.execute("SELECT * FROM entities WHERE status IN ('live','archived') AND entity_kind <> 'person'"):
            if row['entity_id'] in sign_entities:
                continue
            active[row['class_name'], row['entity_kind']].append(row)
            if row['entity_kind'] == 'group':
                prior_members[row['entity_id']] = group_members(db, row['entity_id'])
        ready = []
        uncertain = {}
        for detection in payload.get('open_vocab_candidates', []):
            track = detection.get('track_id')
            label = detection['proposed_class']
            frame = int(detection['frame_id'])
            key = f'{label}:{track}' if track is not None else f'{label}:window:{frame // 60}'
            if key not in uncertain or uncertain[key]['confidence'] < detection['confidence']:
                uncertain[key] = detection
        for key, detection in uncertain.items():
            refs = evidence_paths([detection['source_frame_path']])
            item = {'track_id':f'open:{digest(key)[:20]}','class_name':'unclassified',
                    'bbox_2d':detection.get('bbox_2d'),'evidence_paths':refs,'proposed_class':detection['proposed_class'],
                    'frame_id':detection['frame_id']}
            queue(db, sid, 'unclassified', item, confidence=detection['confidence'])
            counts['unclassified'] += 1
        for item in ordinary:
            label = item['class_name']
            if label in {'person', 'rider'}:
                counts['anonymous_people_skipped'] += 1
            elif coverage_outside_map(item):
                queue(db, sid, 'outside_map', item)
                counts['outside_map'] += 1
            elif label == 'unclassified':
                queue(db, sid, 'unclassified', item)
                counts['unclassified'] += 1
            elif label == 'drain_grate' and item.get('grate_review') != 'verified_two_views':
                queue(db, sid, 'grate', item)
                counts['grate'] += 1
            else:
                ready.append(item)
        used = set()
        for item in groups(ready):
            key = item['class_name'], item.get('kind', 'object')
            if key[0] in GROUP_CLASSES and key[1] == 'object':
                possible = [row for row in active[key[0], 'group'] if row['entity_id'] not in used and any(
                    math.dist(item['position_m'][:2], old_p[:2]) <= 1.25 for old_p, _ in prior_members[row['entity_id']])]
                if len(possible) == 1:
                    item = group_track([item])
                    key = item['class_name'], 'group'
            limit = 10 if key[1] == 'group' else 3.5
            candidates = []
            for row in active[key]:
                if row['entity_id'] in used:
                    continue
                historical = prior_members.get(row['entity_id'], [])
                if historical and not any(math.dist(member['position_m'][:2], old_p[:2]) <= 3.75
                                          for member in item['members'] for old_p, _ in historical):
                    continue
                candidates.append((math.dist(item['position_m'][:2], json.loads(row['position_m'])[:2]), row['entity_id'], row))
            candidates.sort()
            previous = candidates[0][2] if candidates and candidates[0][0] <= limit else None
            ambiguous = len(candidates) >= 2 and candidates[1][0] <= limit and candidates[1][0] - candidates[0][0] < 0.5
            if previous:
                used.add(previous['entity_id'])
            if previous is None:
                queue(db, sid, 'appeared', item, confidence=item.get('confidence'))
                counts['appeared_pending'] += 1
            elif key[1] == 'group' and not ambiguous:
                if group_changed(prior_members[previous['entity_id']], item):
                    queue(db, sid, 'group_modified', item, previous['entity_id'], item.get('confidence'))
                    counts['group_modified_pending'] += 1
                else:
                    refresh(db, sid, seq, previous, item)
                    counts['refreshed'] += 1
            elif (not ambiguous and not item.get('change_hint') and
                  (item.get('verified_unchanged') is True or
                   previous['mobility'] == 'immovable' and previous['status'] == 'live')):
                refresh(db, sid, seq, previous, item)
                counts['refreshed'] += 1
            else:
                queue(db, sid, 'replaced', item, previous['entity_id'], item.get('confidence'))
                counts['identity_pending'] += 1
        for raw in payload.get('absence_candidates', []):
            previous = db.execute("SELECT * FROM entities WHERE entity_id=? AND status='live' AND mobility='movable' AND entity_kind<>'person'",
                                  (raw['entity_id'],)).fetchone()
            if not previous or raw['entity_id'] in used or raw['entity_id'] in sign_entities:
                continue
            refs = evidence_paths(raw['evidence_paths'])
            if len(set(refs)) < 2:
                raise ValueError('A departure candidate needs two evidence images')
            old = {'track_id': 'absence:' + raw['entity_id'], 'evidence_paths': refs,
                   'position_m': json.loads(previous['position_m']), 'class_name': previous['class_name']}
            queue(db, sid, 'departed', old, previous['entity_id'], raw.get('confidence'))
            counts['departed_pending'] += 1
        if complete:
            archive_missed(db, sid, seq, sign_entities)
    return {'session_id': sid, 'seq_no': seq, **counts}


def decide(review_id, verdict, notes, path=DB):
    if verdict not in {'accept', 'reject', 'same'} or not notes.strip():
        raise ValueError('Specify accept / reject / same and record the review reasoning')
    with connect(path) as db:
        db.execute('BEGIN IMMEDIATE')
        review = db.execute('''SELECT r.*,s.seq_no FROM review_queue r JOIN sessions s USING(session_id)
                               WHERE r.review_id=?''', (review_id,)).fetchone()
        if not review:
            raise ValueError('Unknown review')
        if review['state'] != 'pending':
            return {'review_id': review_id, 'state': review['state'], 'already_decided': True}
        item = json.loads(review['proposal_json'])
        item['review_id'] = review_id
        sid, seq, action, eid = (review[key] for key in ('session_id', 'seq_no', 'change_subtype', 'entity_id'))
        current = db.execute('SELECT * FROM entities WHERE entity_id=?', (eid,)).fetchone() if eid else None
        if verdict != 'reject' and current and current['last_seen_seq'] > seq:
            raise ValueError('A newer accepted observation exists, re-evaluate the candidate in that session')
        if verdict != 'reject' and action in {'appeared', 'replaced', 'group_modified', 'grate'}:
            dataset_path = db.execute("SELECT json_extract(metadata_json,'$.dataset_path') FROM sessions WHERE session_id=?",
                                      (sid,)).fetchone()[0]
            item = target_evidence(item, dataset_rgb(dataset_path))
        if verdict == 'same':
            if action != 'replaced' or current is None:
                raise ValueError('same applies to identity reviews')
            refresh(db, sid, seq, current, item)
        if verdict == 'accept':
            if action not in {'appeared','replaced','departed','group_modified','grate'}:
                raise ValueError('This review must return to intake after its blocker is addressed')
            if action == 'grate':
                machine = json.loads(review['decision_json']) if review['decision_json'] else {}
                if machine.get('result', {}).get('verdict') != 'verified':
                    raise ValueError('The drain-grate gate requires a verified two-view context review')
                action = 'appeared'
            if action == 'appeared':
                eid = add_entity(db, sid, seq, item)
            if action in {'replaced', 'departed'}:
                if current is None or current['status'] not in {'live', 'archived'}:
                    raise ValueError('Target has already changed state')
                db.execute('UPDATE entities SET status=? WHERE entity_id=?', (action, eid))
                put_observation(db, sid, eid, item, 'state', action)
            related = None
            if action == 'replaced':
                related = add_entity(db, sid, seq, item)
                db.execute("INSERT INTO graph_edges VALUES(?,?,'REPLACED_BY',?,1)", (eid, related, sid))
            if action == 'group_modified':
                refresh(db, sid, seq, current, item)
            model_review = json.loads(review['decision_json']) if review['decision_json'] else {}
            all_refs = list(dict.fromkeys(item['evidence_paths'] + item.get('comparison_evidence_paths', []) +
                                         model_review.get('evidence_paths', [])))
            put_event(db, sid, action, item['position_m'], evidence_paths(all_refs), notes, eid, related, review_id,
                      item.get('valid_interval'))
        state = 'rejected' if verdict == 'reject' else 'accepted'
        db.execute('UPDATE review_queue SET state=?,decision_json=? WHERE review_id=?', (
            state, json_text({'verdict': verdict, 'notes': notes, 'model_review': json.loads(review['decision_json'])
                              if review['decision_json'] else None}), review_id))
    return {'review_id': review_id, 'state': state}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', default=DB, type=Path)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('migrate')
    commands.add_parser('stage-cold')
    commands.add_parser('counts')
    intake = commands.add_parser('apply-session')
    intake.add_argument('payload', type=Path)
    review = commands.add_parser('decide')
    review.add_argument('review_id')
    review.add_argument('verdict', choices=['accept', 'reject', 'same'])
    review.add_argument('notes')
    args = parser.parse_args()
    if args.command == 'migrate':
        result = migrate(args.db)
    elif args.command == 'stage-cold':
        stage_cold()
        result = {'sessions_root': str(COLD)}
    elif args.command == 'counts':
        result = ledger_counts(args.db)
    elif args.command == 'apply-session':
        result = apply_session(json.loads(args.payload.read_text()), args.db)
    else:
        result = decide(args.review_id, args.verdict, args.notes, args.db)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
