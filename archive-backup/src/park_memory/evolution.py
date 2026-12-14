"""Build an immutable, auditable event-memory snapshot and local dashboard.

Run via `park-memory evolve`. Original snapshots are read-only. Derived states,
changes, source repairs and identity candidates are persisted with foreign keys.
"""
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import argparse
import json
import shutil
import sqlite3
import numpy as np
from PIL import Image
from .registry import memory_database, activate_database
from .provenance_repair import repair_observations
from .cross_session import audit_coordinates, rank_candidates
from .shared_coordinates import SharedCoordinates, sha256
from .change_memory import build_state_memory, validation_examples


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')))
    temporary.replace(path)


def _proof(review):
    if not review.get('reviewer') or not review.get('evidence'):
        raise ValueError('explicit reviewer and evidence files required')
    for evidence in review['evidence']:
        path = Path(evidence['path'])
        if not path.is_file() or sha256(path) != evidence.get('sha256'):
            raise ValueError('missing or changed review evidence: ' + str(path))


def reviewed_inputs(rows, bundle):
    """Apply explicit identity decisions as reversible group overlays.

    Source observation/entity IDs stay untouched in the source registry. A new
    state can refer to the canonical group member while recording the old ID.
    """
    observations = {r['id']: dict(r) for r in rows}
    parent = {r['entity_id']: r['entity_id'] for r in rows}
    def find(k):
        while parent[k] != k:
            k = parent[k]
        return k
    decisions = bundle.get('identity_reviews', [])
    rejected = []
    confirmed = set()
    for d in decisions:
        _proof(d)
        a, b = observations[d['source_observation_id']], observations[d['target_observation_id']]
        if d['verdict'] not in {'same_entity', 'different_entity', 'uncertain'}:
            raise ValueError('unknown identity verdict')
        if d['verdict'] == 'different_entity':
            rejected.append((a['id'], b['id']))
        if d['verdict'] == 'same_entity':
            if a.get('entity_scope', 'individual') != b.get('entity_scope', 'individual'):
                raise ValueError('cannot merge a group and an individual')
            anchor = min(find(a['entity_id']), find(b['entity_id']))
            parent[find(a['entity_id'])] = anchor
            parent[find(b['entity_id'])] = anchor
            confirmed.update((a['id'], b['id']))
    for a, b in rejected:
        if find(observations[a]['entity_id']) == find(observations[b]['entity_id']):
            raise ValueError('review conflict: a rejected pair would share identity')
    # Do not extend confirmation to unreviewed members of legacy candidate groups.
    for row in observations.values():
        row['source_entity_id'] = row['entity_id']
        row['entity_id'] = find(row['entity_id'])
        row['identity_confirmed'] = row['id'] in confirmed
    review_states = defaultdict(dict)
    for review in bundle.get('state_reviews', []):
        _proof(review)
        if review['observation_id'] not in observations:
            raise ValueError('review refers to unknown observation')
        if review['attribute'] not in {'appearance', 'function', 'count'}:
            raise ValueError('state review supports appearance/function/count only')
        if review['attribute'] == 'count' and (type(review['value']) is not int or review['value'] < 0):
            raise ValueError('count must be a nonnegative integer')
        previous = review_states[review['observation_id']].get(review['attribute'])
        if previous and previous['value'] != review['value']:
            raise ValueError('conflicting reviews of the same observed attribute')
        review_states[review['observation_id']][review['attribute']] = dict(review, verified=True)
    negatives = bundle.get('negative_checks', [])
    for check in negatives:
        _proof(check)
        if check['entity_id'] not in parent:
            raise ValueError('negative evidence refers to unknown entity')
        if not check.get('evidence_ids') or any(oid not in observations for oid in check['evidence_ids']):
            raise ValueError('negative checks require existing observation evidence IDs')
        for oid in check['evidence_ids']:
            evidence = observations[oid]
            if evidence['session_id'] != check['session_id'] or evidence['first'] is None or evidence['first'] > check['end'] or evidence['last'] < check['start']:
                raise ValueError('negative check evidence has wrong session or time')
        check['entity_id'] = find(check['entity_id'])
    return list(observations.values()), dict(review_states), negatives, rejected


def _rejected_pairs(runtime):
    review_path = runtime / 'unified-safety-20261114/candidate-link-reviews.json'
    pairs_path = runtime / 'entity-memory-20261112/verified-pairs.json'
    reviews = json.loads(review_path.read_text()) if review_path.exists() else {}
    return [(p['source_id'], p['target_id']) for p in json.loads(pairs_path.read_text())
            if reviews.get(p['id'], {}).get('status') == 'rejected']


def _save_db(source, target, rows, states, events, identity, provenance, coordinates, bundle):
    if target.exists():
        raise ValueError('snapshot exists; choose a new output directory')
    old = sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)
    db = sqlite3.connect(target)
    try:
        old.backup(db)
        db.execute('PRAGMA foreign_keys=ON')
        db.executescript('''
        CREATE TABLE state_revisions(id TEXT PRIMARY KEY, observation_id TEXT NOT NULL REFERENCES observations(id), entity_id TEXT NOT NULL REFERENCES entities(id), start REAL, end REAL, payload TEXT NOT NULL);
        CREATE TABLE change_events(id TEXT PRIMARY KEY, entity_id TEXT NOT NULL REFERENCES entities(id), start REAL NOT NULL, end REAL NOT NULL, type TEXT NOT NULL, status TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE identity_candidates(id TEXT PRIMARY KEY, source_id TEXT NOT NULL REFERENCES observations(id), target_id TEXT NOT NULL REFERENCES observations(id), status TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE provenance_repairs(observation_id TEXT PRIMARY KEY REFERENCES observations(id), status TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE location_audits(observation_id TEXT PRIMARY KEY REFERENCES observations(id), status TEXT NOT NULL, payload TEXT NOT NULL);
        CREATE TABLE evolution_reviews(id INTEGER PRIMARY KEY, payload TEXT NOT NULL);
        CREATE INDEX state_entity_time ON state_revisions(entity_id,start);
        CREATE INDEX change_entity_time ON change_events(entity_id,end);
        ''')
        encode = lambda v: json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
        with db:
            for row in rows:
                db.execute('UPDATE observations SET first=?,last=?,payload=? WHERE id=?', (row['first'], row['last'], encode(row), row['id']))
            for state in states:
                db.execute('INSERT INTO state_revisions VALUES(?,?,?,?,?,?)', (state['id'], state['observation_id'], state['entity_id'], state['start'], state['end'], encode(state)))
            for event in events:
                db.execute('INSERT INTO change_events VALUES(?,?,?,?,?,?,?)', (event['id'], event['entity_id'], event['start'], event['end'], event['type'], event['status'], encode(event)))
                db.execute('INSERT INTO events VALUES(?,?,?,?,?,?,?)', (event['id'], event['session_id'], event['start'], event['end'], event['type'], event['status'], encode(event)))
                for entity_id in event['entity_ids']:
                    db.execute('INSERT INTO event_entities VALUES(?,?,?)', (event['id'], entity_id, 'state_transition_subject'))
            for pair in identity['candidates']:
                db.execute('INSERT INTO identity_candidates VALUES(?,?,?,?,?)', (pair['id'], pair['source_id'], pair['target_id'], pair['status'], encode(pair)))
            for repair in provenance['records']:
                db.execute('INSERT INTO provenance_repairs VALUES(?,?,?)', (repair['observation_id'], repair['status'], encode(repair)))
            for oid, location in coordinates['observations'].items():
                db.execute('INSERT INTO location_audits VALUES(?,?,?)', (oid, location['status'], encode(location)))
            db.execute('INSERT INTO evolution_reviews(payload) VALUES(?)', (encode(bundle),))
            # Refresh entity time bounds after source recovery, preserving IDs.
            for eid, in db.execute('SELECT id FROM entities').fetchall():
                times = db.execute('SELECT min(first),max(last) FROM observations WHERE entity_id=?', (eid,)).fetchone()
                payload = json.loads(db.execute('SELECT payload FROM entities WHERE id=?', (eid,)).fetchone()[0])
                payload.update(first=times[0], last=times[1])
                db.execute('UPDATE entities SET payload=? WHERE id=?', (encode(payload), eid))
        errors = db.execute('PRAGMA foreign_key_check').fetchall()
        if errors:
            raise ValueError('foreign key failure: ' + repr(errors))
        return db.execute('PRAGMA integrity_check').fetchone()[0]
    finally:
        db.close()
        old.close()


def build_evolution(runtime, output, database=None, guide=None, evidence=None, activate=False, resume_audits=False):
    runtime, output = Path(runtime).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = memory_database(runtime, database)
    target = output / 'memory.sqlite3'
    if target.exists():
        raise ValueError('output snapshot already exists; choose a fresh output')
    db = sqlite3.connect(source.as_uri() + '?mode=ro', uri=True)
    if db.execute("SELECT 1 FROM sqlite_master WHERE name='state_revisions'").fetchone():
        db.close()
        raise ValueError('evolve requires a base registry, not a previously derived evolution snapshot; pass --db BASE/memory.sqlite3 and replay the review bundle into a fresh output')
    observations = [json.loads(p) for p, in db.execute('SELECT payload FROM observations ORDER BY id')]
    sessions = [json.loads(p) for p, in db.execute('SELECT payload FROM sessions')]
    original_events = db.execute('SELECT count(*) FROM events').fetchone()[0]
    original_entity_count = db.execute('SELECT count(*) FROM entities').fetchone()[0]
    db.close()
    input_manifest = dict(source_database=str(source), source_sha256=sha256(source),
                          policy='evolution_v1', evidence_sha256=sha256(evidence) if evidence else None)
    input_path = output / 'evolution-input.json'
    if input_path.exists() and json.loads(input_path.read_text()) != input_manifest:
        raise ValueError('audit inputs changed; use a new output')
    if resume_audits and not input_path.exists():
        raise ValueError('resuming requires an existing matching evolution-input.json')
    write_json(input_path, input_manifest)
    if resume_audits and (output / 'repaired-observations.json').exists():
        repairs = {r['id']: r for r in json.loads((output / 'repaired-observations.json').read_text())}
        rows = [repairs.get(r['id'], r) for r in observations]
        provenance = json.loads((output / 'provenance-audit.json').read_text())
        # Source hashes are rechecked rather than trusting a stale audit cache.
        checked = set()
        for record in provenance['records']:
            for field in ['graph', 'timestamp']:
                path = record[field + '_path']
                if path not in checked:
                    if sha256(path) != record[field + '_sha256']:
                        raise ValueError('source changed since recovery audit: ' + path)
                    checked.add(path)
    else:
        rows, provenance = repair_observations(observations, sessions, runtime)
        write_json(output / 'provenance-audit.json', provenance)
        write_json(output / 'repaired-observations.json', [r for r in rows if 'provenance_repair' in r])
    coordinates = audit_coordinates(rows, runtime, source)
    write_json(output / 'coordinate-audit.json', coordinates)
    bundle = json.loads(Path(evidence).read_text()) if evidence else {}
    state_rows, state_reviews, negatives, rejected = reviewed_inputs(rows, bundle)
    for review in bundle.get('coordinate_reviews', []):
        _proof(review)
        oid = review['observation_id']
        if oid not in coordinates['observations']:
            raise ValueError('coordinate review references unknown observation')
        point = np.asarray(review['position'], dtype=float)
        error = review['uncertainty_m']
        if point.shape != (3,) or not np.isfinite(point).all() or not isinstance(error, (int, float)) or not np.isfinite(error) or error < 0 or not review.get('coordinate_frame'):
            raise ValueError('reviewed coordinates require finite xyz, frame and calibrated nonnegative error bound')
        old_location = coordinates['observations'][oid]
        coordinates['observations'][oid] = dict(old_location, shared_position=point.tolist(),
            coordinate_frame=review['coordinate_frame'], uncertainty_m=error, accuracy_accepted=True,
            quality='reviewed_measurement', status='reviewed', original_location=old_location, review=review)
    if bundle.get('coordinate_reviews'):
        coordinates['located'] = sum(v['shared_position'] is not None for v in coordinates['observations'].values())
        coordinates['unlocated'] = len(rows) - coordinates['located']
        coordinates['counts'] = dict(Counter(v['quality'] for v in coordinates['observations'].values()))
        write_json(output / 'coordinate-audit.json', coordinates)
    identity = rank_candidates(state_rows, coordinates['observations'], runtime / 'entity-memory-20261112/features.npz', _rejected_pairs(runtime) + rejected)
    write_json(output / 'identity-audit.json', identity)
    states, events = build_state_memory(state_rows, coordinates['observations'], state_reviews, negatives)
    available = {s['id']: s['last'] for s in sessions}
    for state in states:
        state['available_at'] = available[state['session_id']]
    observed = {r['id']: r for r in rows}
    for event in events:
        event['available_at'] = max(available[observed[oid]['session_id']] for oid in event['observation_ids'])
    integrity = _save_db(source, target, rows, states, events, identity, provenance, coordinates, bundle)
    now = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    summary = dict(observations=len(rows), entities=original_entity_count,
                   source_recovered=provenance['recovered'], source_unresolved=provenance['unresolved'],
                   located=coordinates['located'], unlocated=coordinates['unlocated'],
                   candidates=identity['candidate_count'], priority_candidates=identity['priority_count'],
                   states=len(states), change_events=len(events), confirmed_changes=0,
                   supported_changes=sum(e['status'] == 'supported' for e in events),
                   observation_episodes=original_events, source_trajectory_recoveries=provenance['methods'].get('exact_native_trajectory_timestamp_and_existing_rgb', 0),
                   source_endpoint_recoveries=provenance['methods'].get('exact_native_observed_endpoints_only_and_existing_rgb', 0),
                   event_types=dict(Counter(e['type'] for e in events)), event_statuses=dict(Counter(e['status'] for e in events)),
                   identity_groups=len({r['entity_id'] for r in state_rows}), integrity=integrity)
    meta = dict(version='2026-11-15', schema_version=1, generated_at=now, latest_session=max(s['id'] for s in sessions),
                source_database=str(source), database=str(target))
    write_json(output / 'evolution-manifest.json', dict(meta=meta, summary=summary, inputs=input_manifest,
               limitations=['Identity candidates are not merged automatically; full independent identity evaluation remains pending',
                            'Native timestamp recovery restores provenance, not semantic correctness or continuous observation',
                            'Shared mesh accuracy remains unaccepted; no confirmed motion from approximate coordinates',
                            'No real reviewed negative visibility/function evidence was invented']))
    old_manifest = json.loads((source.parent / 'manifest.json').read_text())
    for name in ('patterns.json', 'registration.json', 'trajectory-revisions.json'):
        if (source.parent / name).exists():
            shutil.copyfile(source.parent / name, output / name)
    old_manifest['evolution'] = summary
    old_manifest['source']['missing_frames_and_time'] = provenance['unresolved']
    write_json(output / 'manifest.json', old_manifest)
    db = sqlite3.connect(target)
    with db:
        db.execute('INSERT OR REPLACE INTO metadata(key,payload) VALUES(?,?)', ('evolution', json.dumps(dict(meta=meta, summary=summary), ensure_ascii=False)))
        db.execute('INSERT OR REPLACE INTO metadata(key,payload) VALUES(?,?)', ('manifest', json.dumps(old_manifest, ensure_ascii=False)))
    db.close()
    meta['snapshot_sha256'] = sha256(target)
    manifest = json.loads((output / 'evolution-manifest.json').read_text())
    manifest['meta'] = meta
    write_json(output / 'evolution-manifest.json', manifest)
    payload = dashboard_data(state_rows, events, provenance, coordinates, identity, meta, summary)
    write_json(output / 'memory-evolution-data.json', payload)
    shutil.copyfile(Path(__file__).with_name('evolution.html'), output / 'evolution.html')
    if guide:
        publish_evolution(output, guide)
    if activate:
        activate_database(runtime, target)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return summary


def dashboard_data(rows, events, provenance, coordinates, identity, meta, summary):
    observations = {}
    groups = defaultdict(list)
    for r in rows:
        location = coordinates['observations'][r['id']]
        observations[r['id']] = dict(id=r['id'], entity_id=r['entity_id'], session_id=r['session_id'],
                                     category=r['category'], description=r['description'], first=r['first'], last=r['last'],
                                     image='evolution-image-' + r['id'] + '.png' if r.get('rgb_path') else None,
                                     shared_position=location['shared_position'], location_quality=location['quality'],
                                     provenance_status='recovered' if r.get('provenance_repair') else 'original',
                                     sample_count=len(r['samples']), entity_scope=r.get('entity_scope', 'individual'))
        groups[r['entity_id']].append(r)
    interesting = {e['entity_id'] for e in events} | {eid for eid, members in groups.items() if len(members) > 1}
    histories = [dict(entity_id=eid, name=(groups[eid][0].get('review_reference') or groups[eid][0]['description'][:55] or '来源恢复对象'),
                      observation_ids=[r['id'] for r in sorted(groups[eid], key=lambda r: (r['first'] or 0, r['id']))],
                      event_ids=[e['id'] for e in events if e['entity_id'] == eid]) for eid in sorted(interesting)]
    pipeline = [dict(title='全量来源修复', count=summary['source_recovered'], detail='原始节点ID → 轨迹时间戳或明确观测端点 → 传感器时间戳精确匹配（1微秒）→ RGB文件及哈希。293条只恢复端点，不填补中间观测。'),
                dict(title='版本与坐标检查', count=summary['located'], detail='校验源地图、位姿、传感器帧与目标网格哈希；逐观测迁移到冻结共同坐标，记录分歧与拒绝原因。局部一致性不等于绝对测量精度。'),
                dict(title='跨期候选检索', count=summary['candidates'], detail='全库描述TF-IDF、已有2109份CLIP裁剪特征、尺寸及空间邻域共同检索。互为最优与次优差距决定复核优先级；排除已拒绝配对，组与个体分开。'),
                dict(title='实体状态版本', count=summary['states'], detail='每次观测生成不可覆盖的状态修订：来源、时间、位置版本、外观描述、功能/数量未知。身份复核可通过证据包写入新快照，原观测ID保留。'),
                dict(title='多属性事件判定', count=summary['change_events'], detail='比较同一实体相邻状态，记录前后值、时间区间与证据。真实变化需要身份和对应属性证据；未拍到不等于消失，首次入档不等于出现。'),
                dict(title='查询与可视化', count=summary['states'], detail='SQLite保存状态、事件、候选、来源审计；按实体和截止时间查询。网页提供原图并排、时间线、质量分布与独立规则样例。')]
    return dict(meta=meta, summary=summary, provenance=provenance,
                coordinates={k: v for k, v in coordinates.items() if k not in ['observations', 'session_provenance']},
                candidates=identity['candidates'], observations=observations, events=events,
                histories=histories, demos=validation_examples(), pipeline=pipeline)


def publish_evolution(output, guide):
    output, guide = Path(output), Path(guide)
    guide.mkdir(parents=True, exist_ok=True)
    data = json.loads((output / 'memory-evolution-data.json').read_text())
    # Keep first load small. The full candidate audit is separately downloadable;
    # the review queue includes every priority pair plus a category-balanced
    # sample of other candidates, and clearly reports its display scope.
    all_candidates = data['candidates']
    queue = [c for c in all_candidates if c['status'] == 'review_priority']
    selected = {c['id'] for c in queue}
    by_category = defaultdict(list)
    for c in all_candidates:
        if c['id'] not in selected:
            by_category[c['category']].append(c)
    for rows in by_category.values():
        queue.extend(rows[:50])
    data['candidates'] = queue
    data['meta']['candidate_display_count'] = len(queue)
    data['meta']['candidate_total_count'] = len(all_candidates)
    data['meta']['candidate_display_scope'] = 'all review_priority pairs plus top 50 nonpriority pairs per category; full audit is downloadable'
    # Only referenced comparisons/histories need previews; the DB retains every
    # full-resolution source. All candidate images are actual source frames.
    used = {oid for c in data['candidates'] for oid in (c['source_id'], c['target_id'])}
    used |= {oid for h in data['histories'] for oid in h['observation_ids']}
    used |= {r['observation_id'] for r in data['provenance']['records']}
    db = sqlite3.connect(output / 'memory.sqlite3')
    # Native motion uses different actual endpoint frames. A single
    # representative image repeated twice would hide the observed difference.
    for event in data['events']:
        if event['type'] != 'native_motion':
            continue
        row = json.loads(db.execute('SELECT payload FROM observations WHERE id=?', (event['source_observation_id'],)).fetchone()[0])
        for side, time in [('source', event['start']), ('target', event['end'])]:
            sample = min(row['samples'], key=lambda s: abs(s['time'] - time))
            if abs(sample['time'] - time) > 1e-6:
                raise ValueError('native motion endpoint has no exact source frame')
            image_path = Path(row['rgb_path']).parent / f"{sample['frame']:06d}.png"
            name = 'evolution-' + event['id'] + '-' + side + '.png'
            with Image.open(image_path) as image:
                image.thumbnail((800, 600))
                image.convert('RGB').save(guide / name, optimize=True)
            event[side + '_image'] = name
            event[side + '_frame'] = sample['frame']
    for index, oid in enumerate(sorted(used)):
        row = json.loads(db.execute('SELECT payload FROM observations WHERE id=?', (oid,)).fetchone()[0])
        if not row.get('rgb_path'):
            continue
        dest = guide / ('evolution-image-' + oid + '.png')
        with Image.open(row['rgb_path']) as image:
            image.thumbnail((800, 600))
            image.convert('RGB').save(dest, optimize=True)
        if row.get('crop_path') and Path(row['crop_path']).is_file():
            cropname = 'evolution-crop-' + oid + '.png'
            with Image.open(row['crop_path']) as image:
                image.thumbnail((400, 400))
                image.convert('RGB').save(guide / cropname, optimize=True)
            data['observations'][oid]['crop'] = cropname
        if index % 1000 == 0:
            print('Publishing actual observation images:', index, '/', len(used), flush=True)
    db.close()
    data['observations'] = {oid: o for oid, o in data['observations'].items() if oid in used}
    write_json(guide / 'memory-evolution-data.json', data)
    shutil.copyfile(Path(__file__).with_name('evolution.html'), guide / '实体变化记忆.html')
    docs = Path(__file__).resolve().parents[2] / 'docs'
    if docs.is_dir():
        shutil.copyfile(docs / 'FULL_PIPELINE.svg', guide / 'memory-full-pipeline.svg')
        shutil.copyfile(docs / 'EVOLUTION_PIPELINE.svg', guide / 'memory-evolution-pipeline.svg')
    for name in ['evolution-manifest.json', 'provenance-audit.json', 'identity-audit.json', 'coordinate-audit.json']:
        shutil.copyfile(output / name, guide / name)
    shutil.copyfile(Path(__file__).with_name('portal.html'), guide / 'index.html')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runtime', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--db', type=Path, required=True, help='Base observation registry, before evolution derivation')
    p.add_argument('--guide', type=Path)
    p.add_argument('--evidence', type=Path)
    p.add_argument('--activate', action='store_true')
    p.add_argument('--resume-audits', action='store_true')
    a = p.parse_args()
    build_evolution(a.runtime, a.output, a.db, a.guide, a.evidence, a.activate, a.resume_audits)


if __name__ == '__main__':
    main()
