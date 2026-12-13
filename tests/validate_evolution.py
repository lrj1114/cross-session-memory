"""Read-only acceptance of a real evolution snapshot, independent of scene truth."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3
from park_memory.shared_coordinates import sha256
from park_memory.query import history


def validate(output, guide):
    output, guide = Path(output).resolve(), Path(guide).resolve()
    manifest = json.loads((output / 'evolution-manifest.json').read_text())
    db = sqlite3.connect((output / 'memory.sqlite3').as_uri() + '?mode=ro', uri=True)
    source = sqlite3.connect(Path(manifest['inputs']['source_database']).as_uri() + '?mode=ro', uri=True)
    assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    assert not db.execute('PRAGMA foreign_key_check').fetchall()
    rows = {r['id']: r for p, in db.execute('SELECT payload FROM observations') for r in [json.loads(p)]}
    original = {r['id']: r for p, in source.execute('SELECT payload FROM observations') for r in [json.loads(p)]}
    assert set(rows) == set(original)
    assert all(r['entity_id'] == original[oid]['entity_id'] for oid, r in rows.items())
    assert sha256(manifest['inputs']['source_database']) == manifest['inputs']['source_sha256']
    timestamp_cache = {}
    for sid, p in db.execute('SELECT id,payload FROM sessions'):
        timestamp_cache[sid] = json.loads((Path(json.loads(p)['dataset']) / 'timestamps.json').read_text())
    repaired = []
    for oid, row in rows.items():
        assert row['samples'] and Path(row['rgb_path']).is_file()
        assert row['samples'][0]['time'] == row['first'] and row['samples'][-1]['time'] == row['last']
        assert any(s['frame'] == row['representative_frame'] for s in row['samples'])
        assert all(abs(s['time'] - timestamp_cache[row['session_id']][s['frame']]) <= 1e-6 for s in row['samples'])
        if row.get('provenance_repair'):
            repaired.append(row)
            assert not original[oid]['samples']
            assert sha256(row['rgb_path']) == row['provenance_repair']['representative_rgb_sha256']
    assert len(repaired) == manifest['summary']['source_recovered'] == 362
    states = [json.loads(p) for p, in db.execute('SELECT payload FROM state_revisions')]
    events = [json.loads(p) for p, in db.execute('SELECT payload FROM change_events')]
    assert len(states) == len(rows)
    assert len(events) == manifest['summary']['change_events']
    assert all(s['available_at'] >= s['end'] for s in states)
    assert not any(e.get('demo') or e['status'] == 'confirmed' for e in events)
    assert all(e['start'] <= e['end'] <= e['available_at'] for e in events)
    for e in events:
        assert all(oid in rows for oid in e['observation_ids'])
        probe = history(output / 'memory.sqlite3', e['entity_id'], e['available_at'] - .01)
        assert e['id'] not in {v['id'] for v in probe['change_events'] + probe['events']}
    coordinates = json.loads((output / 'coordinate-audit.json').read_text())
    assert coordinates['located'] + coordinates['unlocated'] == len(rows)
    assert set(coordinates['observations']) == set(rows)
    assert not any(v['accuracy_accepted'] for v in coordinates['observations'].values())
    candidates = json.loads((output / 'identity-audit.json').read_text())['candidates']
    for pair in candidates:
        a, b = rows[pair['source_id']], rows[pair['target_id']]
        assert a['session_id'] != b['session_id']
        assert a.get('entity_scope', 'individual') == b.get('entity_scope', 'individual')
        assert not pair['auto_merged'] and not pair['identity_confirmed']
    page = json.loads((guide / 'memory-evolution-data.json').read_text())
    assert page['summary'] == manifest['summary']
    media = {o['image'] for o in page['observations'].values() if o.get('image')}
    media |= {e[k] for e in page['events'] for k in ['source_image', 'target_image'] if e.get(k)}
    assert all((guide / name).is_file() for name in media)
    assert len(page['demos']) == 7 and all(e['demo'] for e in page['demos'])
    assert len([c for c in page['candidates'] if c['status'] == 'review_priority']) == manifest['summary']['priority_candidates']
    db.close(); source.close()
    result = dict(record_count=len(rows), recovered_sources=len(repaired), states=len(states), real_change_records=len(events),
                  candidate_count=len(candidates), displayed_candidates=len(page['candidates']), published_images=len(media),
                  event_types=dict(Counter(e['type'] for e in events)), original_ids_preserved=True,
                  original_snapshot_unchanged=True, timestamps_and_source_images_checked=True,
                  foreign_keys='ok', sqlite_integrity='ok', future_state_leakage=False, demo_records_in_real_db=0,
                  independent_scene_truth_validated=False)
    (output / 'acceptance.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--guide', required=True)
    args = parser.parse_args()
    validate(args.output, args.guide)
