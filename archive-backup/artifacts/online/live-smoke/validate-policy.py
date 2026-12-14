"""Replay saved real model output, preserving observed/available call order.

This does not rerun segmentation, tracking, DAM, poses or map integration.
Both variants use the current bridge category function, isolating the effect
of session_local identity policy from the category parser fix.
"""
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3

from park_memory.live_bridge import SESSION_LOCAL_CATEGORIES, coarse_category
from park_memory.online import OnlineMemory


BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_variant(enforce):
    name = 'policy-enforced' if enforce else 'policy-control'
    path = BASE / (name + '.sqlite3')
    if path.exists():
        raise FileExistsError(f'Preserve earlier reports; choose a fresh output: {path}')
    packets = read_rows(BASE/'run/frame-packets.ndjson')
    by_key = {(p['session_id'], str(p['frame_id'])): p for p in packets}
    calls, results = [], []
    with OnlineMemory(path) as memory:
        for saved in read_rows(BASE/'run/ingestion-results.ndjson'):
            if 'memory' in saved:
                before = saved['memory']
                packet = deepcopy(by_key[(before['session_id'], str(before['frame_id']))])
                for obs in packet['observations']:
                    obs['category'] = coarse_category(obs['description'])
                    policy = 'session_local' if enforce and obs['category'] in SESSION_LOCAL_CATEGORIES else 'persistent'
                    obs['evidence']['identity_policy'] = policy
                calls.append({'operation': 'ingest', 'packet': packet})
                results.append(memory.ingest(packet))
            else:
                assert saved['status'] == 'revised', saved['status']
                category = coarse_category(saved['description'])
                evidence = {**saved['evidence'], 'identity_policy':
                            'session_local' if enforce and category in SESSION_LOCAL_CATEGORIES else 'persistent'}
                args = dict(session_id=saved['session_id'], track_id=saved['track_id'],
                            description=saved['description'], category=category,
                            observed_at=saved['observed_at'], available_at=saved['available_at'], evidence=evidence)
                calls.append({'operation': 'revise_semantics', 'arguments': args})
                results.append(memory.revise_semantics(**args))
        snapshot = memory.snapshot(entity_limit=None, map_limit=0)
        alias_rows = [dict(alias_id=r[0], entity_id=r[1], available_at=r[2], reason=r[3])
                      for r in memory.db.execute('SELECT * FROM online_aliases')]
        cross_session = []
        for entity in snapshot['entities']:
            history = memory.history(entity['entity_id'])
            sessions = dict(Counter(o['session_id'] for o in history['observations']))
            if len(sessions) > 1:
                cross_session.append(dict(entity_id=entity['entity_id'], category=entity['category'],
                    description=entity['description'], sessions=sessions,
                    identity_policy=entity.get('identity_policy', 'persistent')))
        original_man_id = 'entity-a3c27547a413bf3aaf36df54'
        man_history = memory.history(original_man_id)
        man_sessions = dict(Counter(o['session_id'] for o in man_history['observations']))
    for suffix, rows in [('calls', calls), ('results', results)]:
        (BASE/(name+'-'+suffix+'.ndjson')).write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in rows))
    return dict(database=path.name, counts=snapshot['counts'],
        operations=dict(Counter(c['operation'] for c in calls)),
        aliases=alias_rows, cross_session_entities=cross_session,
        dynamic_cross_session_entities=[e for e in cross_session if e['category'] in SESSION_LOCAL_CATEGORIES],
        original_man_id=original_man_id, original_man_history_sessions=man_sessions,
        calls=name+'-calls.ndjson', results=name+'-results.ndjson')


control = run_variant(False)
enforced = run_variant(True)
assert control['dynamic_cross_session_entities'], 'control must reproduce an unsafe dynamic association'
assert not enforced['dynamic_cross_session_entities'], 'session_local policy failed to isolate a dynamic entity'
assert len(control['original_man_history_sessions']) == 2
assert len(enforced['original_man_history_sessions']) == 1
assert control['counts']['frames'] == enforced['counts']['frames'] == 120
assert control['counts']['observations'] == enforced['counts']['observations'] == 4934
assert control['operations'] == enforced['operations'] == {'ingest': 120, 'revise_semantics': 60}
report = dict(test='saved_real_model_output_identity_policy_replay', status='passed',
    created_at=datetime.now(timezone.utc).isoformat(), new_model_execution=False,
    session_local_categories=sorted(SESSION_LOCAL_CATEGORIES),
    procedure='Replay original frame-ingest/semantic-revision log order, keeping sensor timestamps and semantic observed_at/available_at unchanged. Both variants use the same new category parser; only identity_policy differs.',
    input_hashes={name:hash_file(BASE/name) for name in ['run/frame-packets.ndjson','run/ingestion-results.ndjson','result-first-session.json','result-next-session.json']},
    code_hashes={name:hash_file(ROOT/name) for name in ['src/park_memory/online.py','src/park_memory/live_bridge.py']},
    control=control, enforced=enforced,
    acceptance=dict(original_man_not_linked_across_sessions=True,
                    dynamic_cross_session_entities_zero=True,
                    frame_and_observation_counts_preserved=True,
                    original_model_output_and_reports_untouched=True),
    limitations=['Saved-output policy replay, not a new end-to-end DAAAM execution.',
                 'Localization, positions, embeddings, map points and model descriptions are frozen original output.',
                 'Any surviving entity matches remain machine-supported, not independently verified identities.',
                 'Recognized people, vehicles and worn clothing are session-local; no cross-session person identity is inferred from appearance or worn parts.',
                 'Existing historical databases are not retroactively rewritten; this validates the policy for new ingestion.'])
(BASE/'policy-validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
print(json.dumps({key:report[key] for key in ['status','acceptance']}))
print('control cross-session categories:', [e['category'] for e in control['cross_session_entities']])
print('enforced cross-session categories:', [e['category'] for e in enforced['cross_session_entities']])
