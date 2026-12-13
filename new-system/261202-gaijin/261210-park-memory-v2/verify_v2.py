"""Verify the published database and exercise writes in an isolated temporary database."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from ledger import DB, HERE, LEGACY, PROJECT, apply_session, connect, decide, groups, ledger_counts, migrate
from person_memory import ingest


def baseline():
    with connect(DB) as db:
        assert db.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
        assert not db.execute('PRAGMA foreign_key_check').fetchall()
        entries = db.execute('''SELECT source_frame_path FROM entity_observations WHERE source_frame_path IS NOT NULL
                              UNION SELECT value FROM events,json_each(evidence_paths)''').fetchall()
        assert entries and all((PROJECT / row[0]).is_file() for row in entries)
        return {'evidence_files': len(entries), **ledger_counts()}


def fixture_db(path, cold):
    migrate(path)
    with connect(path) as db:
        event_a = db.execute("SELECT event_id FROM events WHERE session_id='20260813_152548' AND event_type='human_activity'").fetchone()[0]
        event_b = db.execute("SELECT event_id FROM events WHERE session_id='20260827_151638' AND event_type='human_activity'").fetchone()[0]
    known_times = HERE / 'sessions/20260813_152548/timestamps.json'
    refs = [(known_times.parent / 'rgb' / f'{frame:06d}.png').relative_to(PROJECT).as_posix()
            for frame in (0, 1)]
    audit = (HERE / 'audit/intake.json').relative_to(PROJECT).as_posix()
    test_localization = {'accepted': True, 'method': 'validated_replay', 'map_version': 'map_v1',
                         'audit_path': audit, 'median_residual_m': 0.01,
                         'T_master_from_session': [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]}

    def item(track, label, x, y=130, verified=False):
        return {'track_id': track, 'position_m': [x, y, 0], 'class_name': label, 'evidence_paths': refs,
                'mobility': 'movable', 'verified_unchanged': verified, 'source_frame_path': refs[0],
                'bbox_2d': [10, 12, 25, 30]}

    def payload(day, tracks, **extra):
        return {'session_id': f'202609{day:02d}_100000', 'captured_at': f'2026-09-{day:02d}T10:00:00+00:00',
                'localization': test_localization, 'tracks': tracks, 'complete_patrol': True, **extra}

    def pending(sid, kind):
        with connect(path) as db:
            return [r['review_id'] for r in db.execute('''SELECT review_id FROM review_queue WHERE session_id=?
                AND change_subtype=? AND state='pending' ''', (sid, kind))]

    close_chain = [item('cone-a','traffic_cone', 80), item('cone-b','traffic_cone', 83.7),item('cone-c','traffic_cone', 87.4)]
    assert len(groups(close_chain)) == 1  # Endpoints are 7.4m apart.
    alt_box = [18, 20, 32, 38]
    timed_bus = {**item('bus-a','bus',95),'valid_interval':[1,2], 'bbox_2d': [30, 30, 10, 10],
                 'review_views': [{'frame':1,'image_path':refs[1],'bbox_2d':alt_box,'box_source':'tracked_segmentation'}]}
    first = payload(21, close_chain + [timed_bus,item('cart-a','cart',108),item('bench-a','bench',140)],
                    timestamps_path=known_times.relative_to(PROJECT).as_posix())
    try:
        apply_session({**first,'localization':{**test_localization,'accepted':False}},path)
    except ValueError as exc:
        assert 'localization' in str(exc)
    else:
        raise AssertionError('Unaccepted localization entered the ledger')
    missing = {**item('missing-box', 'bench', 140), 'bbox_2d': None}
    try:
        apply_session({**first, 'tracks': [missing]}, path)
    except ValueError as exc:
        assert 'needs review' in str(exc) and 'missing-box' in str(exc)
    else:
        raise AssertionError('Unboxed positive candidate entered the ledger')
    assert apply_session(first, path)['appeared_pending'] == 4
    assert apply_session(first, path)['already_applied']
    for rid in pending(first['session_id'], 'appeared'):
        assert decide(rid, 'accept', '验证候选分支', path)['state'] == 'accepted'
    with connect(path) as db:
        cart = db.execute("SELECT entity_id FROM entities WHERE class_name='cart' AND first_seen_seq=3").fetchone()[0]
        bench = db.execute("SELECT entity_id FROM entities WHERE class_name='bench' AND first_seen_seq=3").fetchone()[0]
        timed = db.execute('''SELECT e.event_time_s,e.details_json FROM events e JOIN entities a USING(entity_id)
                             WHERE e.session_id=? AND a.class_name='bus' ''',(first['session_id'],)).fetchone()
        assert timed[0] == json.loads(known_times.read_text())[1] and json.loads(timed[1])['frame_end'] == 2
        bus_image = db.execute('''SELECT source_frame_path,bbox_2d,evidence_json FROM entity_observations
                                  JOIN entities USING(entity_id) WHERE session_id=? AND class_name='bus' ''',
                               (first['session_id'],)).fetchone()
        assert bus_image['source_frame_path'] == refs[1] and json.loads(bus_image['bbox_2d']) == alt_box
        stored_view = json.loads(bus_image['evidence_json'])['review_views'][0]
        assert stored_view['path'] == refs[1] and stored_view['box'] == alt_box
        group_rows = db.execute('''SELECT observation_kind,source_frame_path,bbox_2d,evidence_json
                                   FROM entity_observations JOIN entities USING(entity_id)
                                   WHERE session_id=? AND entity_kind='group' ''', (first['session_id'],)).fetchall()
        assert len(group_rows) == 4 and all(row['source_frame_path'] and row['bbox_2d'] for row in group_rows)
        leader = next(row for row in group_rows if row['observation_kind'] == 'seen')
        assert json.loads(leader['evidence_json'])['representative_member_track_id'] == 'cone-a'
    rail = item('rail-far','railing',150)
    rail['outside_map_distance_m'] = 14
    rail['observer_outside_map_distance_m'] = 16
    second = payload(22, close_chain[:2] + [item('bus-b','bus', 95.4), item('grate','drain_grate', 92), rail],
                     absence_candidates=[{'entity_id': cart,'evidence_paths': refs}])
    result = apply_session(second,path)
    assert result['group_modified_pending'] == result['identity_pending'] == result['departed_pending'] == 1
    assert result['outside_map'] == result['grate'] == 1
    for action in ('group_modified','replaced','departed'):
        rid, = pending(second['session_id'], action)
        decide(rid, 'accept', '验证候选分支', path)
        assert decide(rid, 'accept', '验证候选分支', path)['already_decided']
    reduced = payload(23,[item('bus-c','bus',95.2,verified=True)] + close_chain[:1])
    applied = apply_session(reduced,path)
    assert applied['refreshed'] == 1 and applied['group_modified_pending'] == 1
    for day in range(24,32):
        if day == 31:
            next_patrol = payload(30,[item('bus','bus',95.2,verified=True)])
            next_patrol.update(session_id='20261001_100000',captured_at='2026-10-01T10:00:00+00:00')
        else:
            next_patrol = payload(day,[item('bus','bus',95.2,verified=True)])
        apply_session(next_patrol,path)
    with connect(path) as db:
        assert db.execute('SELECT status FROM entities WHERE entity_id=?',(bench,)).fetchone()[0] == 'archived'
        assert db.execute('SELECT count(*) FROM events WHERE change_subtype=\'group_modified\'').fetchone()[0] == 1
        assert not db.execute('PRAGMA foreign_key_check').fetchall()

    site = json.loads((LEGACY / 'sign-review/entrance-left-site.json').read_text())
    group_id = 'group:' + site['id']
    with connect(path) as db:
        db.execute("""INSERT INTO entities
            (entity_id,class_name,mobility,status,position_m,first_seen_seq,last_seen_seq,desc_zh,entity_kind)
            VALUES (?,'temporary_sign','movable','live',?,2,2,?,'group')""",
                   (group_id, json.dumps(site['center_m']), site['name_zh']))
    local_candidate = {**item('local-sign', 'sign', 0), 'position_m': site['center_m']}
    visit = payload(30, [local_candidate, item('ordinary-sign', 'sign', 120)],
                    dataset_path=known_times.parent.relative_to(PROJECT).as_posix(),
                    entrance_sign_reviews={site['id']: {'site_id': site['id'], 'status': 'partial'}})
    visit.update(session_id='20261002_100000', captured_at='2026-10-02T10:00:00+00:00')
    result = apply_session(visit, path)
    assert result['entrance_sign_unresolved_candidates'] == {site['id']: 1}
    assert len(pending(visit['session_id'], 'appeared')) == 1
    assert apply_session(visit, path)['already_applied']
    with connect(path) as db:
        sign_evidence = db.execute("""SELECT evidence_json FROM entity_observations
            WHERE session_id=? AND entity_id=? AND observation_kind='state'""",
                                   (visit['session_id'], group_id)).fetchone()[0]
        candidates = json.loads(sign_evidence)['sign_review']['ordinary_candidates']
        assert [row['track_id'] for row in candidates] == ['local-sign']

    vector = np.zeros(512,dtype=np.float32)
    vector[0] = 1
    frame = {'face_bbox_2d':[0,0,100,100], 'landmarks':[[30,30],[70,30],[50,50],[40,70],[60,70]],
             'yaw_deg':5,'pitch_deg':-2,'landmarks_visible':[True]*5,'laplacian_variance':150,
             'embedding':vector, 'position_m':[1,2,3]}
    track_a = {'track_id':'fixture-a','frames':[{**frame,'frame':12},{**frame,'frame':23}], 'event_ids':[event_a]}
    track_b = {'track_id':'fixture-b','frames':[{**frame,'frame':61},{**frame,'frame':72}], 'event_ids':[event_b]}
    ambiguous = {'track_id':'fixture-c','frames':[{**frame,'frame':12},{**frame,'frame':12}], 'event_ids':[]}
    kwargs = {'db_path':path,'cold_root':cold,'enabled':True}
    assert ingest('20260813_152548',[track_a,ambiguous],'synthetic',**kwargs) == {'created':1,'anonymous_only':1}
    assert ingest('20260827_151638',[track_b],'synthetic',**kwargs) == {'linked':1}
    assert ingest('20260827_151638',[track_b],'synthetic',**kwargs) == {'already_ingested':1}
    with connect(path) as db:
        assert db.execute("SELECT count(*) FROM entities WHERE entity_type='person'").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM graph_edges WHERE edge_type='PARTICIPATED_IN'").fetchone()[0] == 2
    assert np.load(cold/'20260827_151638/face_emb.npy',allow_pickle=False).shape == (1,512)
    return {'single_link_group': 'passed','group_modified': 'passed','review_replay': 'passed','unchanged_fast_path': 'passed',
            'archive_after_ten_patrols': 'passed', 'temporary_outside_map': 'passed',
            'reject_unaccepted_localization': 'passed', 'event_time_from_frame_timestamps': 'passed',
            'entrance_sign_pending_isolation': 'passed',
            'face_two_frames_and_model_scoped_match': 'passed','synthetic_fixture_only':True}


def main():
    with TemporaryDirectory(prefix='park-v2-check-') as location:
        base = Path(location)
        result = {'published': baseline(), 'isolated_write_checks': fixture_db(base/'test.sqlite3',base/'cold')}
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
