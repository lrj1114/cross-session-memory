"""Archive inspection must preserve source frames, causal provenance and memory."""
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from park_memory.raw_comparison import RawComparison
from park_memory.memory_storage import MemoryStorage


class RawComparisonTests(unittest.TestCase):
    def test_raw_storage_preserves_original_description_and_pages_exact_rows(self):
        storage=MemoryStorage(self.viewer)
        raw=storage.entity('new','new-entity',0,1)
        self.assertEqual(raw['observations_total'],3)
        self.assertEqual(raw['raw_observations'][0]['data']['description'],'')
        self.assertEqual(raw['raw_semantic_revisions'][0]['description'],'A red fire extinguisher.')
        self.assertEqual(raw['next_offset'],1)
        later=storage.entity('new','new-entity',1,2)
        self.assertEqual([r['observation_id'] for r in later['raw_observations']],['new-run-1','new-run-2'])
        self.assertIsNone(later['next_offset'])
        self.assertTrue(raw['read_only'])
        with self.assertRaises(KeyError):storage.entity('new','historical-only')
        with self.assertRaises(ValueError):storage.entity('new','new-entity',-1,20)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.raw = self.folder/'raw-stream'
        self.raw.mkdir()
        self.images = self.raw/'evidence'
        self.images.mkdir()
        self.dataset = self.folder/'source'
        self.dataset.mkdir()
        (self.dataset/'timestamps.json').write_text(json.dumps([100., 100.1, 100.2, 100.3]))
        self.write(self.raw/'config.json', dict(query_session='26', query_dataset=str(self.dataset),
                   coordinate_frame='first-native', map_axes=[0, 1]))
        self.write(self.raw/'comparison.json', dict(session_id='26', baseline_run='old-run', native_run='new-run'))
        self.write(self.folder/'manifest.json', dict(video=dict(url='/video', duration_s=.25),
                   video_sync=dict(last_video_source_timestamp=100.2)))
        self.keys = []
        for frame in range(4):
            payload = ('source '+str(frame)).encode()
            key = hashlib.sha256(payload).hexdigest()
            (self.images/(key+'.jpg')).write_bytes(payload)
            self.keys.append(key)
        self.old = self.make_run('old-run', [0, 2], 'old-entity', category='manhole_cover', description='manhole cover')
        self.new = self.make_run('new-run', [0, 1, 2], 'new-entity')
        revision = dict(revision_id='caption-1', entity_id='new-entity', session_id='26-new-run',
                        track_id='track-new-entity', observed_at=100., available_at=101.,
                        description='A red fire extinguisher.', category='fire_extinguisher', current_applied=True,
                        evidence=self.evidence(0))
        self.new.execute('INSERT INTO online_semantic_revisions(entity_id,data) VALUES (?,?)',
                         ('new-entity', json.dumps(revision)))
        self.new.commit()
        timeline = [dict(frame_id=frame, timestamp=100.+frame*.1,
                         camera_position=None if frame == 0 else [float(frame), 2., 3.],
                         camera=None if frame == 0 else dict(forward=[0., 1.], hfov_deg=89., source='current_raw_rgbd_pose'),
                         latest_frame=dict(image_url='/raw-evidence/'+self.keys[frame], image_width=640, image_height=360),
                         localization=dict(status='unlocalized' if frame == 0 else 'localized')) for frame in [0, 1, 2]]
        (self.raw/'new-run'/'timeline.ndjson').write_text(''.join(json.dumps(row)+'\n' for row in timeline))
        self.viewer = RawComparison(self.folder)

    def tearDown(self):
        self.old.close()
        self.new.close()
        self.temp.cleanup()

    def write(self, path, data):
        path.write_text(json.dumps(data))

    def evidence(self, frame):
        return dict(frame_id=frame, source_frame_id=frame, observed_at=100.+frame*.1,
                    available_at=100.+frame*.1, sha256=self.keys[frame], image_width=640, image_height=360,
                    bbox=[frame+1., 2., frame+11., 20.], bbox_source='current_mask')

    def make_run(self, name, frames, entity, category='unknown', description=''):
        root = self.raw/name
        root.mkdir()
        self.write(root/'status.json', dict(status='completed', running=False, processed_frames=len(frames),
                   input_frames=4, dropped_frames=0, fps=5., coordinate_frame='first-native',
                   state=dict(camera_position=[999., 999., 999.], trajectory=[[999., 999., 999.]])))
        db = sqlite3.connect(root/'live.sqlite3')
        db.executescript('''
            CREATE TABLE online_sessions(session_id TEXT);
            CREATE TABLE online_frames(session_id TEXT,frame_id TEXT,timestamp REAL,delta TEXT);
            CREATE TABLE online_observations(observation_id TEXT,entity_id TEXT,session_id TEXT,frame_id TEXT,timestamp REAL,data TEXT,association TEXT);
            CREATE TABLE online_entities(entity_id TEXT,data TEXT);
            CREATE TABLE online_aliases(alias_id TEXT,entity_id TEXT);
            CREATE TABLE online_semantic_revisions(entity_id TEXT,data TEXT);
            CREATE TABLE online_events(entity_id TEXT,data TEXT);
        ''')
        db.execute('INSERT INTO online_sessions VALUES (?)', ('historical',))
        db.execute('INSERT INTO online_sessions VALUES (?)', ('26-'+name,))
        entity_data = dict(entity_id=entity, category=category, description=description, position=[99., 99., 99.],
                           first_seen=1., last_seen=200., observation_count=1000)
        db.execute('INSERT INTO online_entities VALUES (?,?)', (entity, json.dumps(entity_data)))
        for frame in frames:
            self.add_frame(db, name, frame, entity, category, description)
        historical = dict(entity_id='historical-only', track_id='historical', category='fire_hydrant',
                          description='fire hydrant', timestamp=1., frame_id='0', session_id='historical', position=[8., 9., 10.])
        db.execute('INSERT INTO online_observations VALUES (?,?,?,?,?,?,?)', ('historic', 'historical-only', 'historical', '0', 1., json.dumps(historical), '{}'))
        db.commit()
        return db

    def add_frame(self, db, name, frame, entity, category='unknown', description=''):
        timestamp = 100.+frame*.1
        db.execute('INSERT INTO online_frames VALUES (?,?,?,?)', ('26-'+name, str(frame), timestamp,
                   json.dumps(dict(localization=dict(status='localized', no_query_pose_input=True)))))
        data = dict(entity_id=entity, track_id='track-'+entity, category=category, description=description,
                    timestamp=timestamp, frame_id=str(frame), session_id='26-'+name, position=[float(frame), 1., 2.],
                    identity_status='supported', localization_status='localized', evidence=self.evidence(frame),
                    attributes=dict(semantic_status='awaiting_dam_description' if not description else 'model_detection_unverified'))
        db.execute('INSERT INTO online_observations VALUES (?,?,?,?,?,?,?)', (name+'-'+str(frame), entity, '26-'+name,
                   str(frame), timestamp, json.dumps(data), json.dumps(dict(status='supported'))))

    def test_exact_source_frame_never_reuses_adjacent_result(self):
        state = self.viewer.state(.11)
        self.assertEqual(state['frame_id'], 1)
        self.assertFalse(state['runs']['old']['exact_frame'])
        self.assertIsNone(state['runs']['old']['frame'])
        current = state['runs']['new']['frame']
        self.assertEqual(current['frame_id'], 1)
        self.assertEqual(current['annotations'][0]['bbox'], self.evidence(1)['bbox'])
        self.assertEqual(current['image_url'], '/raw-evidence/'+self.keys[1])

    def test_list_thumbnail_uses_current_observation_not_future_semantic_source(self):
        for at,frame in [(0.,0),(.11,1),(.21,2)]:
            e=self.viewer.state(at)['runs']['new']['entities'][0]
            self.assertIn(self.keys[frame],e['thumbnail_url'])
            self.assertEqual(str(e['thumbnail_frame_id']),str(frame))
            self.assertLessEqual(e['thumbnail_timestamp'],100.+at)
        h=self.viewer.history('new','new-entity')
        self.assertEqual(h['observation_segments'][0]['frame_count'],3)

    def test_current_targets_explain_depth_and_map_pose_independently(self):
        # A recognized box is not a depth measurement. Do not borrow the
        # entity's earlier coordinates when this source frame has no position.
        def set_location(position, camera_point):
            raw = json.loads(self.new.execute('SELECT data FROM online_observations WHERE observation_id=?', ('new-run-2',)).fetchone()[0])
            raw['position'] = position
            raw['evidence']['camera_position'] = camera_point
            self.new.execute('UPDATE online_observations SET data=? WHERE observation_id=?', (json.dumps(raw), 'new-run-2'))
            self.new.commit()
        state = self.viewer.state(.2)['runs']['new']
        self.assertEqual(state['frame']['annotations'][0]['map_status'], 'located')
        self.assertEqual(state['frame']['annotations'][0]['position'], [2., 1., 2.])
        set_location(None, None)
        state = self.viewer.state(.2)['runs']['new']
        self.assertEqual(state['frame']['annotations'][0]['map_status'], 'depth_unavailable')
        self.assertIsNone(state['frame']['annotations'][0]['position'])
        self.assertEqual(state['entities'][0]['map_status'], 'depth_unavailable')
        set_location(None, [.5, .2, 4.])
        state = self.viewer.state(.2)['runs']['new']
        self.assertEqual(state['frame']['annotations'][0]['map_status'], 'pose_unavailable')
        chunk = self.viewer.playback_chunk(2, 1)
        self.assertEqual(chunk['frames'][0]['runs']['new']['frame']['annotations'][0]['map_status'], 'pose_unavailable')

    def test_identity_quarantine_does_not_erase_measured_world_geometry(self):
        raw = json.loads(self.new.execute('SELECT data FROM online_observations WHERE observation_id=?', ('new-run-2',)).fetchone()[0])
        raw.update(position=None, reported_position=[2.,1.,2.], identity_status='quarantined')
        raw['evidence']['camera_position']=[.2,.1,3.]
        self.new.execute('UPDATE online_observations SET data=?,association=? WHERE observation_id=?',
            (json.dumps(raw),json.dumps(dict(status='quarantined',reasons=['awaiting_semantics'])),'new-run-2'))
        self.new.commit()
        annotation=self.viewer.state(.2)['runs']['new']['frame']['annotations'][0]
        self.assertIsNone(annotation['position'])
        self.assertEqual(annotation['map_position'],[2.,1.,2.])
        self.assertEqual(annotation['map_status'],'located')
        self.assertEqual(annotation['map_position_source'],'saved_reported_world_position')

    def test_retrospective_geometry_is_separate_from_original_observation_and_camera(self):
        raw=json.loads(self.new.execute('SELECT data FROM online_observations WHERE observation_id=?',('new-run-1',)).fetchone()[0])
        raw['evidence']['camera_position']=[1.,2.,3.]
        self.new.execute('UPDATE online_observations SET data=? WHERE observation_id=?',(json.dumps(raw),'new-run-1'));self.new.commit()
        revision=self.folder/'geometry.json'
        self.write(revision,dict(source_run='new-run',source_session='26',hfov_deg=90.,report=dict(valid_frames=1,total_frames=4),
            frames=[dict(frame_id=1,timestamp=100.1,time=.1,world_T_camera=[[0,0,1,10],[1,0,0,20],[0,1,0,30],[0,0,0,1]])]))
        self.write(self.raw/'comparison.json',dict(session_id='26',baseline_run='old-run',native_run='new-run',geometry_revision=str(revision)))
        state=self.viewer.state(.11)['runs']['new'];a=state['frame']['annotations'][0]
        self.assertEqual(a['position'],[1.,1.,2.]);self.assertEqual(a['refined_map_position'],[13.,21.,32.])
        self.assertEqual(state['camera']['position'],[1.,2.,3.])
        self.assertEqual(state['refined_camera']['position'],[10.,20.,30.])
        self.assertTrue(state['refined_camera']['future_frames_used'])
        m=self.viewer.playback_manifest()['runs']['new']
        self.assertEqual(m['refined_trajectory'][0]['position'],[10.,20.,30.])
        self.assertNotEqual(m['trajectory'][1]['position'],m['refined_trajectory'][0]['position'])

    def test_final_caption_is_explicitly_retrospective_and_tracks_source(self):
        annotation = self.viewer.state(0.)['runs']['new']['frame']['annotations'][0]
        self.assertEqual(annotation['description'], 'A red fire extinguisher.')
        self.assertEqual(annotation['recorded_description'], '')
        self.assertEqual(annotation['semantic_mode'], 'final_saved_description')
        self.assertTrue(annotation['semantic_not_available_at_frame'])
        self.assertEqual(annotation['description_source_frame_id'], 0)
        self.assertEqual(annotation['semantic_available_at'], 101.)
        self.assertEqual(annotation['source_time_s'], 0.)
        self.assertEqual(annotation['available_time_s'], 1.)

    def test_scrubbing_reconstructs_positions_and_hides_unseen_history(self):
        forward = self.viewer.state(.21)['runs']['new']
        backward = self.viewer.state(0.)['runs']['new']
        self.assertEqual(len(forward['entities']), 1)
        self.assertEqual(forward['entities'][0]['position'], [2., 1., 2.])
        self.assertEqual(forward['entities'][0]['observation_count'], 3)
        self.assertEqual(backward['entities'][0]['position'], [0., 1., 2.])
        self.assertEqual(backward['entities'][0]['observation_count'], 1)
        self.assertEqual(backward['entities'][0]['first_seen'], 100.)
        self.assertNotIn('historical-only', [row['entity_id'] for row in forward['entities']])

    def test_missing_pose_is_not_filled_from_final_status_or_odometry(self):
        state = self.viewer.state(.21)
        self.assertIsNone(state['runs']['old']['camera'])
        self.assertEqual(state['runs']['old']['trajectory'], [])
        self.assertEqual(state['runs']['new']['camera']['position'], [2., 2., 3.])
        self.assertEqual(state['runs']['new']['camera']['forward'], [0., 1.])
        self.assertEqual(state['runs']['new']['trajectory'], [None, [1., 2., 3.], [2., 2., 3.]])

    def test_lost_pose_keeps_past_reference_separate_from_current_camera(self):
        path = self.raw/'new-run'/'timeline.ndjson'
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows[-1]['camera_position'] = None
        rows[-1]['camera'] = None
        path.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        self.viewer = RawComparison(self.folder)
        state = self.viewer.state(.21)['runs']['new']
        self.assertIsNone(state['camera'])
        prior = state['last_reliable_camera']
        self.assertEqual(prior['frame_id'], 1)
        self.assertEqual(prior['position'], [1., 2., 3.])
        self.assertAlmostEqual(prior['age_s'], .1)
        self.assertIsNone(self.viewer.state(0.)['runs']['new']['last_reliable_camera'])

    def test_history_preserves_per_observation_and_caption_source_images(self):
        history = self.viewer.history('new', 'new-entity')
        self.assertEqual(len(history['observations']), 3)
        self.assertEqual([row['overlay_frame']['image_url'] for row in history['observations']],
                         ['/raw-evidence/'+key for key in self.keys[:3]])
        revision = history['semantic_revisions'][0]
        self.assertEqual(revision['overlay_frame']['frame_id'], 0)
        self.assertEqual(revision['overlay_frame']['image_url'], '/raw-evidence/'+self.keys[0])
        self.assertEqual(history['history_scope'], 'current_run_only')
        with self.assertRaises(KeyError):
            self.viewer.history('../new-run', 'new-entity')

    def test_reading_does_not_modify_memory_or_create_another_database(self):
        before = {path: path.read_bytes() for path in self.raw.glob('*/live.sqlite3')}
        files = set(self.raw.rglob('*'))
        self.viewer.status()
        self.viewer.state(.21)
        self.viewer.history('old-run', 'old-entity')
        self.viewer.playback_manifest()
        self.viewer.playback_chunk(0, 4)
        self.assertEqual(files, set(self.raw.rglob('*')))
        for path, content in before.items():
            self.assertEqual(path.read_bytes(), content)

    def test_incomplete_run_refreshes_without_borrowing_future_results(self):
        missing = self.viewer.state(.3)
        self.assertIsNone(missing['runs']['new']['frame'])
        self.add_frame(self.new, 'new-run', 3, 'new-entity')
        self.new.commit()
        path = self.raw/'new-run'/'timeline.ndjson'
        row = dict(frame_id=3, timestamp=100.3, camera_position=[3., 2., 3.], camera=dict(forward=[1., 0.]))
        with path.open('a') as stream:
            stream.write(json.dumps(row))
        partial = self.viewer.state(.3)
        self.assertTrue(partial['runs']['new']['exact_frame'])
        self.assertIsNone(partial['runs']['new']['camera'])
        with path.open('a') as stream:
            stream.write('\n')
        complete = self.viewer.state(.3)
        self.assertEqual(complete['runs']['new']['camera']['position'], [3., 2., 3.])
        self.assertEqual(complete['runs']['new']['counts']['observations'], 4)

    def test_metadata_distinguishes_full_rgbd_from_shorter_video_and_no_accuracy_claim(self):
        status = self.viewer.meta()
        self.assertAlmostEqual(status['duration'], .3)
        self.assertAlmostEqual(status['video']['coverage_until'], .2)
        self.assertEqual(status['runs']['old']['processed_frames'], 2)
        self.assertEqual(status['runs']['new']['semantic_revisions'], 1)
        self.assertFalse(status['accuracy_validated'])
        self.assertTrue(status['read_only'])
        with self.assertRaises(ValueError):
            self.viewer.state(float('nan'))

    def test_source_image_only_resolves_configured_frame_and_has_session_cache_key(self):
        images = self.dataset/'rgb'
        images.mkdir()
        source = images/'000000.png'
        source.write_bytes(b'original input')
        self.assertEqual(self.viewer.source_image('0'), source.resolve())
        for value in ['../config', -1, 4, '000000']:
            with self.assertRaises((ValueError, KeyError)):
                self.viewer.source_image(value)
        state = self.viewer.state(0.)
        self.assertEqual(state['source_frame']['image_url'], '/comparison-source/0?session=26')
        self.assertEqual(state['source_frame']['frame_id'], 0)

    def test_aliases_merge_only_present_session_observations_and_resolve_history(self):
        self.new.execute('INSERT INTO online_aliases VALUES (?,?)', ('new-entity', 'canonical-entity'))
        self.new.execute('INSERT INTO online_entities VALUES (?,?)', ('canonical-entity', json.dumps(dict(
            entity_id='canonical-entity', category='fire_extinguisher', description='historical red extinguisher',
            first_seen=-100., last_seen=1000., observation_count=9999))))
        self.new.commit()
        state = self.viewer.state(.21)['runs']['new']
        self.assertEqual(len(state['entities']), 1)
        self.assertEqual(state['entities'][0]['entity_id'], 'canonical-entity')
        self.assertEqual(state['entities'][0]['observation_count'], 3)
        self.assertEqual(state['entities'][0]['first_seen'], 100.)
        history = self.viewer.history('new', 'new-entity')
        self.assertEqual(history['entity']['entity_id'], 'canonical-entity')
        self.assertEqual(len(history['observations']), 3)
        self.assertEqual(history['semantic_revisions'][0]['source_time_s'], 0.)

    def test_frame_only_skips_historical_observation_event_and_trajectory_work(self):
        event = dict(event_id='change-1', entity_id='new-entity', session_id='26-new-run',
                     timestamp=100.2, type='position_difference', status='confirmed',
                     before=[0., 1., 2.], after=[2., 1., 2.])
        self.new.execute('INSERT INTO online_events VALUES (?,?)', ('new-entity', json.dumps(event)))
        self.new.commit()
        full = self.viewer.state(.21)
        archive = self.viewer.archives['new']

        class NoHistoricalScan(dict):
            def items(self):
                raise AssertionError('frame-only must not reconstruct historical entities')

        class NoHistoricalIteration(list):
            def __iter__(self):
                raise AssertionError('frame-only must not scan historical events or trajectory')

        archive.entity_rows = NoHistoricalScan(archive.entity_rows)
        archive.events = NoHistoricalIteration(archive.events)
        archive.trajectory = NoHistoricalIteration(archive.trajectory)
        with patch.object(archive, '_observations', wraps=archive._observations) as observations:
            compact = self.viewer.state(.21, include_entities=False)
        # One exact-frame read, rather than the second read of every entity's
        # newest historical observation that full map reconstruction needs.
        self.assertEqual(observations.call_count, 1)
        self.assertEqual(observations.call_args.args[1], archive.observation_rows[2])
        self.assertEqual(compact['entity_scope'], 'frame_only')
        self.assertEqual(compact['source_frame'], full['source_frame'])
        for side in ['old', 'new']:
            row = compact['runs'][side]
            self.assertEqual(row['frame'], full['runs'][side]['frame'])
            self.assertEqual(row['camera'], full['runs'][side]['camera'])
            self.assertEqual(row['localization'], full['runs'][side]['localization'])
            self.assertEqual(row['entity_scope'], 'frame_only')
            for field in ['entities', 'events', 'trajectory']:
                self.assertNotIn(field, row)
            self.assertNotIn('entities', row['counts'])
        self.assertTrue(compact['runs']['new']['frame']['annotations'][0]['has_change'])

    def test_frame_only_missing_result_stays_empty_without_neighbor_or_pose_fallback(self):
        compact = self.viewer.state(.11, include_entities=False)
        old = compact['runs']['old']
        self.assertFalse(old['exact_frame'])
        self.assertIsNone(old['frame'])
        self.assertIsNone(old['camera'])
        self.assertNotIn('trajectory', old)
        self.assertEqual(compact['runs']['new']['frame']['frame_id'], 1)
        absent = self.viewer.state(.3, include_entities=False)
        self.assertIsNone(absent['runs']['old']['frame'])
        self.assertIsNone(absent['runs']['new']['frame'])

    def add_object(self, entity, description='', *, category='unknown', track=None, alias=None):
        row = dict(entity_id=entity, track_id=track or entity, category=category, description=description,
                   timestamp=100., frame_id='0', session_id='26-new-run', position=[1., 2., 3.],
                   identity_status='supported', evidence=self.evidence(0))
        self.new.execute('INSERT INTO online_observations VALUES (?,?,?,?,?,?,?)',
                         (entity+'-extra', entity, '26-new-run', '0', 100., json.dumps(row), '{}'))
        if alias:
            self.new.execute('INSERT INTO online_aliases VALUES (?,?)', (entity, alias))
        self.new.commit()

    def test_focus_hides_scene_masks_and_keeps_facilities_people_cones_and_benches(self):
        for entity, caption in [('plant', 'A dense green bush.'), ('sky', 'The sky is bright blue.'),
                                ('road', 'The road is paved.'), ('unknown', ''),
                                ('part', 'A tinted car window.'), ('bench', 'A wooden bench.'),
                                ('person', 'A man wearing a white shirt.'), ('cone', 'A traffic cone.')]:
            self.add_object(entity, caption)
        state = self.viewer.state(0.)['runs']['new']
        visible = {'new-entity', 'bench', 'person', 'cone'}
        self.assertEqual({a['entity_id'] for a in state['frame']['annotations']}, visible)
        self.assertEqual({a['entity_id'] for a in state['entities']}, visible)
        self.assertEqual(state['focus_policy']['counts']['annotations'], dict(raw=9, visible=4, hidden=5))
        self.assertEqual(state['focus_policy']['counts']['entities'], dict(raw=9, visible=4, hidden=5))
        self.assertEqual(state['counts']['annotations'], 4)
        self.assertEqual(state['counts']['entities'], 4)
        compact = self.viewer.state(0., include_entities=False)['runs']['new']
        self.assertEqual(compact['frame'], state['frame'])
        self.assertNotIn('entities', compact['focus_policy']['counts'])
        with self.assertRaises(KeyError):
            self.viewer.history('new', 'plant')
        self.assertEqual(len(self.viewer.history('new', 'bench')['observations']), 1)

    def test_filter_uses_each_track_caption_not_shared_final_entity_category(self):
        # A mask merged to the same canonical entity has no right to inherit
        # that entity's unrelated final fire-extinguisher category/description.
        self.add_object('unlabeled-mask', '', alias='new-entity')
        self.add_object('background-mask', 'A dense green bush.', alias='new-entity')
        state = self.viewer.state(0.)['runs']['new']
        self.assertEqual(len(state['frame']['annotations']), 1)
        self.assertEqual(state['frame']['annotations'][0]['display_name'], '灭火器')
        self.assertEqual(state['focus_policy']['counts']['annotations'], dict(raw=3, visible=1, hidden=2))
        self.assertEqual(len(state['entities']), 1)
        self.assertEqual(state['entities'][0]['display_name'], '灭火器')
        self.assertEqual(state['entities'][0]['position'], [0., 1., 2.])
        history = self.viewer.history('new', 'new-entity')
        self.assertEqual(len(history['observations']), 3)
        self.assertTrue(all(row['display_name'] == '灭火器' for row in history['observations']))

    def test_position_jitter_and_reworded_captions_do_not_redden_retained_entity(self):
        for index, kind in enumerate(['position_difference', 'description_difference', 'semantic_updated']):
            event = dict(event_id='noise-'+str(index), entity_id='new-entity', session_id='26-new-run',
                         timestamp=100., type=kind, status='candidate', before='before', after='after')
            self.new.execute('INSERT INTO online_events VALUES (?,?)', ('new-entity', json.dumps(event)))
        self.new.commit()
        for complete in [True, False]:
            state = self.viewer.state(0., include_entities=complete)['runs']['new']
            self.assertFalse(state['frame']['annotations'][0]['has_change'])
            if complete:
                self.assertFalse(state['entities'][0]['has_change'])
                self.assertEqual(state['counts']['change_entities'], 0)

    def test_playback_chunks_match_exact_frame_only_states_and_batch_observation_reads(self):
        self.viewer.status()
        archive = self.viewer.archives['new']
        with patch.object(archive, '_observations', wraps=archive._observations) as reads:
            chunk = self.viewer.playback_chunk(0, 4)
        self.assertEqual(reads.call_count, 1)
        self.assertEqual(len(reads.call_args.args[1]), 3)
        self.assertEqual(chunk['count'], 4)
        self.assertIsNone(chunk['next_start_frame'])
        for frame, row in enumerate(chunk['frames']):
            expected = self.viewer.state(frame*.1+.000001, include_entities=False)
            self.assertEqual(row['frame_id'], expected['frame_id'])
            self.assertEqual(row['source_frame'], expected['source_frame'])
            self.assertEqual(row['runs'], expected['runs'])
            for side in ['old', 'new']:
                for excluded in ['entities', 'events', 'trajectory']:
                    self.assertNotIn(excluded, row['runs'][side])
        self.assertIsNone(chunk['frames'][1]['runs']['old']['frame'])
        self.assertIsNone(chunk['frames'][3]['runs']['new']['frame'])
        with patch.object(archive, 'playback', wraps=archive.playback) as build:
            repeated = self.viewer.playback_chunk(0, 4)
        build.assert_not_called()
        self.assertEqual(repeated, chunk)
        repeated['frames'].clear()
        self.assertEqual(len(self.viewer.playback_chunk(0, 4)['frames']), 4)

    def test_live_caption_arrival_invalidates_playback_overlay_cache(self):
        before = self.viewer.playback_chunk(0, 3)
        self.assertEqual(before['frames'][0]['runs']['new']['frame']['annotations'][0]['display_name'], '灭火器')
        revision = dict(revision_id='caption-2', entity_id='new-entity', session_id='26-new-run',
                        track_id='track-new-entity', observed_at=100.2, available_at=102.,
                        description='A wooden bench.', category='bench', current_applied=True,
                        evidence=self.evidence(2))
        self.new.execute('INSERT INTO online_semantic_revisions(entity_id,data) VALUES (?,?)',
                         ('new-entity', json.dumps(revision)))
        self.new.commit()
        after = self.viewer.playback_chunk(0, 3)
        annotation = after['frames'][0]['runs']['new']['frame']['annotations'][0]
        self.assertEqual(annotation['display_name'], '长椅')
        self.assertEqual(annotation['description_source_frame_id'], 2)
        self.assertTrue(annotation['semantic_not_available_at_frame'])

    def test_playback_manifest_keeps_complete_pose_prefix_and_null_loss_breaks(self):
        # A >3000-frame prefix catches accidental use of the live map's
        # bounded tail. Missing positions must remain null, never interpolated.
        timestamps = [100.+frame*.1 for frame in range(3005)]
        self.write(self.dataset/'timestamps.json', timestamps)
        path = self.raw/'new-run'/'timeline.ndjson'
        with path.open('a') as stream:
            for frame in range(3, len(timestamps)):
                stream.write(json.dumps(dict(frame_id=frame, timestamp=timestamps[frame],
                    camera_position=None if frame == 1500 else [float(frame), 2., 3.]))+'\n')
        manifest = self.viewer.playback_manifest(300)
        trajectory = manifest['runs']['new']['trajectory']
        self.assertEqual(len(trajectory), 3005)
        self.assertEqual(trajectory[1]['position'], [1., 2., 3.])
        self.assertIsNone(trajectory[1500]['position'])
        self.assertEqual(trajectory[-1]['frame_id'], 3004)
        self.assertEqual(manifest['runs']['old']['trajectory'], [])
        self.assertEqual(manifest['chunks'][-1], dict(start_frame=3000, count=5))
        self.assertEqual(manifest['timeline'][1]['time'], timestamps[1]-100.)
        self.assertEqual(manifest['timeline'][1]['end'], timestamps[2]-100.)
        self.assertNotIn('video_time', manifest['timeline'][1])
        self.assertEqual(manifest['source_clock'], 'sensor_elapsed_s')

    def test_playback_ranges_are_bounded_and_last_chunk_truncates(self):
        chunk = self.viewer.playback_chunk(2, 300)
        self.assertEqual([row['frame_id'] for row in chunk['frames']], [2, 3])
        self.assertEqual(chunk['count'], 2)
        for first, count in [(-1, 300), (4, 300), (0, 0), (0, 601), (0, 1.5), (.5, 3)]:
            with self.subTest(first=first, count=count):
                with self.assertRaises(ValueError):
                    self.viewer.playback_chunk(first, count)

    def test_caption_source_quality_is_bound_to_track_without_other_person_fallback(self):
        full = dict(self.evidence(2), bbox=[7., 0., 638., 360.], mask_area=223752)
        revision = dict(revision_id='bad-person', entity_id='new-entity', session_id='26-new-run',
                        track_id='track-new-entity', observed_at=100.2, available_at=102.,
                        description='A man wearing a white shirt.', category='person', current_applied=True,
                        evidence=full)
        self.new.execute('INSERT INTO online_semantic_revisions(entity_id,data) VALUES (?,?)',
                         ('new-entity', json.dumps(revision)))
        self.new.commit()
        self.add_object('normal-person', 'A man wearing a white shirt.')
        state = self.viewer.state(0.)['runs']['new']
        self.assertEqual([row['entity_id'] for row in state['frame']['annotations']], ['normal-person'])
        self.assertEqual([row['entity_id'] for row in state['entities']], ['normal-person'])
        self.assertEqual(state['focus_policy']['hidden_reasons']['annotations'], dict(invalid_person_mask=1))
        self.assertEqual(self.viewer.playback_chunk(0, 1)['frames'][0]['runs']['new']['frame'], state['frame'])
        with self.assertRaises(KeyError):
            self.viewer.history('new', 'new-entity')
        history = self.viewer.history('new', 'normal-person')
        info = history['identity_info']
        self.assertEqual(info['record_id'], 'normal-person')
        self.assertEqual(info['record_short_id'], 'l-person')
        self.assertEqual(info['track_ids'], ['normal-person'])
        self.assertEqual(info['identity_scope'], 'session_local_track')
        self.assertFalse(info['physical_identity_verified'])
        self.assertIn('不能把记录数当作人数', info['explanation'])


if __name__ == '__main__':
    unittest.main()
