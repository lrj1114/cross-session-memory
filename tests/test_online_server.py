import json
from pathlib import Path
import tempfile
import unittest

from park_memory.online_server import ReplayController


def packet(session, frame, time, position, description='green door brass handle'):
    return dict(session_id=session,frame_id=frame,timestamp=time,coordinate_frame='world',
        localization={'status':'localized','version':'v1'}, camera_position=[0,0,0],
        observations=[dict(track_id='door',category='door',position=position,description=description)],
        map_points=[position])


class ReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root/'seed.ndjson').write_text(json.dumps(packet('old',1,10,[1,2,3]))+'\n')
        replay = [packet('new',1,101,[1.1,2,3]),packet('new',2,105,[1.3,2,3]),packet('new',3,109,[1.4,2,3])]
        (self.root/'replay.ndjson').write_text('\n'.join(json.dumps(p) for p in replay))
        (self.root/'manifest.json').write_text(json.dumps(dict(prepared=True,session_id='new',start_timestamp=100,duration_s=10)))
        self.controller = ReplayController(self.root)

    def tearDown(self):
        self.controller.close()
        self.temp.cleanup()

    def test_video_clock_actually_commits_and_reuses_old_identity(self):
        base = self.controller.state()
        eid = base['entities'][0]['entity_id']
        self.assertEqual(base['counts']['observations'], 1)
        update = self.controller.advance(1)
        self.assertTrue(update['incremental'])
        self.assertEqual(update['counts']['observations'], 2)
        self.assertEqual(update['entity_updates'][0]['entity_id'], eid)
        self.assertEqual(update['replay']['reused_entity_ids'], [eid])
        self.controller.advance(1)
        self.assertEqual(self.controller.state()['counts']['observations'], 2)
        self.assertEqual(len(self.controller.history(eid)['observations']), 2)

    def test_backward_seek_removes_future_and_keeps_baseline(self):
        self.controller.advance(10)
        state = self.controller.advance(1)
        self.assertFalse(state.get('incremental',False))
        self.assertEqual(state['counts']['observations'],2)
        self.assertEqual(self.controller.reset()['counts']['observations'],1)

    def test_restart_retains_cursor_and_ids(self):
        self.controller.advance(5)
        before = self.controller.state()
        self.controller.close()
        self.controller = ReplayController(self.root)
        after = self.controller.state()
        self.assertEqual(after['counts'],before['counts'])
        self.assertEqual(after['replay']['time'],5)
        self.controller.advance(9)
        self.assertEqual(self.controller.state()['counts']['observations'],4)

    def test_live_ingest_is_not_reset_by_replay(self):
        result = self.controller.ingest_live(packet('live',1,200,[1,2,3]))
        self.controller.reset()
        self.assertEqual(self.controller.live_memory.snapshot()['counts']['observations'],1)
        self.assertEqual(result['status'],'ingested')

    def test_nan_time_rejected_without_writes(self):
        with self.assertRaises(ValueError):
            self.controller.advance(float('nan'))
        self.assertEqual(self.controller.state()['counts']['observations'],1)

    def test_crash_after_commit_cannot_expose_frames_beyond_durable_cursor(self):
        self.controller.advance(1)
        # Simulate process loss after the next SQLite commit but before its
        # cursor acknowledgement is atomically renamed.
        self.controller.memory.ingest(self.controller.packets[1])
        self.controller.close()
        self.controller = ReplayController(self.root)
        restored = self.controller.state()
        self.assertEqual(restored['replay']['processed_frames'], 1)
        self.assertEqual(restored['replay']['time'], 1)
        self.assertEqual(restored['counts']['observations'], 2)
        self.assertEqual(restored['entities'][0]['last_seen'], 101)
        self.controller.advance(5)
        self.assertEqual(self.controller.state()['counts']['observations'], 3)

    def test_crash_before_first_cursor_write_restores_empty_replay(self):
        for value in self.controller.packets:
            self.controller.memory.ingest(value)
        self.controller.close()
        self.controller = ReplayController(self.root)
        restored = self.controller.state()
        self.assertEqual(restored['replay']['processed_frames'], 0)
        self.assertEqual(restored['counts']['observations'], 1)
        self.assertEqual(restored['entities'][0]['last_seen'], 10)

    def test_alias_cleanup_persists_across_restart_and_backward_seek(self):
        replay = [packet('new', 1, 101, [1.1,2,3]), packet('new', 2, 105, [1.2,2,3]),
                  packet('new', 3, 109, [1.3,2,3])]
        replay[0]['localization']['status'] = 'unlocalized'
        self.controller.close()
        (self.root/'replay.ndjson').write_text('\n'.join(json.dumps(p) for p in replay))
        self.controller = ReplayController(self.root)
        initial = self.controller.advance(1)
        qid = initial['replay']['quarantined_entity_ids'][0]
        localized = self.controller.advance(5)
        self.assertEqual(localized['entity_remove_ids'], [qid])
        self.assertEqual(localized['replay']['quarantined_entity_ids'], [])
        self.assertEqual(json.loads((self.root/'replay-cursor.json').read_text())['quarantined'], [])
        self.controller.close()
        self.controller = ReplayController(self.root)
        self.assertEqual(self.controller.state()['replay']['quarantined_entity_ids'], [])
        self.controller.advance(9)
        rewound = self.controller.advance(5)
        self.assertFalse(rewound.get('incremental', False))
        self.assertEqual(rewound['counts']['quarantined_entities'], 0)
        self.assertEqual(rewound['replay']['quarantined_entity_ids'], [])

    def test_live_queries_read_live_namespace_and_do_not_create_empty_db(self):
        self.assertEqual(self.controller.live_state()['counts']['observations'], 0)
        self.assertFalse((self.root/'live.sqlite3').exists())
        result = self.controller.ingest_live(packet('live',1,200,[8,2,3]))
        eid = result['created_entity_ids'][0]
        self.assertEqual(self.controller.live_state()['counts']['observations'], 1)
        self.assertEqual(self.controller.live_history(eid)['entity']['last_seen'], 200)
        self.assertEqual(self.controller.state()['counts']['observations'], 1)
        self.controller.close()
        self.controller = ReplayController(self.root)
        self.assertEqual(self.controller.live_history(eid)['entity']['entity_id'], eid)


if __name__ == '__main__':
    unittest.main()
