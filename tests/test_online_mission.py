"""Mission selection must change actual association work and retain evidence."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from park_memory.online import OnlineMemory
from park_memory.online_server import ReplayController


def observation(track, category, description, x):
    return dict(track_id=track, category=category, description=description,
                position=[x, 0, 0], evidence={'rgb_path': '/fixture/frame.png'})


def packet(frame, timestamp=None, session='new'):
    return dict(session_id=session, frame_id=frame, timestamp=timestamp or frame,
        coordinate_frame='world', localization={'status': 'localized'},
        observations=[observation('door', 'door', 'green door', 0),
                      observation('plant', 'plant', 'a potted plant', 10)],
        map_points=[[1, 2, 3]], camera_position=[0, 0, 0])


class MissionMemoryTests(unittest.TestCase):
    def test_safety_dynamic_subjects_do_not_link_across_visits(self):
        for category, description in [('person', 'person in a white shirt'),
                                      ('vehicle', 'a blue delivery van'),
                                      ('bicycle', 'a red bicycle'),
                                      ('motorcycle', 'a black motorcycle')]:
            with self.subTest(category=category), OnlineMemory(':memory:') as memory:
                old = packet(1, 10, 'old')
                old['observations'] = [observation('old-track', category, description, 0)]
                old_id = memory.ingest(old)['created_entity_ids'][0]
                new = packet(1, 100, 'new')
                new['observations'] = [observation('new-track', category, description, 0)]
                delta = memory.ingest(new, mission='safety')
                new_id = delta['created_entity_ids'][0]
                self.assertNotEqual(old_id, new_id)
                self.assertEqual(delta['reused_entity_ids'], [])
                state = memory.history(new_id)['observations'][0]
                self.assertEqual(state['identity_policy'], 'session_local')
                self.assertEqual(state['evidence']['identity_policy'], 'session_local')
                new.update(frame_id=2, timestamp=101)
                self.assertEqual(memory.ingest(new, mission='safety')['reused_entity_ids'], [new_id])
                self.assertEqual(memory.history(old_id)['entity']['last_seen'], 10)

    def test_switch_to_safety_stops_existing_cross_visit_track_without_rewriting_history(self):
        with OnlineMemory(':memory:') as memory:
            source = packet(1, 10, 'old')
            source['observations'] = [observation('person-track', 'person', 'person wearing a white shirt', 0)]
            old_id = memory.ingest(source)['created_entity_ids'][0]
            source.update(session_id='new', timestamp=100)
            self.assertEqual(memory.ingest(source)['reused_entity_ids'], [old_id])
            source.update(frame_id=2, timestamp=101)
            delta = memory.ingest(source, mission='safety')
            new_id = delta['created_entity_ids'][0]
            self.assertNotEqual(old_id, new_id)
            self.assertEqual(len(memory.history(old_id)['observations']), 2)
            self.assertEqual(memory.history(old_id)['entity']['last_seen'], 100)
            self.assertIn('historical_track_restricted_to_current_session', delta['associations'][0]['reasons'])
            self.assertEqual(memory.ingest(source, mission='all')['status'], 'duplicate')
            source.update(frame_id=3, timestamp=102)
            self.assertEqual(memory.ingest(source, mission='safety')['reused_entity_ids'], [new_id])

    def test_dynamic_parts_are_retained_with_policy_but_a_poster_is_not_a_person(self):
        with OnlineMemory(':memory:') as memory:
            source = packet(1)
            source['observations'] = [observation('shirt', 'other', 'a white shirt', 0),
                                      observation('poster', 'other', 'a poster depicting a person', 10)]
            memory.ingest(source, mission='safety')
            rows = {row['track_id']: row for row in memory.deferred_observations()}
            self.assertEqual(rows['shirt']['identity_policy'], 'session_local')
            self.assertEqual(rows['shirt']['evidence']['identity_policy'], 'session_local')
            self.assertEqual(rows['poster']['identity_policy'], 'persistent')

    def test_safety_skips_association_but_retains_complete_input(self):
        with OnlineMemory(':memory:') as memory:
            source = packet(1)
            with patch.object(memory, '_associate', wraps=memory._associate) as associate:
                delta = memory.ingest(source, mission='safety')
                self.assertEqual(len(associate.call_args.args[2]), 1)
            self.assertEqual(delta['mission'], dict(mode='safety', received=2, processed=1,
                                                   deferred=1, safety_priority=1))
            retained = memory.deferred_observations()
            self.assertEqual(retained[0]['track_id'], 'plant')
            self.assertEqual(retained[0]['evidence'], source['observations'][1]['evidence'])
            self.assertEqual(retained[0]['position'], [10, 0, 0])
            self.assertEqual(memory.snapshot()['counts']['entities'], 1)
            self.assertEqual(memory.snapshot()['counts']['map_cells'], 1)
            self.assertEqual(memory.ingest(source, mission='all')['status'], 'duplicate')
            self.assertEqual(len(memory.deferred_observations()), 1)
            self.assertNotIn('observation_id', source['observations'][0])

    def test_unknown_and_reported_hazard_are_not_silently_discarded(self):
        with OnlineMemory(':memory:') as memory:
            source = packet(1)
            source['observations'] = [observation('unknown', 'unknown', '', 0),
                                      observation('plant', 'plant', 'potted plant', 10)]
            source['observations'][1]['attributes'] = {'damaged': True}
            delta = memory.ingest(source, mission='safety')
            self.assertEqual(delta['mission']['processed'], 2)
            self.assertEqual(delta['mission']['deferred'], 0)

    def test_invalid_mission_does_not_write_and_ids_stay_input_based(self):
        with OnlineMemory(':memory:') as all_memory, OnlineMemory(':memory:') as safety_memory:
            with self.assertRaises(ValueError):
                safety_memory.ingest(packet(1), mission='bogus')
            self.assertEqual(safety_memory.snapshot()['counts']['frames'], 0)
            all_delta = all_memory.ingest(packet(1))
            safety_delta = safety_memory.ingest(packet(1), mission='safety')
            self.assertEqual(all_delta['associations'][0]['observation_id'],
                             safety_delta['associations'][0]['observation_id'])
            self.assertEqual(all_delta['associations'][0]['entity_id'],
                             safety_delta['associations'][0]['entity_id'])


class MissionReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        (self.folder / 'seed.ndjson').write_text(json.dumps(packet(1, 10, 'old'))+'\n')
        (self.folder / 'replay.ndjson').write_text('\n'.join(json.dumps(packet(i, 100+i)) for i in (1, 2, 3)))
        (self.folder / 'manifest.json').write_text(json.dumps(dict(prepared=True,
            session_id='new', start_timestamp=100, duration_s=3)))
        self.controller = ReplayController(self.folder)

    def tearDown(self):
        self.controller.close()
        self.temp.cleanup()

    def test_switch_only_changes_future_and_restart_keeps_exact_counts(self):
        first = self.controller.advance(1)
        self.assertEqual(first['replay']['mission'], 'safety')
        self.assertEqual(first['replay']['mission_stats']['deferred'], 1)
        self.controller.set_mission('all')
        second = self.controller.advance(2)
        self.assertEqual(second['replay']['mission_stats']['processed'], 3)
        self.assertEqual(second['replay']['mission_stats']['deferred'], 1)
        self.assertEqual(second['counts']['observations'], 5)  # two baseline + three new
        before = self.controller.state()
        self.controller.close()
        self.controller = ReplayController(self.folder)
        after = self.controller.state()
        self.assertEqual(before['counts'], after['counts'])
        self.assertEqual(before['replay']['mission_stats'], after['replay']['mission_stats'])
        self.assertEqual(after['replay']['mission'], 'all')

    def test_rewind_and_crash_recovery_reproduce_historical_mission_runs(self):
        self.controller.advance(1)
        self.controller.set_mission('all')
        second = self.controller.advance(2)
        self.controller.memory.ingest(self.controller.packets[2], mission='all')
        self.controller.close()
        self.controller = ReplayController(self.folder)
        self.assertEqual(self.controller.state()['counts'], second['counts'])
        self.controller.advance(3)
        rewound = self.controller.advance(1)
        self.assertEqual(rewound['replay']['mission_stats']['processed'], 1)
        self.assertEqual(rewound['replay']['mission_stats']['deferred'], 1)
        self.assertEqual(rewound['replay']['mission'], 'all')
        self.assertEqual(self.controller.advance(2)['replay']['mission_stats']['processed'], 3)

    def test_live_api_can_use_same_mission_without_replay_mutation(self):
        delta = self.controller.ingest_live(packet(1, 1000, 'live'), mission='safety')
        self.assertEqual(delta['mission']['deferred'], 1)
        self.assertEqual(self.controller.live_state()['counts']['observations'], 1)
        self.assertEqual(self.controller.state()['counts']['observations'], 2)


if __name__ == '__main__':
    unittest.main()
