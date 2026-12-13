import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from park_memory.online import OnlineMemory
from park_memory.online_server import ReplayController
from park_memory.saved_replay import SavedReplay


def packet(session, frame, timestamp, x):
    return dict(session_id=session, frame_id=frame, timestamp=timestamp,
                coordinate_frame='world', localization={'status': 'localized', 'version': 'test'},
                camera_position=[x, 0, 0], map_points=[[x, 0, 0]], observations=[dict(
                    track_id='drain', category='drain', description='drain grate', position=[1, 0, 0])])


class SavedReplayTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / 'manifest.json').write_text(json.dumps(dict(
            prepared=True, session_id='new', start_timestamp=100, duration_s=35)))
        (self.root / 'seed.ndjson').write_text(json.dumps(packet('old', 1, 10, 0))+'\n')
        (self.root / 'replay.ndjson').write_text('\n'.join(
            json.dumps(packet('new', i, 100+i, i)) for i in range(1, 32)))
        self.controller = ReplayController(self.root)
        self.archive = SavedReplay(self.controller, background=False)
        self.assertEqual(self.archive.status()['status'], 'ready', self.archive.status())

    def tearDown(self):
        self.controller.close()
        self.temp.cleanup()

    def test_random_seeks_are_readonly_and_restore_map_and_identity(self):
        digest = hashlib.sha256(self.archive.path.read_bytes()).hexdigest()
        cursor = self.controller.checkpoint.read_bytes()
        with patch.object(OnlineMemory, 'ingest', side_effect=AssertionError('read path ingested')):
            for at in (30, 1, 26, 0, 24, 35, 5, 5):
                state = self.archive.state(at)
                n = min(at, 31)
                self.assertEqual(state['replay']['processed_frames'], n)
                self.assertEqual(state['replay']['time'], at)
                self.assertEqual(state['counts']['observations'], n+1)
                self.assertEqual(len(state['map_cells']), n+1)
                self.assertEqual(state['replay']['camera_position'], [n, 0, 0] if n else None)
                self.assertEqual(len(state['replay']['trajectory']), n)
        self.assertEqual(hashlib.sha256(self.archive.path.read_bytes()).hexdigest(), digest)
        self.assertEqual(self.controller.checkpoint.read_bytes(), cursor)
        self.assertEqual(self.controller.index, 0)

    def test_reads_match_original_processing_at_checkpoint_boundaries(self):
        for at in (1, 24, 25, 26, 31):
            self.controller.advance(at)
            expected = self.controller.state()
            actual = self.archive.state(at)
            self.assertEqual(expected['entities'], actual['entities'])
            self.assertEqual(expected['counts'], actual['counts'])
            self.assertEqual({str(c['cell']): c for c in expected['map_cells']},
                             {str(c['cell']): c for c in actual['map_cells']})

    def test_cached_data_cannot_be_changed_by_a_reader(self):
        state = self.archive.state(5)
        state['entities'].clear()
        state['replay']['trajectory'].clear()
        self.assertTrue(self.archive.state(5)['entities'])
        self.assertEqual(len(self.archive.state(5)['replay']['trajectory']), 5)

    def test_history_and_restart_use_saved_records_without_processing(self):
        eid = self.archive.state(31)['entities'][0]['entity_id']
        history = self.archive.history(eid)
        self.assertEqual(history['history_scope'], 'complete_saved_run')
        self.assertEqual(len(history['observations']), 32)
        with patch.object(OnlineMemory, 'ingest', side_effect=AssertionError('restart ingested')):
            reopened = SavedReplay(self.controller, background=False)
            self.assertEqual(reopened.state(2)['counts']['observations'], 3)

    def test_stateless_differences_restore_both_forward_and_backward_views(self):
        for before, after in ((0, 31), (31, 1), (24, 26), (26, 24)):
            previous = self.archive.view(before)
            delta = self.archive.view(after, before)
            entities = {e['entity_id']: e for e in previous['entities']}
            cells = {','.join(map(str, c['cell'])): c for c in previous['map_cells']}
            for key in delta['entity_remove_ids']:
                entities.pop(key)
            entities.update((e['entity_id'], e) for e in delta['entity_updates'])
            for key in delta['map_remove_ids']:
                cells.pop(key)
            cells.update((','.join(map(str, c['cell'])), c) for c in delta['map_updates'])
            expected = self.archive.view(after)
            self.assertEqual(entities, {e['entity_id']: e for e in expected['entities']})
            self.assertEqual(cells, {','.join(map(str, c['cell'])): c for c in expected['map_cells']})

    def test_invalid_time_and_bounds(self):
        for at in (float('nan'), float('inf'), '2'):
            with self.assertRaises(ValueError):
                self.archive.state(at)
        self.assertEqual(self.archive.state(-1)['replay']['time'], 0)
        self.assertEqual(self.archive.state(100)['replay']['time'], 35)
