import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from layers import MemoryLayers
from event_memory import (
    EventMemoryService,
    check_structural_integrity,
    reid_evidence_score,
    retention_utility,
    select_retention_tier,
    update_volatility,
)


class EventMemoryContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.layers = MemoryLayers(Path(self.tmp.name) / 'memory.sqlite3')
        self.svc = EventMemoryService(self.layers)
        self.layers.append(dict(
            id='map:phase1-v1', kind='map', subject='20260813_152548', available=100.0,
            coordinate_frame='map:phase1', version='v1', status='observed',
        ))
        self.svc.write_observation(dict(
            id='src:p1:f1', kind='source', subject='20260813_152548',
            capture_start=100.0, capture_end=100.0, available=100.0,
            locator='dataset-1280x720/rgb/000001.png', retention_tier='crop',
            availability_status='retained', size_bytes=24000,
        ))
        self.layers.append(dict(
            id='state:ext1:1', kind='state', subject='entity:ext1', available=100.0,
            field='location', value=[1.0, 2.0, 0.4], valid_interval=[100.0, 100.0],
            status='observed', source_ids=['src:p1:f1'], previous_id=None,
            update_action='OVERWRITE',
            spatial=dict(map_id='map:phase1-v1', coordinate_frame='map:phase1'),
        ))
        self.layers.append(dict(
            id='meta:ext1:1', kind='meta', subject='entity:ext1', available=100.0,
            previous_id=None, volatility_vt=0.05, source_ids=['src:p1:f1'],
        ))

    def tearDown(self):
        self.svc.close()
        self.tmp.cleanup()

    def test_structural_integrity_gate_and_alignment_hold_episode(self):
        ok = check_structural_integrity([0.08, 0.12, 0.09], tau_align_m=0.30)
        self.assertTrue(ok['passed'])
        self.assertEqual(ok['action'], 'PROCEED')

        bad = check_structural_integrity([0.55, 0.62], tau_align_m=0.30)
        self.assertFalse(bad['passed'])
        self.assertEqual(bad['action'], 'SESSION_HOLD')

        self.svc.write_observation(dict(
            id='src:p2:bad', kind='source', subject='20260814_094002',
            capture_start=200.0, capture_end=200.0, available=205.0,
            locator='droid-dataset/rgb/000200.png',
        ))
        ep = self.svc.write_candidate(dict(
            id='ep:hold:1', kind='episode', subject='event:hold-20260814',
            previous_episode_id=None, episode_kind='alignment_hold',
            event_type='session_alignment_hold', participants=[],
            alignment_context=bad, valid_interval=[200.0, 200.0],
            available=205.0, status='observed', source_ids=['src:p2:bad'],
            lifecycle='open',
        ))
        self.assertEqual(ep['episode_kind'], 'alignment_hold')
        self.assertEqual(len(self.svc.read_memory('live', 'entity:ext1')['records']), 1)

    def test_change_transition_atomicity_multi_hypothesis_and_causal_replay(self):
        self.svc.write_observation(dict(
            id='src:p2:f10', kind='source', subject='20260814_094002',
            capture_start=200.0, capture_end=200.0, available=210.0,
            locator='droid-dataset/rgb/000010.png', retention_tier='full_rgbd',
            availability_status='retained', size_bytes=500000,
        ))
        v_next = update_volatility(0.05, 'MOVE')
        self.assertGreater(v_next, 0.05)
        self.assertLess(update_volatility(0.20, 'NONE'), 0.20)

        ep = dict(
            id='ep:ext1-move:1', kind='episode', subject='event:ext1-move',
            previous_episode_id=None, episode_kind='change',
            event_type='facility_relocated', participants=['entity:ext1'],
            transition=dict(before_state_id='state:ext1:1', after_state_id='state:ext1:2',
                            before='A', after='B', rule_version='v1'),
            valid_interval=[100.0, 200.0], available=210.0, status='candidate',
            source_ids=['src:p1:f1', 'src:p2:f10'], lifecycle='open',
        )
        bad_state = dict(
            id='state:ext1:2', kind='state', subject='entity:ext1', available=210.0,
            field='location', value=[3.5, 2.0, 0.4], valid_interval=[200.0, 200.0],
            status='candidate', source_ids=['src:p2:f10'], previous_id='wrong_prev',
            update_action='MULTI-HYPOTHESIS',
            hypotheses=[dict(hypothesis_id='hA', confidence=0.4), dict(hypothesis_id='hB', confidence=0.6)],
        )
        with self.assertRaises(ValueError):
            self.svc.write_candidate(ep, bad_state)
        self.assertEqual(self.svc.read_memory('delta')['count'], 0)

        good_state = dict(bad_state, previous_id='state:ext1:1')
        meta_rev = dict(
            id='meta:ext1:2', kind='meta', subject='entity:ext1', available=210.0,
            previous_id='meta:ext1:1', volatility_vt=v_next, source_ids=['src:p2:f10'],
        )
        ev, st, mt = self.svc.write_candidate(ep, good_state, meta=meta_rev)
        self.assertEqual(st['transition_id'], ev['id'])
        self.assertEqual(mt['volatility_vt'], v_next)

        live_p1 = self.svc.read_memory('live', 'entity:ext1', as_of=150.0)
        self.assertEqual(live_p1['records'][0]['id'], 'state:ext1:1')
        self.assertEqual(self.svc.read_memory('delta', as_of=150.0)['count'], 0)
        self.assertEqual(self.svc.read_memory('meta', 'entity:ext1', as_of=150.0)['records'][0]['volatility_vt'], 0.05)

        self.assertEqual(self.svc.read_memory('live', 'entity:ext1')['records'][0]['id'], 'state:ext1:2')
        self.assertEqual(self.svc.read_memory('meta', 'entity:ext1')['records'][0]['volatility_vt'], v_next)

    def test_episode_revision_chain_conflict_retention_and_feedback(self):
        self.svc.write_observation(dict(
            id='src:p2:blk1', kind='source', subject='20260814_094002',
            capture_start=200.0, capture_end=200.0, available=205.0,
            locator='droid-dataset/rgb/000300.png', size_bytes=120000,
        ))
        self.svc.write_observation(dict(
            id='src:p3:clr1', kind='source', subject='20260815_090000',
            capture_start=300.0, capture_end=300.0, available=305.0,
            locator='droid-dataset/rgb/000050.png', size_bytes=120000,
        ))
        e1 = self.svc.write_candidate(dict(
            id='ep:zone1:1', kind='episode', subject='event:zone1-blocked',
            previous_episode_id=None, episode_kind='change', event_type='passage_blocked',
            participants=[], transition=dict(before='clear', after='blocked'),
            valid_interval=[200.0, 200.0], available=205.0, status='candidate',
            source_ids=['src:p2:blk1'], lifecycle='open',
        ))
        with self.assertRaises(ValueError):
            self.svc.write_candidate(dict(
                id='ep:zone1:bad', kind='episode', subject='event:zone1-blocked',
                previous_episode_id=None, episode_kind='change', event_type='passage_blocked',
                participants=[], transition=dict(before='blocked', after='clear'),
                valid_interval=[300.0, 300.0], available=305.0, status='observed',
                source_ids=['src:p3:clr1'], lifecycle='resolved',
            ))
        e2 = self.svc.manage_conflict('select', dict(
            id='ep:zone1:2', kind='episode', subject='event:zone1-blocked',
            previous_episode_id=e1['id'], episode_kind='change', event_type='passage_blocked',
            participants=[], transition=dict(before='blocked', after='clear'),
            valid_interval=[300.0, 300.0], available=305.0, status='observed',
            source_ids=['src:p3:clr1'], lifecycle='resolved',
        ))
        self.assertEqual(e2['conflict_resolution']['decision'], 'select')

        self.assertEqual(self.svc.read_evidence('src:p2:blk1', budget_bytes=1000)['availability_status'], 'budget_exceeded')
        self.assertEqual(self.svc.read_evidence('src:p2:blk1', budget_bytes=500000)['availability_status'], 'retained')
        u = retention_utility(0.9, 0.8, 0.7, 0.8, 0.2, 0.1)
        self.assertEqual(select_retention_tier(u), 'full_rgbd')
        self.assertEqual(select_retention_tier(0.1, is_open_safety_event=True), 'full_rgbd')
        self.assertGreater(reid_evidence_score(0.2, 0.9, 0.95, 0.5, 0.9), 0.7)
        fb = self.svc.report_feedback('ep:zone1:1', 'false_positive', ['src:p2:blk1'], 'reviewer-1', 'reflection')
        self.assertFalse(fb['memory_mutated'])
        self.assertFalse(fb['policy_mutated'])


if __name__ == '__main__':
    unittest.main()
