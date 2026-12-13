import json
from pathlib import Path
import tempfile
import unittest
from copy import deepcopy
from park_memory.provenance_repair import recover_samples
from park_memory.cross_session import rank_candidates, size_similarity
from park_memory.change_memory import state_from_observation, compare_states, absence_event, appearance_event, validation_examples
from park_memory.evolution import reviewed_inputs
from park_memory.shared_coordinates import sha256


class ProvenanceRepairTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        (self.path / 'rgb').mkdir()
        for i in range(3):
            (self.path / 'rgb' / f'{i:06d}.png').write_bytes(b'fixture')
    def tearDown(self):
        self.temp.cleanup()
    def test_native_trajectory_exact_timestamp_not_frame_offset(self):
        samples, reason = recover_samples({'trajectory_timestamps': [1000000000, 3000000000]}, [1, 2, 3], self.path)
        self.assertEqual([s['frame'] for s in samples], [0, 2])
    def test_endpoints_do_not_fill_gap(self):
        samples, reason = recover_samples({'first_observed_ns': [1000000000], 'last_observed_ns': [3000000000]}, [1, 2, 3], self.path)
        self.assertEqual([s['frame'] for s in samples], [0, 2])
        self.assertIn('endpoints_only', reason)
    def test_no_timestamp_guessing(self):
        samples, reason = recover_samples({'trajectory_timestamps': [1500000000]}, [1, 2, 3], self.path)
        self.assertFalse(samples)
    def test_ambiguous_sensor_timestamp_rejected(self):
        samples, _ = recover_samples({'trajectory_timestamps': [1000000000]}, [1, 1.0000001, 3], self.path)
        self.assertFalse(samples)
    def test_missing_rgb_rejects_recovery(self):
        (self.path / 'rgb/000000.png').unlink()
        samples, reason = recover_samples({'trajectory_timestamps': [1000000000]}, [1, 2, 3], self.path)
        self.assertFalse(samples)
        self.assertEqual(reason, 'matched_rgb_missing')


class StateTransitionTests(unittest.TestCase):
    def setUp(self):
        row = dict(id='o1', entity_id='e', session_id='s1', first=1, last=2, samples=[{'frame': 0, 'time': 1}], description='red cabinet')
        location = dict(shared_position=[0, 0, 0], coordinate_frame='common:v1', accuracy_accepted=True, uncertainty_m=.01)
        self.a = state_from_observation(row, location)
        self.b = state_from_observation(dict(row, id='o2', session_id='s2', first=4, last=5), dict(location, shared_position=[2, 0, 0]))
    def test_approximate_coordinates_never_confirm_motion(self):
        self.b['position_accuracy_accepted'] = False
        events = compare_states(self.a, self.b, True)
        self.assertEqual(events[0]['type'], 'position_difference')
        self.assertEqual(events[0]['status'], 'candidate')
    def test_error_intervals_and_identity_required(self):
        self.assertEqual(compare_states(self.a, self.b, True)[0]['type'], 'position_changed')
        self.assertNotEqual(compare_states(self.a, self.b, False)[0]['type'], 'position_changed')
        self.b['uncertainty_m'] = 3
        self.assertNotEqual(compare_states(self.a, self.b, True)[0]['type'], 'position_changed')
    def test_different_coordinate_versions_not_compared(self):
        self.b['coordinate_frame'] = 'common:v2'
        self.assertEqual(compare_states(self.a, self.b, True)[0]['type'], 'reobserved')
    def test_caption_difference_is_not_appearance_change(self):
        self.b['description'] = 'blue cabinet'
        self.assertIn('description_difference', [e['type'] for e in compare_states(self.a, self.b, True)])
        self.assertNotIn('appearance_changed', [e['type'] for e in compare_states(self.a, self.b, True)])
    def test_overlapping_windows_do_not_prove_change(self):
        self.b['start'] = 1.5
        self.assertEqual(compare_states(self.a, self.b, True)[0]['type'], 'temporal_overlap')
    def test_missing_attribute_is_unknown(self):
        self.b['function'] = 'broken'
        self.assertNotIn('function_changed', [e['type'] for e in compare_states(self.a, self.b, True)])
    def test_no_unreviewed_function_inference(self):
        self.a['function'], self.b['function'] = 'working', 'broken'
        self.assertNotIn('function_changed', [e['type'] for e in compare_states(self.a, self.b, True)])
    def test_negative_evidence_requires_coverage(self):
        check = dict(id='negative', entity_id='e', session_id='s2', start=4, end=5, evidence_ids=['n'],
                     registered_view=True, old_location_visible=False, detector_opportunity=True,
                     negative_evidence=True, reviewed=True, reviewer='tester')
        self.assertEqual(absence_event(self.a, check, True)['type'], 'not_observed')
        check['old_location_visible'] = True
        self.assertEqual(absence_event(self.a, check, True)['type'], 'disappearance')
        self.assertIsNone(appearance_event(dict(check, start=.1, end=.2), self.a, False))
    def test_group_individual_rejected(self):
        self.b['entity_scope'] = 'equipment_group'
        with self.assertRaises(ValueError):
            compare_states(self.a, self.b, True)
    def test_demo_cases_separate_and_complete(self):
        demos = validation_examples()
        self.assertTrue(all(e['demo'] for e in demos))
        self.assertEqual({e['type'] for e in demos}, {'position_changed', 'appearance_changed', 'function_changed', 'count_changed', 'disappearance', 'appearance', 'not_observed'})


class CrossSessionTests(unittest.TestCase):
    def row(self, id, session='s1', scope='individual'):
        return dict(id=id, source_id=id, entity_id='e' + id, session_id=session, category='sign',
                    entity_scope=scope, description='blue parking sign white letter p', dimensions=[1, 2, 3], samples=[{'time': 1}])
    def test_rejected_and_same_session_pairs_excluded(self):
        rows = [self.row('a'), self.row('b'), self.row('c', 's2')]
        result = rank_candidates(rows, {}, rejected_pairs=[['a', 'c']])
        self.assertEqual(len(result['candidates']), 1)
        self.assertEqual({result['candidates'][0]['source_id'], result['candidates'][0]['target_id']}, {'b', 'c'})
        self.assertFalse(result['candidates'][0]['auto_merged'])
    def test_group_and_individual_do_not_merge(self):
        result = rank_candidates([self.row('a'), self.row('b', 's2', 'equipment_group')], {})
        self.assertFalse(result['candidates'])
    def test_twins_are_ambiguous_and_deterministic(self):
        rows = [self.row('a'), self.row('b', 's2'), self.row('c', 's2')]
        result = rank_candidates(rows, {})
        self.assertTrue(all(r['status'] == 'ambiguous' for r in result['candidates']))
        self.assertEqual(result, rank_candidates(list(reversed(rows)), {}))
    def test_dimensions_ignore_axis_order(self):
        self.assertAlmostEqual(size_similarity([1, 2, 3], [3, 1, 2]), 1)


class ReviewInputTests(unittest.TestCase):
    def test_proof_hash_required_and_ids_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            proof = Path(folder) / 'review.txt'
            proof.write_text('independent review fixture')
            rows = [dict(id='a', entity_id='ea', session_id='s1'), dict(id='b', entity_id='eb', session_id='s2')]
            review = dict(source_observation_id='a', target_observation_id='b', verdict='same_entity', reviewer='tester', evidence=[dict(path=str(proof), sha256=sha256(proof))])
            merged, _, _, _ = reviewed_inputs(rows, {'identity_reviews': [review]})
            self.assertEqual([r['id'] for r in merged], ['a', 'b'])
            self.assertEqual(merged[0]['entity_id'], merged[1]['entity_id'])
            self.assertEqual(rows[1]['entity_id'], 'eb')
            self.assertEqual(merged[1]['source_entity_id'], 'eb')
            proof.write_text('modified')
            with self.assertRaises(ValueError):
                reviewed_inputs(rows, {'identity_reviews': [review]})
    def test_transitive_merge_conflicting_with_rejection_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            proof = Path(folder) / 'review.txt'; proof.write_text('fixture')
            base = dict(reviewer='tester', evidence=[dict(path=str(proof), sha256=sha256(proof))])
            rows = [dict(id=x, entity_id='e' + x, session_id=x) for x in 'abc']
            reviews = [dict(base, source_observation_id=a, target_observation_id=b, verdict=v) for a,b,v in [('a','b','same_entity'),('b','c','same_entity'),('a','c','different_entity')]]
            with self.assertRaises(ValueError):
                reviewed_inputs(rows, {'identity_reviews': reviews})


if __name__ == '__main__':
    unittest.main()
