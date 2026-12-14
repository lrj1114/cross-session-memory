"""Reject circular or weak spatial evidence before publishing an identity match."""
import copy
import unittest
from park_memory.safety_view import check_pair

class SafetyPairGateTests(unittest.TestCase):
    def setUp(self):
        anchor = dict(accepted=True, object_crop_excluded_from_fit=True,
                      heldout_count=12, heldout_median_m=.04,
                      heldout_fraction_15cm=.9, object_center_distance_m=.2)
        self.pair = dict(geometry_verified=True, anchor_disagreement_m=.02,
                         anchors=[dict(anchor), dict(anchor)])

    def test_supported_local_match(self):
        self.assertEqual(len(check_pair(self.pair)), 2)

    def test_rejects_object_used_to_fit_its_own_identity(self):
        self.pair['anchors'][0]['object_crop_excluded_from_fit'] = False
        with self.assertRaises(ValueError): check_pair(self.pair)

    def test_rejects_missing_or_conflicting_background_support(self):
        for change in ({'anchors': self.pair['anchors'][:1]},
                       {'anchor_disagreement_m': .061},
                       {'geometry_verified': False}):
            pair = copy.deepcopy(self.pair); pair.update(change)
            with self.subTest(change=change), self.assertRaises(ValueError): check_pair(pair)

    def test_rejects_bad_held_out_geometry_or_object_displacement(self):
        for field, value in [('heldout_count', 9), ('heldout_median_m', .081),
                             ('heldout_fraction_15cm', .74), ('object_center_distance_m', .301)]:
            pair = copy.deepcopy(self.pair); pair['anchors'][1][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError): check_pair(pair)

if __name__ == '__main__': unittest.main()
