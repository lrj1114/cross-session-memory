"""CPU regressions for online feature caching and variable-sized matcher inputs."""

import unittest
from collections import OrderedDict
from unittest.mock import Mock

import numpy as np
import torch

from relocalizer import OnlineRelocalizer, _TracedMatcherLayer


class _DenseLayer(torch.nn.Module):
    def forward(self, a, b, pos_a, pos_b, mask0=None, mask1=None):
        if mask0 is not None:
            return a * mask0, b * mask1
        return a + pos_a[0, 0].repeat(1, 1, 4), b + pos_b[0, 0].repeat(1, 1, 4)


class RelocalizerPerformanceTests(unittest.TestCase):
    def test_variable_sequence_lengths_and_mask_fallback(self):
        original = _DenseLayer()
        traced = _TracedMatcherLayer(original, torch.device("cpu"))
        for m, n in [(1, 3), (106, 41), (0, 9), (768, 994)]:
            args = (
                torch.zeros(1, m, 256),
                torch.ones(1, n, 256),
                torch.ones(2, 1, 1, m, 64),
                torch.ones(2, 1, 1, n, 64),
            )
            for masks in [(), (torch.tensor(0), torch.tensor(0))]:
                for a, b in zip(original(*args, *masks), traced(*args, *masks), strict=True):
                    self.assertTrue(torch.equal(a, b))

    def test_keyframe_cache_is_bounded_and_preserves_reference_pairs(self):
        r = OnlineRelocalizer.__new__(OnlineRelocalizer)
        r.device = torch.device("cpu")
        r._kf_cache = OrderedDict()
        r._image_size = torch.tensor([[640.0, 360.0]])
        r.kf_offsets = np.arange(51)
        r.kf_kpts = np.arange(100, dtype=np.float32).reshape(50, 2)
        r.kf_descs = np.arange(100, dtype=np.float16).reshape(50, 2)
        r.kf_scores = np.ones(50, dtype=np.float16)
        r.kf_pts3d = np.arange(150).reshape(50, 3)
        first = r._get_kf_feats(0)
        for i in range(1, 48):
            r._get_kf_feats(i)
        self.assertIs(first, r._get_kf_feats(0))
        features, pts = r._get_kf_feats(48)
        self.assertEqual(len(r._kf_cache), 48)
        self.assertNotIn(1, r._kf_cache)
        self.assertEqual(features["descriptors"].dtype, torch.float32)
        np.testing.assert_array_equal(features["descriptors"][0], r.kf_descs[48:49])
        np.testing.assert_array_equal(pts, r.kf_pts3d[48:49])

    def test_failed_map_candidates_only_skip_redundant_work_within_frame(self):
        r = OnlineRelocalizer.__new__(OnlineRelocalizer)
        r.reset()
        r.anchor_interval, r.max_vo_streak = 5, 80
        r.last_pose, r.last_frame_idx, r.vo_streak = np.eye(4), 0, 80
        r.orig_w = r.orig_h = 1
        r._extract_sp = Mock(return_value={})
        r._track_lost_vo = Mock()
        r._local_kf_candidates = lambda _pose, k: list(range(k))
        r._get_kf_feats = Mock(side_effect=lambda slot: (slot, []))
        r._match_and_pnp = Mock(return_value=None)
        r._clip_topk = Mock(side_effect=lambda _rgb, k: [2, 3, 0, 1])
        for i in (1, 2):
            r._get_kf_feats.reset_mock()
            r.localize_frame(i, np.zeros((1, 1, 3)), np.zeros((1, 1)))
            self.assertEqual([call.args[0] for call in r._get_kf_feats.call_args_list], list(range(5)))


class ExtendedAnchorTests(unittest.TestCase):
    def run_sample(self, extension, proposed=1., step=.09, vo=4):
        loc = OnlineRelocalizer.__new__(OnlineRelocalizer)
        loc.reset()
        loc.anchor_interval, loc.max_vo_streak = 5, 80
        loc.last_pose, loc.last_frame_idx, loc.vo_streak = np.eye(4), 0, vo
        loc.orig_w = loc.orig_h = 1
        loc._extract_sp = Mock(return_value={})
        loc._static_features = Mock(return_value={})
        loc._local_kf_candidates = Mock(return_value=[0])
        loc._get_kf_feats = Mock(return_value=({}, []))
        loc._lift_query_points = Mock(return_value=({}, []))
        loc.kf_indices = [777]
        loc.extension_ids = {777} if extension else set()

        def measured(x):
            p = np.eye(4)
            p[0, 3] = x
            return dict(pose=p, inliers=45, depth_residual_m=0.1)

        loc._match_and_pnp = Mock(return_value=measured(proposed))
        loc.prev_flow, loc.flow = object(), Mock()
        loc.flow.estimate.return_value = measured(step) if step else None
        rec = loc.localize_frame(1, np.zeros((1, 1, 3)), np.ones((1, 1)))
        return loc, rec

    def test_jump_from_extension_uses_checked_motion_without_resetting_vo_age(self):
        loc, rec = self.run_sample(True)
        self.assertEqual(rec["method"], "vo_flow")
        self.assertIsNone(rec["matched_kf"])
        self.assertAlmostEqual(rec["pose"][0][3], .09)
        self.assertEqual(loc.vo_streak, 5)

    def test_preserves_reference_small_moves_and_expiry(self):
        for args in ((False,), (True, .3), (True, 1., .09, 80)):
            loc, rec = self.run_sample(*args)
            self.assertEqual(rec["method"], "map_local_anchor")
            loc.flow.estimate.assert_not_called()

    def test_agreeing_or_unavailable_flow_does_not_veto_a_match(self):
        for step in (None, .3):
            loc, rec = self.run_sample(True, .5, step)
            self.assertEqual(rec["method"], "map_local_anchor")
            self.assertEqual(rec["matched_kf"], 777)
            loc.flow.estimate.assert_called_once()
