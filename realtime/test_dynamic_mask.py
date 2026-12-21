"""Foreground should not provide support for camera motion or map constraints."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from dynamic_mask import dynamic_boxes, exclusion_mask, mask_depth
from dynamic_occlusion import DynamicBoxFilter
from relocalizer import OnlineRelocalizer
from rgbd_tracking import RGBDFlow

K = np.array([[280.0, 0, 320], [0, 280.0, 180], [0, 0, 1]])


class MaskTests(unittest.TestCase):
    def test_selection_preserves_distant_parking_and_small_movers(self):
        def detected(name, score, box, **extra):
            return dict(class_name=name, confidence=score, bbox_xyxy=box, **extra)

        person = detected("person", 0.5, [5, 5, 15, 15])
        vehicles = [
            detected("bus", 0.18, [-1, 20, 70, 102]),
            detected("truck", 0.17, [1, 20, 80, 45]),
            detected("car", 0.97, [5, 5, 20, 20]),
            detected("car", 0.97, [55, 55, 70, 70], moving=True),
            detected("tree", 1.0, [0, 0, 40, 50]),
        ]
        self.assertEqual(
            dynamic_boxes([person], vehicles, 100, 100),
            [(5, 5, 15, 15), (0, 20, 70, 100), (55, 55, 70, 70)],
        )

    def test_empty_bad_and_external_boxes_use_original_depth(self):
        depth = np.ones((20, 30))
        for boxes in (
            None,
            [],
            [None, [], [6, 0, 5, 8], [1, np.nan, 3, 7], [31, 2, 50, 8]],
        ):
            self.assertIs(mask_depth(depth, boxes), depth)

    def test_union_clipping_margin_and_mask_reuse(self):
        depth = np.ones((20, 30))
        mask = exclusion_mask(depth.shape, [[-5, 1, 6, 5], [5, 1, 8, 5]])
        self.assertEqual(mask.sum(), 54)
        self.assertIs(exclusion_mask(depth.shape, mask), mask)
        result = mask_depth(depth, mask)
        self.assertTrue((result[mask] == 0).all())
        self.assertTrue((result[~mask] == 1).all())
        self.assertTrue((depth == 1).all())


class OcclusionTests(unittest.TestCase):
    def setUp(self):
        self.selector = DynamicBoxFilter()
        self.close = np.full((72, 128), 1.7, dtype=np.float32)
        self.bus = [
            {"class_name": "bus", "bbox_xyxy": (0, 0, 80, 60), "confidence": 0.5}
        ]
        self.full = [(0, 0, 128, 72)]

    def test_near_depth_and_recent_large_vehicle_both_required(self):
        self.assertEqual(self.selector([], [], 128, 72, depth=self.close), [])
        self.assertEqual(
            self.selector([], self.bus, 128, 72, depth=self.close), self.full
        )
        self.assertEqual(self.selector([], [], 128, 72, depth=self.close), self.full)
        self.assertEqual(self.selector([], [], 128, 72, depth=self.close * 3.0), [])
        # One clear frame cuts the remaining watch to at most two frames.
        for _ in range(2):
            self.assertEqual(
                self.selector([], [], 128, 72, depth=self.close * np.nan), []
            )
        self.assertEqual(self.selector([], [], 128, 72, depth=self.close), [])
        self.assertEqual(self.selector([], self.bus, 128, 72), [(0, 0, 80, 60)])

    def test_small_or_sparse_near_patch_cannot_trigger_full_occlusion(self):
        for other in (4.0, np.nan):
            samples = self.close.copy()
            samples[:, 48:] = other
            self.assertEqual(
                self.selector([], self.bus, 128, 72, depth=samples), [(0, 0, 80, 60)]
            )
        samples = self.close.copy()
        samples[:, 72:] = 4.0
        self.assertEqual(
            self.selector([], self.bus, 128, 72, depth=samples), [(0, 0, 80, 60)]
        )

    def test_recording_break_and_bounded_hold(self):
        for frame, ts in ((2, 0.1), (1, 1.0), (1, -1.0)):
            self.selector(
                [], self.bus, 128, 72, depth=self.close, frame_idx=0, timestamp=0.0
            )
            self.assertEqual(
                self.selector(
                    [], [], 128, 72, depth=self.close, frame_idx=frame, timestamp=ts
                ),
                [],
            )
        self.selector([], self.bus, 128, 72, depth=self.close)
        for _ in range(29):
            self.assertEqual(
                self.selector([], [], 128, 72, depth=self.close), self.full
            )
        self.assertEqual(self.selector([], [], 128, 72, depth=self.close), [])


class ForegroundFlowTests(unittest.TestCase):
    def setUp(self):
        self.flow = RGBDFlow(K, 640, 360)
        self.base = np.random.default_rng(7).integers(
            0, 256, (360, 640, 3), dtype=np.uint8
        )
        self.depth = np.full((360, 640), 4, np.float32)

    def test_large_moving_foreground_does_not_drag_stationary_camera(self):
        def sample(x, masked):
            image = self.base.copy()
            image[20:340, x : x + 460] = self.base[20:340, 100:560]
            boxes = [(x, 20, x + 460, 340)] if masked else None
            return self.flow.prepare(image, self.depth, boxes)

        unmasked = self.flow.estimate(sample(90, False), sample(83, False))
        masked = self.flow.estimate(sample(90, True), sample(83, True))
        self.assertGreater(unmasked["pose"][0, 3], 0.09)
        np.testing.assert_allclose(masked["pose"], np.eye(4), atol=0.001)

    def test_either_endpoint_excluded_before_pnp(self):
        plain = self.flow.prepare(self.base, self.depth)
        covered = self.flow.prepare(self.base, self.depth, [(0, 0, 640, 360)])
        with patch("rgbd_tracking.cv2.solvePnPRansac") as pnp:
            self.assertIsNone(self.flow.estimate(plain, covered))
            self.assertIsNone(self.flow.estimate(covered, plain))
            pnp.assert_not_called()
        self.assertTrue((self.depth == 4).all())


class LocalizationMaskTests(unittest.TestCase):
    def setUp(self):
        r = OnlineRelocalizer.__new__(OnlineRelocalizer)
        r.reset()
        r.orig_w, r.orig_h = 640, 360
        r.sx = r.sy = 2.0
        r.k = K
        r.flow = RGBDFlow(K, 640, 360)
        r.device = torch.device("cpu")
        r.anchor_interval, r.max_vo_streak = 5, 80
        r.kf_indices = [1]
        r._clip_topk = Mock(return_value=[0])
        r._get_kf_feats = Mock(return_value=({}, np.zeros((40, 3))))
        r._local_kf_candidates = Mock(return_value=[0])
        ids = torch.arange(40).float()
        self.features = {
            "keypoints": torch.stack([ids * 5, ids], dim=-1).unsqueeze(0),
            "descriptors": ids.reshape(1, -1, 1),
            "keypoint_scores": ids.reshape(1, -1),
            "image_size": torch.tensor([[320.0, 180.0]]),
        }
        r._extract_sp = Mock(return_value=self.features)
        self.r = r
        self.rgb = np.full((360, 640, 3), 77, np.uint8)
        self.depth = np.full((360, 640), 4, np.float32)
        self.boxes = [(0, 0, 190, 90)]

    def assert_filtered(self, feats):
        ids = torch.arange(20, 40).float()
        torch.testing.assert_close(feats["keypoint_scores"][0], ids)
        torch.testing.assert_close(feats["descriptors"][0, :, 0], ids)
        torch.testing.assert_close(feats["keypoints"][0, :, 0], 5 * ids)
        self.assertIs(feats["image_size"], self.features["image_size"])

    def test_global_map_and_lost_vo_filter_correspondences_and_preserve_inputs(self):
        r = self.r
        r._match_and_pnp = Mock(return_value=None)
        result = r.localize_frame(0, self.rgb, self.depth, dynamic_boxes=self.boxes)
        self.assertEqual(result["status"], "unlocalized")
        self.assertEqual(result["masked_pixels"], 194 * 94)
        self.assertEqual(int(r._clip_topk.call_args.args[0][3, 5, 2]), 127)
        self.assertEqual(int(r._clip_topk.call_args.args[0][-1, -1, 2]), 77)
        self.assert_filtered(r._match_and_pnp.call_args.args[0])
        self.assert_filtered(r.lost_vo_sp)
        self.assertEqual(len(r.lost_vo_pts3d), 20)
        self.assertTrue((self.rgb == 77).all())
        self.assertTrue((self.depth == 4).all())
        self.assertEqual(self.features["keypoints"].shape[1], 40)

    def test_surface_and_lazy_descriptor_bridge_use_previous_exclusions(self):
        r = self.r
        r.last_pose, r.last_frame_idx, r.last_visual_frame = np.eye(4), 14, 0
        r.prev_flow = r.flow.prepare(self.rgb, self.depth)
        r.flow.estimate = Mock(
            side_effect=[
                {"pose": np.eye(4), "inliers": 40, "depth_residual_m": 0.1},
                None,
            ]
        )
        r.surface = Mock()
        r.surface.align.return_value = None
        result = r.localize_frame(15, self.rgb, self.depth, dynamic_boxes=self.boxes)
        self.assertEqual(result["method"], "vo_flow")
        self.assertTrue((r.surface.align.call_args.args[1][:94, :194] == 0).all())
        r._match_and_pnp = Mock(return_value=None)
        r.localize_frame(16, self.rgb, self.depth)
        self.assert_filtered(r._match_and_pnp.call_args.args[2])
        self.assertEqual(len(r._match_and_pnp.call_args.args[3]), 20)

    def test_fully_occluded_frame_cannot_supply_backfill(self):
        r = self.r
        r.lg = Mock()
        result = r.localize_frame(
            0, self.rgb, self.depth, dynamic_boxes=[(0, 0, 640, 360)]
        )
        r.lg.assert_not_called()
        self.assertIsNone(result["pose"])
        self.assertEqual(len(r.lost_vo_pts3d), 0)
        r._match_and_pnp = Mock(
            return_value={"pose": np.eye(4), "inliers": 40, "depth_residual_m": 0.1}
        )
        result = r.localize_frame(1, self.rgb, self.depth)
        self.assertEqual(result["method"], "map_global_reloc")
        self.assertEqual(result["backfilled"], [])
        self.assertNotIn("masked_pixels", result)
