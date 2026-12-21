"""Synthetic CPU scenes for measured motion and map anchoring safeguards."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from relocalizer import OnlineRelocalizer
from rgbd_tracking import RGBDFlow, SurfaceMap

K = np.array([[280.0, 0.0, 320.0], [0.0, 280.0, 180.0], [0.0, 0.0, 1.0]])


class TestTracking(unittest.TestCase):
    def setUp(self):
        self.flow = RGBDFlow(K, 640, 360)
        self.rgb = np.random.default_rng(5).integers(
            0, 256, (360, 640, 3), dtype=np.uint8
        )
        self.depth = np.full((360, 640), 4.0, np.float32)
        self.previous = self.flow.prepare(self.rgb, self.depth)

    def test_motion_is_camera_to_previous_camera_in_metres(self):
        image = np.roll(self.rgb, -7, axis=1)
        motion = self.flow.estimate(self.previous, self.flow.prepare(image, self.depth))
        np.testing.assert_allclose(motion["pose"][:3, 3], [0.1, 0.0, 0.0], atol=0.005)
        self.assertGreater(motion["inliers"], 100)

    def test_distant_depth_noise_requires_independent_near_features(self):
        far = np.full_like(self.depth, 18)
        noisy = far + 1
        self.assertIsNone(
            self.flow.estimate(
                self.flow.prepare(self.rgb, far), self.flow.prepare(self.rgb, noisy)
            )
        )
        # A minority of trustworthy points is distributed across the view.
        far[:, :80] = noisy[:, :80] = 4
        far[:, -80:] = noisy[:, -80:] = 4
        fit = self.flow.estimate(
            self.flow.prepare(self.rgb, far), self.flow.prepare(self.rgb, noisy)
        )
        self.assertAlmostEqual(fit["depth_residual_m"], 0, places=5)
        np.testing.assert_allclose(fit["pose"], np.eye(4), atol=1e-4)

    def test_inconsistent_depth_blank_image_and_missing_depth_rejected(self):
        for invalid in [self.depth * 2, self.depth * np.nan, self.depth * 0]:
            self.assertIsNone(
                self.flow.estimate(self.previous, self.flow.prepare(self.rgb, invalid))
            )
        self.assertIsNone(
            self.flow.estimate(
                self.flow.prepare(self.rgb * 0, self.depth), self.previous
            )
        )

    def test_unsupported_or_malformed_reference_does_not_silently_load(self):
        with TemporaryDirectory() as tmp:
            file = Path(tmp) / "map_v1.pcd"
            self.assertIsNone(SurfaceMap.load(file))
            file.write_bytes(b"FIELDS x y z intensity\nDATA ascii\n")
            with self.assertRaises(ValueError):
                SurfaceMap.load(file)

    @staticmethod
    def scene(room):
        y, x = np.mgrid[:360, :640]
        rx, ry = (x - 320) / 280.0, (y - 180) / 280.0
        depth = np.full(rx.shape, 4.0)
        if room:
            # Back wall, left and right walls, floor and ceiling.
            depth = np.minimum(depth, 2.0 / np.maximum(np.abs(rx), 0.01))
            depth = np.minimum(depth, 1.2 / np.maximum(np.abs(ry), 0.01))
        cloud = np.stack((depth * rx, depth * ry, depth), axis=2)[::4, ::4]
        return SurfaceMap(cloud.reshape(-1, 3).astype(np.float32)), depth

    def test_depth_registration_corrects_small_pose_error(self):
        surface, depth = self.scene(True)
        pose = np.eye(4)
        pose[:3, 3] = [0.1, -0.08, 0.05]
        result = surface.align(pose, depth, K)
        self.assertGreater(result["surface_overlap"], 0.85)
        np.testing.assert_allclose(result["pose"], np.eye(4), atol=0.01)
        pose[0, 3] = 60
        self.assertIsNone(surface.align(pose, depth, K))
        self.assertIsNone(surface.align(np.eye(4), depth * np.nan, K))

    def test_perfect_match_to_only_one_plane_cannot_reset_expiry(self):
        surface, depth = self.scene(False)
        self.assertIsNone(surface.align(np.eye(4), depth, K))

    def test_unseen_side_panels_cannot_make_front_plane_observable(self):
        def panel(x, y, z):
            return np.stack(np.meshgrid(x, y, z), axis=-1).reshape(-1, 3)

        points = [panel(np.arange(-60, 61), np.arange(-32, 33), [80])]
        for side in (-1, 1):
            points += [
                panel([side * 86], np.arange(-40, 41), np.arange(60, 101)),
                panel(np.arange(-78, 79), [side * 51], np.arange(60, 101)),
            ]
        cloud = np.concatenate(points).astype(np.float32) / 20
        surface = SurfaceMap(cloud)
        self.assertTrue(surface.agrees_with(cloud))
        self.assertFalse(surface.agrees_with(cloud + 100))
        k = K.copy()
        k[0, 0] = k[1, 1] = 320
        self.assertIsNone(surface.align(np.eye(4), self.depth, k))

    def test_textured_moving_patch_does_not_control_the_camera(self):
        def sample(x):
            rgb = np.full_like(self.rgb, 128)
            depth = np.full_like(self.depth, 9)
            for u in range(20, 640, 90):
                for v in range(20, 360, 70):
                    rgb[v : v + 9, u : u + 9] = 255
            rgb[110:250, x : x + 210] = self.rgb[:140, :210]
            depth[110:250, x : x + 210] = 4
            return self.flow.prepare(rgb, depth)

        self.assertIsNone(self.flow.estimate(sample(215), sample(208)))

    def relocalizer(self):
        r = OnlineRelocalizer.__new__(OnlineRelocalizer)
        r.reset()
        r.k, r.orig_w, r.orig_h = K, 640, 360
        r.flow, r.prev_flow = self.flow, self.previous
        r.last_pose, r.last_frame_idx, r.last_visual_frame = np.eye(4), 14, 0
        r.anchor_interval, r.max_vo_streak, r.vo_streak = 5, 80, 14
        r.kf_origins = np.empty((0, 3))
        r.kf_dirs = np.empty((0, 3))
        r.extension_ids = set()
        r.surface = Mock()
        r._extract_sp = Mock(return_value={})
        r._local_kf_candidates = Mock(return_value=[])
        r._clip_topk = Mock(return_value=[])
        r._track_lost_vo = Mock()
        return r

    def test_only_reference_correction_resets_vo_counter(self):
        r = self.relocalizer()
        r.surface.align.return_value = None
        result = r.localize_frame(15, self.rgb, self.depth)
        self.assertEqual((result["method"], r.vo_streak), ("vo_flow", 15))
        r = self.relocalizer()
        r.surface.align.return_value = {"pose": np.eye(4), "surface_inliers": 200}
        result = r.localize_frame(15, self.rgb, self.depth)
        self.assertEqual((result["method"], r.vo_streak), ("map_surface_anchor", 0))
        self.assertEqual((r.last_visual_frame, r.last_map_frame_idx), (0, 15))
        self.assertIsNone(result["matched_kf"])
        self.assertEqual(result["surface_inliers"], 200)
        r.reset()
        self.assertIsNone(r.prev_images)
        self.assertIsNone(r.prev_flow)

    def test_no_extrapolation_across_gap_or_after_vo_expires(self):
        for frame, streak in [(30, 14), (15, 80)]:
            r = self.relocalizer()
            r.vo_streak = streak
            self.assertEqual(
                r.localize_frame(frame, self.rgb, self.depth)["status"], "unlocalized"
            )
            r.surface.align.assert_not_called()

    def test_unreliable_relock_does_not_trigger_backfill(self):
        r = self.relocalizer()
        r._clip_topk.return_value = [0]
        r._get_kf_feats = Mock(return_value=({}, []))
        r._match_and_pnp = Mock(
            return_value={"pose": np.eye(4), "inliers": 16, "depth_residual_m": 0.1}
        )
        self.assertEqual(
            r.localize_frame(90, self.rgb, self.depth)["status"], "unlocalized"
        )
        r._track_lost_vo.assert_called_once()

    def test_sensor_cut_rejects_weak_global_anchor_until_recovery(self):
        r = self.relocalizer()
        r.input_frame, r.input_timestamp = 14, 0.0
        r._clip_topk.return_value = [0]
        r.kf_indices = [42]
        r._get_kf_feats = Mock(return_value=({}, []))
        r._lift_query_points = Mock(return_value=({}, []))
        r._match_and_pnp = Mock(side_effect=[
            {"pose": np.eye(4), "inliers": count, "depth_residual_m": .1}
            for count in (21, 34, 35)
        ])
        for idx in (15, 16):
            result = r.localize_frame(idx, self.rgb, self.depth, timestamp=.1 * idx)
            self.assertIsNone(result["pose"])
            self.assertTrue(r.after_gap)
        result = r.localize_frame(17, self.rgb, self.depth, timestamp=1.7)
        self.assertEqual(result["method"], "map_global_reloc")
        self.assertFalse(r.after_gap)

    def test_weak_local_snap_after_long_gap_checked_against_rgbd(self):
        r = self.relocalizer()
        r.last_frame_idx, r.vo_streak = 59, 4
        r.kf_indices = [42]
        r.kf_origins = np.zeros((1, 3))
        r.kf_dirs = np.array([[0., 0., 1.]])
        r._local_kf_candidates.return_value = [0]
        r._get_kf_feats = Mock(return_value=({}, []))
        r._lift_query_points = Mock(return_value=({}, []))
        candidate = np.eye(4)
        candidate[0, 3] = 2.25
        r._match_and_pnp = Mock(return_value={"pose": candidate, "inliers": 24, "depth_residual_m": .1})
        result = r.localize_frame(60, self.rgb, self.depth)
        self.assertEqual((result["method"], r.vo_streak), ("vo_flow", 5))
        self.assertIsNone(result["matched_kf"])

    def test_weak_local_candidate_needs_heading_support_after_a_long_gap(self):
        r = self.relocalizer()
        r.last_frame_idx, r.vo_streak = 59, 4
        r.kf_indices = [42]
        r.kf_origins = np.zeros((1, 3))
        r.kf_dirs = np.array([[1.0, 0.0, 0.0]])
        r.surface.align.return_value = None
        r._local_kf_candidates.return_value = [0]
        r._get_kf_feats = Mock(return_value=({}, []))
        r._match_and_pnp = Mock(
            return_value={"pose": np.eye(4), "inliers": 19, "depth_residual_m": 0.1}
        )
        r._lift_query_points = Mock(return_value=({}, []))
        result = r.localize_frame(60, self.rgb, self.depth)
        r._match_and_pnp.assert_called_once()
        self.assertEqual((result["method"], r.vo_streak), ("vo_flow", 5))
        r.kf_dirs = np.array([[0.0, 0.0, 1.0]])
        r.vo_streak = 4
        result = r.localize_frame(61, self.rgb, self.depth)
        self.assertEqual((result["method"], r.vo_streak), ("map_local_anchor", 0))
        self.assertEqual(result["matched_kf"], 42)

    def test_recording_break_clears_descriptor_and_backfill_history(self):
        for frame, timestamp in [(15, 2.0), (23, 0.1)]:
            r = self.relocalizer()
            r.input_frame, r.input_timestamp = 14, 0.0
            r.prev_images = (self.rgb, self.depth)
            r.prev_sp, r.prev_pts3d_map = {}, np.zeros((200, 3))
            r.lost_window = [{"frame_idx": 13, "rel_pose": np.eye(4)}]
            r._match_and_pnp = Mock()
            result = r.localize_frame(frame, self.rgb, self.depth, timestamp=timestamp)
            self.assertEqual(result["status"], "unlocalized")
            r._match_and_pnp.assert_not_called()
            self.assertFalse(r.lost_window)
            self.assertIsNone(r.prev_images)
