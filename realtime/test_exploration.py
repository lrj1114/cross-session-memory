"""Offline CPU checks for causal excursion acceptance and revision integrity."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from scipy.spatial import cKDTree

from exploration import ExplorationTracker, _close, _fuse, _sample, _View
from replay_exploration import live_records, replay
from rgbd_tracking import SurfaceMap


def translated(x):
    result = np.eye(4)
    result[0, 3] = x
    return result


def pose_row(i, x=None, inliers=50):
    return dict(frame_idx=i, pose=translated(x).tolist() if x is not None else None,
                method="map_local_anchor" if x is not None else "unlocalized",
                inliers=inliers, backfilled=[])


class TestExploration(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.source = self.base / "source"
        self.source.mkdir()
        self.parent = dict(map_version="v1", keyframe_indices=[7], keyframe_timestamps=[0.],
                           keyframe_poses=[np.eye(4).tolist()])
        (self.source / "manifest.json").write_text(json.dumps(self.parent))
        self.path = np.r_[np.arange(40), np.arange(40, -1, -1)] / 5.
        self.rgb = np.zeros((24, 32, 3), np.uint8)
        self.depth = np.ones((24, 32), np.float32)
        flow = Mock()
        flow.prepare.side_effect = lambda rgb, depth, boxes: int(rgb[0, 0, 0])
        flow.estimate.side_effect = lambda prev, curr: dict(
            pose=translated(self.path[curr] - self.path[prev]), inliers=100, depth_residual_m=.05)
        self.model = SimpleNamespace(
            flow=flow, surface=SimpleNamespace(tree=cKDTree(np.zeros((10, 3)))),
            kf_offsets=np.array([0, 2]), kf_kpts=np.ones((2, 2), np.float32),
            kf_descs=np.ones((2, 4), np.float16), kf_scores=np.ones(2, np.float16),
            kf_pts3d=np.ones((2, 3), np.float32), clip_descs=np.ones((1, 8), np.float32))
        self.output = self.base / "live"
        self.observer = ExplorationTracker(self.model, self.output, "trip", self.source)
        self.sample = patch("exploration._sample", side_effect=self.sample_view)
        self.sample.start()
        self.addCleanup(self.sample.stop)

    def sample_view(self, model, slot, rgb, depth, boxes):
        u, v = np.mgrid[:25, :24]
        xyz = np.c_[7. + u.ravel() * .15 - self.path[slot], v.ravel() * .15, np.ones(u.size)]
        payload = (model.kf_kpts, model.kf_descs, model.kf_scores,
                   model.kf_pts3d, model.clip_descs[0])
        return _View(slot, xyz, cv2.imencode(".jpg", rgb)[1], payload)

    def observe(self, record, timestamp=None):
        i = record["frame_idx"]
        return self.observer.observe(record, self.rgb + i, self.depth,
                                     100 + .1 * i if timestamp is None else timestamp)

    def travel(self, until=80):
        self.observe(pose_row(0, 0.))
        for i in range(1, until):
            self.assertEqual(self.observe(pose_row(i)), [])

    def test_closed_curve_recovers_measured_poses_and_writes_separate_index(self):
        self.travel()
        last = pose_row(80, .08)
        events = self.observe(last)
        self.assertEqual(len(events), 1)
        self.assertEqual([r["frame_idx"] for r in last["backfilled"]], list(range(1, 80)))
        self.assertEqual(last["backfilled"][0]["recovered_at_frame"], 80)
        self.assertAlmostEqual(last["backfilled"][39]["pose"][0][3], 8.04)
        report = self.observer.finish()
        self.assertEqual(report, self.observer.finish())
        self.assertEqual(report["revision"], "v1+trip")
        self.assertEqual(report["added_keyframes"], 8)
        self.assertGreater(report["added_points"], 500)
        self.assertEqual(json.loads((self.source / "manifest.json").read_text()), self.parent)
        target = Path(report["map_index_dir"])
        manifest = json.loads((target / "manifest.json").read_text())
        self.assertEqual(len(set(manifest["keyframe_indices"])), 9)
        self.assertEqual(len(np.load(target / "clip_descs.npy")), 9)
        cloud = SurfaceMap.load(target / "map_v1.pcd")
        self.assertEqual(len(cloud.tree.data), 10 + report["added_points"])
        with np.load(target / "superpoint_kfs.npz") as f:
            np.testing.assert_array_equal(f["offsets"], np.arange(0, 19, 2))
            np.testing.assert_array_equal(f["pts3d_map"][:2], self.model.kf_pts3d)
        event = events[0]
        self.assertEqual(event["metadata"]["status"], "confirmed")
        self.assertEqual(event["metadata"]["confirmed_at_frame"], 80)
        self.assertTrue(Path(event["evidence_paths"][0]).is_file())
        self.assertEqual(event["event_time_s"], 102.5)
        with np.load(event["metadata"]["trajectory_path"]) as track:
            np.testing.assert_allclose(track["raw"][:, 0, 3], self.path)
            np.testing.assert_allclose(track["poses"][-1], translated(.08))
        with self.assertRaises(FileExistsError):
            ExplorationTracker(self.model, self.output, "trip", self.source)

    def test_weak_prior_lock_and_current_regular_backfills_take_precedence(self):
        self.travel(45)
        weak = pose_row(45, 7., 18)
        weak["backfilled"] = [pose_row(3, .6)]
        self.observe(weak)
        for i in range(46, 80):
            self.observe(pose_row(i))
        last = pose_row(80, 0.)
        last["backfilled"] = [pose_row(63, 3.4)]
        self.observe(last)
        ids = [item["frame_idx"] for item in last["backfilled"]]
        self.assertEqual(ids, [i for i in range(1, 80) if i not in (3, 45)])

    def test_gaps_end_track_without_map_update(self):
        self.travel(45)
        self.observe(pose_row(45, 0), timestamp=110.)
        result = self.observer.finish()
        self.assertEqual(result["events"], [])
        self.assertEqual(result["candidates"][0]["reason"], "input_gap")
        self.assertTrue(Path(result["candidates"][0]["cloud_path"]).exists())
        self.assertEqual(Path(result["map_index_dir"]), self.source)

    def test_no_return_is_pending_and_missing_measurement_is_never_interpolated(self):
        self.travel(39)
        self.model.flow.estimate.side_effect = lambda a, b: None
        self.observe(pose_row(39))
        final = pose_row(40, 0)
        self.observe(final)
        self.assertEqual(final["backfilled"], [])
        self.assertEqual(self.observer.finish()["candidates"][0]["reason"], "flow_failed")

    def test_large_endpoint_mismatch_is_rejected_even_outside_map(self):
        self.travel()
        self.observe(pose_row(80, 3.))
        report = self.observer.finish()
        self.assertEqual(report["events"], [])
        self.assertEqual(report["candidates"][0]["reason"], "closure_rejected")

    def test_abrupt_heading_flip_is_rejected_at_same_position(self):
        end = np.eye(4)
        end[:2, :2] *= -1
        result, checks = _close(np.stack([np.eye(4)] * 3), end)
        self.assertIsNone(result)
        self.assertEqual(checks["closure_angle_deg"], 180.)

    def test_known_area_dropout_and_open_end_do_not_publish(self):
        self.path /= 2
        self.travel()
        self.observe(pose_row(80, 0.))
        report = self.observer.finish()
        self.assertEqual(report["candidates"][0]["reason"], "inside_coverage")
        self.assertEqual(report["added_points"], 0)
        self.assertFalse(self.observer.target.exists())

    def test_end_of_stream_before_closure_keeps_evidence_locally(self):
        self.travel(45)
        result = self.observer.finish()
        self.assertEqual(result["events"], [])
        self.assertEqual(result["candidates"][0]["reason"], "no_return_anchor")

    def test_revisit_requires_distinct_support_and_does_not_expand_twice(self):
        self.travel()
        self.observe(pose_row(80, 0.))
        report = self.observer.finish()
        area = self.observer.areas[0]
        self.observer = ExplorationTracker(self.model, self.base / "next", "second",
                                           report["map_index_dir"])
        for i, k in enumerate([0, 0, 0, 1, 2, 3]):
            rec = pose_row(i, 7.)
            rec["matched_kf"] = area["keyframe_ids"][k]
            self.assertEqual(len(self.observe(rec)), int(i == 3))
        revisit = self.observer.finish()
        self.assertEqual(len(revisit["events"]), 1)
        self.assertEqual(revisit["events"][0]["metadata"]["area_id"], area["area_id"])
        self.assertEqual(revisit["events"][0]["metadata"]["status"], "revisit")
        self.assertEqual(report["map_index_dir"], revisit["map_index_dir"])
        self.assertEqual(revisit["added_keyframes"], 0)

    def test_repeated_pixels_in_one_view_do_not_confirm_a_voxel(self):
        cloud = _fuse([np.zeros((30, 3)), np.ones((30, 3))])
        self.assertEqual(len(cloud), 0)

    def test_mask_excludes_depth_before_fusion_and_keypoint_lifting(self):
        loc = SimpleNamespace(k=np.eye(3), _extract_sp=Mock(return_value={}),
                              _lift_query_points=Mock(return_value=({}, np.empty((0, 3)))))
        result = _sample(loc, 0, self.rgb, self.depth, [[0, 0, 32, 24]])
        self.assertEqual(len(result.xyz), 0)
        self.assertEqual(np.count_nonzero(loc._lift_query_points.call_args.args[1]), 0)
        self.assertTrue(self.depth.all())

    def test_replay_only_delivers_original_recovery_at_its_release_frame(self):
        live = [pose_row(0), pose_row(1), pose_row(2, 0.)]
        final = [dict(pose_row(0, 0), recovered_at_frame=2, method="startup_backfill"),
                 dict(pose_row(1, 0), recovered_at_frame=2, method="exploration_backfill"), live[2]]
        for name, rows in (("poses_live", live), ("poses", final)):
            (self.base / (name + ".ndjson")).write_text("\n".join(map(json.dumps, rows)))
        replay = live_records(self.base)
        self.assertIsNone(replay[0]["pose"])
        self.assertEqual(replay[2]["backfilled"], [final[0]])

    def test_replay_checks_revision_and_only_reads_images_for_a_candidate(self):
        data = self.base / "trip"
        data.mkdir()
        (data / "camera_info.json").write_text("{}")
        rows = [pose_row(0, 0), pose_row(1, 0), pose_row(2), pose_row(3, .4)]
        for folder in (data, self.base):
            (folder / "timestamps.json").write_text("[1,1.1,1.2,1.3]")
        for name in ("poses_live", "poses"):
            (self.base / (name + ".ndjson")).write_text("\n".join(map(json.dumps, rows)))
        endpoint = self.base / "replayed"
        with patch("relocalizer.OnlineRelocalizer", return_value=self.model), patch(
                "replay_exploration._read", side_effect=lambda _, i: (self.rgb + i, self.depth)
        ) as loader:
            (self.base / "runtime.json").write_text('{"exploration":{"parent_revision":"v2"}}')
            with self.assertRaisesRegex(ValueError, "revision"):
                replay(data, self.base, endpoint, self.source)
            (self.base / "runtime.json").write_text('{"exploration":{"parent_revision":"v1"}}')
            report = replay(data, self.base, endpoint, self.source)
        self.assertEqual([c.args[1] for c in loader.call_args_list], [1, 2, 3])
        self.assertEqual(report["localized"], 3)
        self.assertEqual(report["exploration"]["events"], [])
