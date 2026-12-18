"""Synthetic tests for furniture discovery without site labels or models."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from auto_furniture import AutoFurniture, _groups, _identity, _near_views, _unique
from furniture_detection import FurnitureDetector
from instance_fusion import fuse_instances
from perception_tracker import HybridPerceptionTracker
from verify_auto_furniture import raster_mask, verify


class TestFurniture(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        (self.folder / "camera_info.json").write_text('{"width":128,"height":128}')
        self.k = np.array([[160.0, 0, 64], [0, 160.0, 64], [0, 0, 1]])
        self.poses = {i: np.eye(4) for i in range(12)}
        for i, p in self.poses.items():
            p[0, 3] = 0.1 * i
        self.resolver = AutoFurniture(self.folder, self.poses, self.k, "cpu")
        self.image = np.zeros((128, 128, 3), np.uint8)
        self.depth = np.full((128, 128), 3.0, np.float32)

    @staticmethod
    def sample(role, x, i, depth=3.0):
        return {
            "instance_type": role,
            "quality": 0.9,
            "frame_idx": i,
            "conf": 0.85,
            "depth_m": depth,
            "position_m": [x, 0.0, 2.0],
            "source": "synthetic",
            "class_name": "furniture",
            "box": [32, 24, 88, 105],
            "dimensions_m": [0.5, 0.4, 1.0],
            "truncated": False,
            "luma_q25": 47,
            "phrase": "office chair" if role == "chair" else "table",
            "upright_panel": False,
        }

    @staticmethod
    def proposal(role, box):
        return {
            "cls": "furniture",
            "instance_type": role,
            "conf": 0.87,
            "box": box,
            "source": "synthetic",
            "phrase": role,
        }

    def test_online_model_is_gated_and_rate_limited(self):
        detector = FurnitureDetector(self.folder, "cpu", interval=8)
        proposal = self.proposal("chair", [24, 26, 80, 96])
        with patch.object(detector, "proposals", return_value=[proposal]) as detect:
            self.assertFalse(detector.online(self.image, []))
            results = [i for i in range(19) if detector.online(self.image, [proposal])]
            self.assertEqual(results, [0, 8, 16])
            self.assertEqual(detect.call_count, 3)

    def test_adjacent_types_survive_nms_and_tracking_without_committing_coarse_boxes(self):
        with patch.object(HybridPerceptionTracker, "_load_models"):
            tracker = HybridPerceptionTracker(self.k, 128, 128, "cpu")
        tracker._detect_yolo = lambda _: []
        tracker._detect_yolo_park = lambda _: [
            self.proposal(role, [25, 30, 90, 96]) for role in ("chair", "table", None)
        ]
        for i in range(5):
            tracker.process_frame(i, self.image, self.image, self.depth, np.eye(4))
        self.assertEqual(len(tracker.tracks), 3)
        self.assertEqual({t.instance_type for t in tracker.ready_tracks(4, min_obs=4)}, {"chair", "table"})
        for t in tracker.tracks.values():
            self.assertEqual(len(t.observations), 5)
            self.assertEqual({o["instance_type"] for o in t.observations}, {t.instance_type})

    def test_nested_chair_does_not_suppress_a_table(self):
        candidates = [
            self.proposal("chair", [30, 30, 83, 100]),
            self.proposal("chair", [31, 30, 82, 96]),
            self.proposal("table", [27, 29, 85, 102]),
        ]
        unique = _unique(candidates, 128, 128)
        self.assertCountEqual([d["instance_type"] for d in unique], ["chair", "table"])

    def test_disjoint_sam_ownership_and_no_manual_scope(self):
        boxes = [[18, 20, 69, 95], [50, 20, 100, 95]]
        proposals = [self.proposal(k, b) for k, b in zip(["chair", "table"], boxes)]
        masks = []
        for x, y, r, b in boxes:
            mask = np.zeros((128, 128), bool)
            mask[y:b, x:r] = True
            masks.append(mask)
        self.resolver.segment = lambda *_: masks
        with (
            patch("cv2.imread", return_value=self.image),
            patch.object(self.resolver, "_depth", return_value=self.depth),
            patch.object(self.resolver.detector, "proposals", return_value=proposals),
        ):
            measured = self.resolver._views(3)
        self.assertEqual(len(measured), 2)
        self.assertEqual(sum(v["mask_pixels"] for v, _ in measured), np.logical_or(*masks).sum())
        self.assertTrue(all(v["polygons"] for v, _ in measured))

    def test_co_visible_chairs_and_table_cannot_collapse(self):
        rows = [
            (self.sample(role, x, i), np.array([[x, 0, 2.0]]))
            for i in range(5)
            for role, x in [("chair", 0.0), ("chair", 0.32), ("table", 0.13)]
        ]
        groups = _groups(rows, self.poses)
        self.assertCountEqual([g["kind"] for g in groups], ["chair", "chair", "table"])
        self.assertTrue(all(len(g["views"]) == 5 for g in groups))
        stationary = {i: np.eye(4) for i in self.poses}
        self.assertFalse(_groups(rows, stationary))
        self.assertFalse(_groups(rows[:6], self.poses))

    def test_near_views_require_parallax(self):
        rows = [self.sample("chair", 0.0, i, z) for i, z in enumerate([1.0, 1.1, 1.0, 1.2, 1.3, 4.0, 5.0])]
        near, far = _near_views(rows, self.poses)
        self.assertEqual([o["frame_idx"] for o in far], [5, 6])
        self.assertEqual(len(near), 5)
        near, far = _near_views(rows, {i: np.eye(4) for i in self.poses})
        self.assertFalse(far)
        self.assertEqual(near, rows)

    def test_part_assignment_requires_single_visible_parent(self):
        mask = np.ones((30, 30), np.uint8)
        support = (cv2.integral(mask), 900, [0, 0, 120, 120], 2.0, 3.0)
        same = [{"kind": "chair"}, {"kind": "table"}]
        item = {"box": [32, 12, 56, 28], "depth_m": 2.5}
        self.assertEqual(self.resolver._assign(item, same, [support, support]), (None, "ambiguous_overlap"))
        item.update(instance_type="chair")
        self.assertEqual(self.resolver._assign(item, same, [support, support]), (0, "parts"))
        item.update(depth_m=6.0)
        self.assertEqual(self.resolver._assign(item, same, [support, support]), (None, "unsupported"))

    def test_folding_label_needs_repeated_shape_evidence(self):
        views = [self.sample("table", 0, i) for i in range(4)]
        self.assertEqual(_identity(views)["kind"], "table")
        views[0]["upright_panel"] = True
        self.assertEqual(_identity(views)["kind"], "table")
        views[1]["upright_panel"] = True
        self.assertEqual(_identity(views)["kind"], "folding_table")

    def test_verify_holes_and_repeated_camera_view(self):
        view = {
            "polygons": [[[1, 1], [10, 1], [10, 10], [1, 10]]],
            "exclude_polygons": [[[4, 4], [7, 4], [7, 7], [4, 7]]],
            "instance_type": "chair",
            "source": "gdino_sam2_rgbd",
        }
        self.assertEqual(int(raster_mask((12, 12), view).sum()), 84)
        row = {
            "track_id": 8,
            "furniture_auto": {"name": "chair"},
            "furniture_reconstructed": True,
            "instance_type": "chair",
            "position_m": [0, 0, 1],
            "instance_views": [dict(view, frame_idx=i) for i in [0, 1, 2]],
        }
        audit = {"instances": [{"track_id": 8}], "sampled_frames": [0, 1, 2], "held_reasons": {}}
        (self.folder / "runtime.json").write_text(json.dumps({"session_id": "test"}))
        (self.folder / "instance_fusion.json").write_text(json.dumps({"auto_furniture": audit}))
        (self.folder / "tracks.json").write_text(json.dumps([row]))
        (self.folder / "poses.ndjson").write_text(
            "\n".join(json.dumps({"frame_idx": i, "pose": p.tolist()}) for i, p in self.poses.items())
        )
        report = verify(self.folder, dataset=self.folder)
        self.assertEqual(report["instances"][0]["baseline_m"], 0.2)
        row["instance_views"][1]["frame_idx"] = 0
        (self.folder / "tracks.json").write_text(json.dumps([row]))
        with self.assertRaises(ValueError):
            verify(self.folder, dataset=self.folder)

    def test_include_only_unreviewed_static_furniture_candidates(self):
        example = {"class_name": "furniture", "observations": [self.sample("chair", 0.0, 0)]}
        records = [{**example, "track_id": i} for i in range(1, 6)]
        records[1]["class_name"] = "sign"
        records[2]["motion_state"] = "moving"
        (self.folder / "tentative_tracks.json").write_text(json.dumps(records))
        semantic = {"rows": [{"track_id": 4, "action": "hold"}]}
        out = self.resolver.include_candidates([records[0]], self.folder, semantic)
        self.assertEqual([r["track_id"] for r in out], [1, 5])
        self.assertEqual(semantic["counts"], {"hold": 1, "keep": 1})
        self.assertEqual(self.resolver.include_candidates(out, self.folder, semantic), out)

    def test_recorded_manual_review_is_not_overridden(self):
        reviewed = {"class_name": "furniture", "furniture_review": {"name": "user"}, "furniture_reconstructed": True}
        item = {"class_name": "sign", "track_id": 52}
        self.assertIsNone(self.resolver([reviewed, item]))
        self.resolver.annotate([reviewed, item])
        self.assertNotIn("furniture_auto", reviewed)
        self.assertNotIn("furniture_auto", item)

    def test_fusion_conserves_source_data_and_non_furniture(self):
        obs = [self.sample("chair", 0, i) for i in (0, 3, 6)]
        raw = {
            "track_id": 5,
            "class_name": "furniture",
            "position_m": [0.0, 0.0, 2.0],
            "observations": obs,
            "frames": [0, 3, 6],
            "first_frame": 0,
            "last_frame": 6,
            "best_frame": 0,
            "best_box": obs[0]["box"],
            "num_obs": 3,
            "sources": ["synthetic"],
            "dimensions_m": [0.6, 0.4, 1.0],
        }
        other = {**raw, "track_id": 8, "class_name": "sign", "position_m": [9.0, 10.0, 2.0]}
        mask = np.zeros((32, 32), np.uint8)
        mask[6:27, 8:22] = 1
        support = (cv2.integral(mask), int(mask.sum()), obs[0]["box"], 2.0, 3.1)

        def views(f):
            return [(self.sample("chair", 0, f), np.array([[0.0, 0.0, 3.0]]))]

        with (
            patch.object(self.resolver, "_views", side_effect=views),
            patch.object(self.resolver, "_depth", return_value=self.depth),
            patch.object(self.resolver, "_project", return_value=support),
        ):
            out, audit = fuse_instances(
                [raw, other], poses=self.poses, camera_k=self.k, furniture_resolver=self.resolver
            )
            self.resolver.annotate(out)
        self.assertEqual(len(out), 2)
        self.assertFalse(audit["held_furniture"])
        chair = next(t for t in out if t["track_id"] == 5)
        self.assertEqual(chair["furniture_auto"]["kind"], "office_chair")
        self.assertEqual([o["source_track_id"] for o in chair["observations"]], [5, 5, 5])
        unrelated = next(t for t in out if t["track_id"] == 8)
        self.assertEqual(unrelated["position_m"], other["position_m"])
        self.assertNotIn("furniture_auto", unrelated)


if __name__ == "__main__":
    unittest.main()
