"""Offline regression fixtures for visibility versus identity and absence."""

import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from online_updater import LEDGER_SCHEMA, OnlineMemoryUpdater, init_memory_db
from safety_assets import _blocking_pair, _same_cabinet, review_cabinets
from slow_worker import AsyncSlowWorker


class CabinetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "now"
        ref = self.root / "old"
        for folder in (ref, self.data):
            for sub in ("rgb", "depth", "pose"):
                (folder / sub).mkdir(parents=True)
        self.k = np.array([[400.0, 0, 160], [0, 400.0, 120], [0, 0, 1.0]])
        np.savetxt(ref / "pose/poses.txt", np.eye(4))
        self.render(ref, 0, 0, 5)
        with sqlite3.connect(self.root / "seed") as seed:
            seed.executescript(LEDGER_SCHEMA.read_text())
            seed.execute("INSERT INTO sessions VALUES ('prior',1,'2025','map_v1','[]',0,'{}')")
            seed.execute("""INSERT INTO entities VALUES
                ('asset','fire_cabinet','immovable','live','[0,0,5]',1,1,'箱','object')""")
            seed.execute(
                """INSERT INTO entity_observations VALUES
                ('obs','asset','prior',NULL,?,'[128,64,192,176]',NULL,NULL,'[0,0,5]','seen','live','{}')""",
                (str(ref / "rgb/000000.png"),),
            )
        self.db = init_memory_db(self.root / "seed", self.root / "current", "now", "2026")
        self.addCleanup(self.db.close)
        self.worker = AsyncSlowWorker(self.db, threading.Lock(), "now", self.root)
        self.updater = OnlineMemoryUpdater(self.db, "now", self.data, ref, self.k, 320, 240, self.worker)
        frames = [3, 6, 9, 12]
        observations = []
        for i, f in enumerate(frames):
            pose = np.eye(4)
            pose[0, 3] = 0.25 * i
            self.updater.query_poses[f] = pose
            marker = self.render(self.data, f, 20 * i, 3.5)
            observations.append(
                dict(
                    box=marker,
                    frame_idx=f,
                    depth_m=5.0,
                    source="test",
                    source_track_id=42,
                    class_name="sign",
                    quality=1,
                    conf=0.8,
                )
            )
        self.sign = {
            "track_id": 42,
            "class_name": "sign",
            "sources": ["test"],
            "observations": observations,
            "position_m": [0, 0, 4],
            "best_frame": 3,
            "best_box": observations[0]["box"],
        }

    def render(self, dataset, frame, offset, near):
        image = np.full((240, 320, 3), 125, dtype=np.uint8)
        depth = np.full(image.shape[:2], 5.0, dtype=np.float32)
        x = 147 - offset
        image[92:134, x : x + 26] = (0, 0, 190)
        image[103:108, x + 6 : x + 18] = 255
        depth[136:176, x - 19 : x + 45] = near
        cv2.imwrite(str(dataset / "rgb" / f"{frame:06d}.png"), image)
        np.save(dataset / "depth" / f"{frame:06d}.npy", depth)
        return [x, 92, x + 26, 134]

    def test_label_and_occlusion_are_not_mutually_exclusive(self):
        tracks, changes, audit = review_cabinets([self.sign], self.updater)
        self.assertEqual(tracks[0]["class_name"], "fire_cabinet")
        self.assertEqual(self.sign["class_name"], "sign")
        self.assertEqual(tracks[0]["position_m"], [0, 0, 5])
        self.assertEqual(tracks[0]["best_box"][3] - tracks[0]["best_box"][1], 112)
        self.assertEqual(len(audit["asset"]["views"]), 4)
        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0]["change_type"], "occluded")
        self.assertEqual(len(changes[0]["query_views"]), 2)
        self.assertEqual(changes[0]["track_id"], 42)
        self.assertEqual(changes[0]["entity_id"], "asset")

    def test_preceding_vehicle_frame_cannot_vote_for_cabinet(self):
        wrong = dict(self.sign["observations"][0], frame_idx=1, depth_m=2, quality=10)
        self.sign["observations"].insert(0, wrong)
        self.sign["best_frame"] = 1
        tracks, _, audit = review_cabinets([self.sign], self.updater)
        self.assertEqual(tracks[0]["frames"], [3, 6, 9, 12])
        self.assertNotEqual(tracks[0]["best_frame"], 1)
        self.assertEqual(audit["asset"]["held"][0]["observations"], [wrong])

    def _upper_and_full(self, below_depth=3.4):
        # One distant sign proposal tracks only the visible top of a cabinet.
        # A later pass sees the whole cabinet from a different viewpoint.
        for i, obs in enumerate(self.sign["observations"]):
            x = 128 - 20 * i
            f = obs["frame_idx"]
            im = np.full((240, 320, 3), 125, dtype=np.uint8)
            im[96:107, x + 18 : x + 37] = (0, 0, 180)
            depth = np.full(im.shape[:2], 5, dtype=np.float32)
            depth[108:176, x : x + 64] = below_depth
            np.save(self.data / "depth" / f"{f:06d}.npy", depth)
            cv2.imwrite(str(self.data / "rgb" / f"{f:06d}.png"), im)
            obs["box"] = [x, 65, x + 60, 108]
        self.sign["best_box"] = self.sign["observations"][0]["box"]
        observations = []
        for i, f in enumerate((15, 18, 21, 24, 27, 30)):
            pose = np.eye(4)
            pose[0, 3] = 0.1 * i
            self.updater.query_poses[f] = pose
            self.render(self.data, f, 8 * i, 5)
            observations.append(
                dict(
                    self.sign["observations"][0],
                    frame_idx=f,
                    source_track_id=7,
                    box=[128 - 8 * i, 64, 192 - 8 * i, 176],
                    class_name="fire_cabinet",
                )
            )
        return dict(
            track_id=7,
            class_name="fire_cabinet",
            sources=["test"],
            observations=observations,
            position_m=[0, 0, 5],
            best_frame=15,
            best_box=observations[0]["box"],
        )

    def test_upper_fragment_attaches_without_moving_or_marking_the_clear_cabinet_blocked(self):
        whole = self._upper_and_full()
        tracks, changes, audit = review_cabinets([self.sign, whole], self.updater)
        self.assertEqual(len(tracks), 1)
        self.assertEqual(changes, [])
        self.assertEqual(tracks[0]["track_id"], 7)
        self.assertEqual(tracks[0]["part_track_ids"], [42])
        self.assertEqual(tracks[0]["best_box"], whole["best_box"])
        self.assertEqual(tracks[0]["asset_evidence"]["upper_views"][0]["frame_idx"], 3)
        self.assertEqual(len(audit["asset"]["upper_fragments"][42]), 4)

    def test_red_sign_alone_or_without_a_nearer_occluder_does_not_attach(self):
        whole = self._upper_and_full(below_depth=5)
        tracks, _, _ = review_cabinets([self.sign, whole], self.updater)
        self.assertEqual(len(tracks), 2)
        self._upper_and_full()
        tracks, _, _ = review_cabinets([self.sign], self.updater)
        self.assertEqual(tracks[0]["class_name"], "sign")

    def test_concurrently_visible_separate_sign_vetoes_partial_match(self):
        whole = self._upper_and_full()
        self.sign["observations"].append(
            dict(self.sign["observations"][0], frame_idx=15, box=[16, 64, 72, 110])
        )
        self.assertEqual(len(review_cabinets([self.sign, whole], self.updater)[0]), 2)

    def test_upper_fragment_requires_independent_poses(self):
        whole = self._upper_and_full()
        for obs in self.sign["observations"]:
            self.updater.query_poses[obs["frame_idx"]] = np.eye(4)
        self.assertEqual(len(review_cabinets([self.sign, whole], self.updater)[0]), 2)

    def test_unknown_depth_and_clear_revisit_do_not_trigger(self):
        for i, f in enumerate(self.updater.query_poses):
            self.render(self.data, f, i * 20, 0 if i % 2 else 5)
        self.assertFalse(review_cabinets([self.sign], self.updater)[1])
        self.updater.query_poses.clear()
        self.assertFalse(review_cabinets([self.sign], self.updater)[1])

    def test_no_baseline_or_repeated_stationary_views(self):
        views = [{"frame_idx": f, "depth_m": 5, "near_occ": 0.7} for f in self.updater.query_poses]
        self.assertFalse(_blocking_pair(views, self.updater.query_poses, {"near_occ": 0.5}))
        self.assertFalse(_blocking_pair(views, {v["frame_idx"]: np.eye(4) for v in views}, {"near_occ": 0.1}))
        self.assertFalse(_blocking_pair(views[:2], self.updater.query_poses, {"near_occ": 0.1}))
        self.assertFalse(
            _same_cabinet(
                self.sign,
                {"observations": [{"frame_idx": 3, "depth_m": 5, "box": [10, 90, 40, 132]}]},
            )
        )

    def test_blocked_without_detection_does_not_create_a_sighting_or_departure(self):
        tracks, candidates, _ = review_cabinets([], self.updater)
        self.assertEqual(tracks, [])
        self.assertIsNone(candidates[0]["track_id"])
        decision = {
            "same_place": True,
            "cabinet_visible_before": True,
            "foreground_blocks": True,
            "confidence": "high",
            "summary_zh": "灭火器箱被挡住",
        }
        for field in (
            "same_place",
            "cabinet_visible_before",
            "foreground_blocks",
            "confidence",
        ):
            self.assertFalse(self.worker._is_confirmed("occluded", dict(decision, **{field: "false"})))
        with patch("slow_worker.call_qwen_vlm", return_value=decision):
            self.worker.put(candidates[0])
            self.worker.start()
            self.worker.stop_and_drain()
        self.assertEqual(len(self.worker.confirmed_alerts), 1)
        event = self.db.execute("SELECT * FROM events").fetchone()
        self.assertEqual((event["change_type"], event["entity_id"]), ("occluded", "asset"))
        self.assertEqual(len(json.loads(event["details_json"])["query_views"]), 2)
        self.assertTrue(Path(json.loads(event["evidence_paths"])[0]).is_file())
        later = init_memory_db(self.root / "current", self.root / "next", "next", "2027", 2)
        self.addCleanup(later.close)
        self.assertEqual(
            tuple(later.execute("SELECT status,last_seen_seq FROM entities").fetchone()),
            ("live", 1),
        )
        self.assertEqual(
            later.execute("SELECT count(*) FROM events WHERE change_type='occluded'").fetchone()[0],
            1,
        )
        self.assertEqual(later.execute("SELECT count(*) FROM entity_observations").fetchone()[0], 1)
        self.assertFalse(later.execute("PRAGMA foreign_key_check").fetchall())
