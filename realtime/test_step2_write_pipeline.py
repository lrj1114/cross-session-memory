"""Unit & integration tests for Step 2 write-path upgrades:
1. DynamicObjectTracker (3 parallel blue carts MOT + color estimation) & event deduplication.
2. SceneZoneEventDetector (ground-plane ray projection + multi-view hull footprint_xy).
3. LocalWindowSettler (asynchronous 2-4s sliding-window track settling).
4. R-Tree polygon bounding box indexing in build_memory.finish().
"""
from __future__ import annotations

import json
import sqlite3
import unittest
from pathlib import Path

import numpy as np

from build_memory import finish
from dynamic_tracker import DynamicObjectTracker, deduplicate_session_events, estimate_dominant_color
from local_window_settler import LocalWindowSettler
from perception_tracker import OnlineTrack
from scene_zone_events import project_box_to_ground_footprint, polygon_area_m2


class TestDynamicTrackerAndDedup(unittest.TestCase):
    def test_dominant_color_blue_cart(self):
        bgr = np.zeros((100, 100, 3), dtype=np.uint8)
        bgr[:, :] = (210, 100, 20)  # Strong blue in BGR
        self.assertEqual(estimate_dominant_color(bgr, [10, 10, 90, 90]), "blue")

    def test_three_parallel_blue_carts_stay_separate_and_continuous(self):
        tracker = DynamicObjectTracker("20260813_152548")
        for step in range(15):
            ts = 1000.0 + step * 0.5
            dets = [
                {"class_name": "cart", "position_m": [step * 0.6, 0.0, 0.0], "conf": 0.9, "bbox_xyxy": [10, 10, 50, 50], "color": "blue"},
                {"class_name": "cart", "position_m": [step * 0.6, 2.0, 0.0], "conf": 0.9, "bbox_xyxy": [80, 10, 120, 50], "color": "blue"},
                {"class_name": "cart", "position_m": [step * 0.6 - 1.5, -2.0, 0.0], "conf": 0.9, "bbox_xyxy": [150, 10, 190, 50], "color": "blue"},
            ]
            tracker.update(step * 5, ts, dets)
        settled = tracker.pop_settled(1000.0 + 15 * 0.5 + 4.0, settle_gap_s=3.0)
        self.assertEqual(len(settled), 3)
        self.assertTrue(all(r["color"] == "blue" for r in settled))
        self.assertTrue(all(r["displacement_m"] >= 8.0 for r in settled))

    def test_deduplicate_overlapping_and_consecutive_cart_events(self):
        events = [
            {
                "id": "e1", "event_type": "human_object_interaction", "timestamp": 100.0, "timestamp_end": 115.0,
                "frame_start": 4769, "frame_end": 4903, "position": [0.0, 0.0, 0.0],
                "summary_zh": "一个人正在推着蓝色的推车行走",
            },
            {
                "id": "e2", "event_type": "human_object_interaction", "timestamp": 114.5, "timestamp_end": 125.0,
                "frame_start": 4901, "frame_end": 5005, "position": [3.0, 1.0, 0.0],
                "summary_zh": "园区工作人员推着蓝色手推车沿道路行进约 13 米",
            },
            {
                "id": "e3", "event_type": "human_object_interaction", "timestamp": 115.2, "timestamp_end": 128.0,
                "frame_start": 4904, "frame_end": 5035, "position": [4.0, 1.5, 0.0],
                "summary_zh": "画面中有三个人，其中两个人正在推着蓝色的推车行走",
            },
        ]
        merged = deduplicate_session_events(events)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["frame_start"], 4769)
        self.assertEqual(merged[0]["frame_end"], 5035)
        self.assertEqual(len(merged[0]["merged_event_ids"]), 3)


class TestConstructionZoneProjection(unittest.TestCase):
    def test_ground_plane_projection_without_depth(self):
        K = np.array([[640.0, 0.0, 640.0], [0.0, 640.0, 360.0], [0.0, 0.0, 1.0]])
        # Camera at (0,0,1.35) looking along +X (OpenCV camera +Z -> world +X, +X -> world -Y, +Y -> world -Z)
        pose = np.array([
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 1.35],
            [0.0, 0.0, 0.0, 1.0],
        ])
        proj = project_box_to_ground_footprint([880.0, 320.0, 1020.0, 410.0], K, pose, cam_height_m=1.35)
        self.assertIsNotNone(proj)
        self.assertGreater(proj["area_m2"], 10.0)
        self.assertEqual(len(proj["footprint_xy"]), 4)
        self.assertGreater(proj["position_m"][0], 10.0)  # Far-field in front of camera
        self.assertAlmostEqual(proj["area_m2"], polygon_area_m2(proj["footprint_xy"]), places=2)


class TestLocalWindowSettler(unittest.TestCase):
    def test_async_settler_merges_and_flushes(self):
        emitted = []
        settler = LocalWindowSettler(
            settle_frames=10,
            settle_dist_m=5.0,
            min_obs=2,
            on_settled=lambda clean, fidx, st: emitted.extend(clean),
            async_worker=True,
        )
        tracks = {}
        for tid, x in ((1, 0.0), (2, 0.4)):
            tr = OnlineTrack(track_id=tid, cls="sign", mobility="immovable", first_frame=10, last_frame=10)
            tr.add_obs(10, np.array([x, 0.0, 1.0]), np.array([0.4, 0.4, 0.8]), [100, 100, 150, 180], 0.85, 4.0, False, "yolo_park")
            tr.add_obs(12, np.array([x + 0.05, 0.0, 1.0]), np.array([0.4, 0.4, 0.8]), [102, 100, 152, 180], 0.88, 4.0, False, "yolo_park")
            tracks[tid] = tr
        count = settler.poll(tracks, current_frame=30, cam_xy=(12.0, 0.0))
        self.assertEqual(count, 2)
        final = settler.flush(tracks, final_frame=40)
        self.assertEqual(len(final), len(emitted))
        self.assertGreaterEqual(settler.summary()["batches"], 1)


class TestSpatialFootprintRTree(unittest.TestCase):
    def test_finish_writes_polygon_bbox_into_rtree(self):
        db = sqlite3.connect(":memory:")
        schema = (Path(__file__).resolve().parent / "retrieval_schema.sql").read_text(encoding="utf-8")
        db.executescript(schema)
        db.execute("INSERT INTO recordings VALUES('s1', 1, '2026-08-13', 'map_v1')")
        attrs = json.dumps({"footprint_xy": [[10.0, -5.0], [20.0, -5.0], [20.0, 5.0], [10.0, 5.0]], "area_m2": 100.0})
        db.execute(
            "INSERT INTO nodes VALUES('ep:zone:1','Episode','s1',NULL,NULL,'observed',NULL,15.0,0.0,0.0,NULL,1.0,2.0,'施工区','[]',?)",
            (attrs,),
        )
        finish(db)
        bbox = db.execute("SELECT min_x, max_x, min_y, max_y FROM spatial").fetchone()
        self.assertEqual(bbox, (10.0, 20.0, -5.0, 5.0))


if __name__ == "__main__":
    unittest.main()
