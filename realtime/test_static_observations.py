"""Regression checks for causal pre-lift filtering and source-frame evidence."""

from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from perception_tracker import HybridPerceptionTracker, OnlineTrack
from static_observations import HUMAN, MOTION, MotionGate, grid_input, person_mask


class TestStaticObservations(unittest.TestCase):
    def setUp(self):
        self.k = np.array([[200.0, 0, 64], [0, 200.0, 64], [0, 0, 1.0]])
        self.bgr = np.zeros((128, 128, 3), np.uint8)
        self.depth = np.full((128, 128), 4.0, np.float32)
        with patch.object(HybridPerceptionTracker, "_load_models"):
            self.detector = HybridPerceptionTracker(self.k, 128, 128, device_str="cpu")
        self.detector._detect_yolo = lambda _: []

    @staticmethod
    def box(label, xyxy, conf=0.9):
        return {"cls": label, "box": xyxy, "conf": conf, "source": "park"}

    def run_frame(self, idx, rows):
        self.detector._detect_yolo_park = lambda _: rows
        return self.detector.process_frame(idx, self.bgr, self.bgr, self.depth, np.eye(4))

    def test_depth_layer_not_entire_person_rectangle(self):
        z = np.full((32, 32), 3.0, np.float32)
        z[:, 4:8] = 6.0
        mask = person_mask(z, [{"bbox_xyxy": [16, 16, 112, 112]}])
        self.assertEqual(mask[10, 10], HUMAN)
        self.assertEqual(mask[10, 6], 0)
        self.assertEqual(mask[1, 10], 0)

    def test_motion_requires_both_color_and_depth_and_recent_pose(self):
        gate = MotionGate(self.k)
        self.assertFalse(gate.mask(0, np.eye(4), grid_input(self.bgr, self.depth), []).any())
        self.depth[24:96, 24:96] = 2.0
        self.assertFalse(gate.mask(1, np.eye(4), grid_input(self.bgr, self.depth), []).any())
        self.bgr[24:96, 24:96] = 220
        out = gate.mask(2, np.eye(4), grid_input(self.bgr, self.depth), [])
        self.assertEqual(out[14, 14], MOTION)
        self.assertFalse(out[0, 0])
        self.assertFalse(gate.mask(20, np.eye(4), grid_input(self.bgr, self.depth), []).any())

    def test_motion_removed_before_percentile_and_tracking_on_recovered_image(self):
        self.run_frame(0, [])
        self.bgr[20:105, 20:105] = 200
        self.depth[20:105, 20:105] = 2.0
        self.detector._detect_yolo_park = lambda _: [self.box("sign", [24, 24, 88, 88])]
        prepared = self.detector.prepare_detections(self.bgr, self.bgr, self.depth)
        self.assertFalse(self.detector.tracks)
        result = self.detector.track_prepared(1, np.eye(4), prepared)
        self.assertFalse(result["obs"])
        self.assertEqual(result["rejected"][0]["reason"], "motion")
        self.assertFalse(self.detector.tracks)

    def test_prefer_unoccluded_evidence_even_if_score_lower(self):
        person = self.box("person", [16, 16, 54, 90])
        self.depth[16:90, 16:54] = 2.0
        self.detector._detect_yolo = lambda _: [person]
        self.run_frame(0, [self.box("sign", [20, 20, 108, 95])])
        tr = self.detector.tracks[1]
        self.assertGreater(tr.observations[0]["occlusion"], 0)
        self.assertEqual(tr.observations[0]["depth_m"], 4.0)
        self.detector._detect_yolo = lambda _: []
        self.depth.fill(4.0)
        self.run_frame(1, [self.box("sign", [20, 20, 108, 95], 0.8)])
        self.assertEqual(tr.best_frame, 1)

    def test_vehicle_parts_are_not_new_vehicles(self):
        body = self.box("car", [12, 12, 112, 92])
        plate = self.box("car", [56, 48, 83, 63], 0.95)
        result = self.run_frame(0, [body, plate])
        self.assertEqual([r["reason"] for r in result["rejected"]], ["contained_part"])
        self.assertEqual(len(result["obs"]), 1)
        tr = self.detector.tracks[1]
        self.assertEqual(tr.observations[0]["parts"][0]["box"], plate["box"])
        self.assertEqual(tr.observations[0]["box"], body["box"])
        result = self.run_frame(1, [plate])
        self.assertFalse(result["obs"])
        self.assertEqual(result["rejected"][0]["reason"], "vehicle_fragment")

    def test_farther_plane_is_not_a_part(self):
        body = self.box("car", [12, 12, 112, 92])
        sign = self.box("sign", [56, 48, 83, 63])
        self.depth[48:64, 56:84] = 8.0
        self.assertEqual(len(self.run_frame(0, [body, sign])["obs"]), 2)

    def test_same_frame_duplicate_preserves_both_detector_sources(self):
        a = self.box("car", [15, 12, 112, 92])
        b = {**a, "source": "coco", "box": [16, 10, 114, 90]}
        result = self.run_frame(0, [a, b])
        self.assertEqual(result["rejected"][0]["reason"], "duplicate_box")
        self.assertEqual(self.detector.tracks[1].sources, {"park", "coco"})
        self.assertEqual(self.detector.tracks[1].frames, [0])

    def test_parked_moving_and_discontinuous_tracks(self):
        def vehicle(speed, gap=False):
            tr = OnlineTrack(1, "car", "movable", 0, 0)
            for i in range(8):
                tr.add_obs(
                    i + (20 if gap and i > 4 else 0),
                    np.array([speed * i, 0.0, 0.0]),
                    np.ones(3),
                    [10, 10, 120, 100],
                    0.90,
                    4.0,
                    False,
                    "park",
                )
            return tr

        parked, moving, mixed = vehicle(0.02), vehicle(0.3), vehicle(0.02, True)
        self.assertEqual([t.motion_state for t in [parked, moving, mixed]], ["parked", "moving", "uncertain"])
        self.assertTrue(parked.stable(4))
        self.assertFalse(moving.stable(4))
        self.assertFalse(mixed.stable(4))


if __name__ == "__main__":
    unittest.main()
