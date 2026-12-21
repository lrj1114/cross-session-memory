"""CPU-only passage tests with calibrated camera poses and synthetic detections."""

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from online_vehicles import VehicleWorker
from vehicle_passages import VehiclePassages, vehicle_boxes

K = np.array([[800, 0, 640], [0, 800, 360], [0, 0, 1]], dtype=float)
START = 1_786_671_602.125


def camera(y=0, yaw=0):
    # The camera looks along world +X at zero yaw, with image right along -Y.
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[s, 0, c, 0], [-c, 0, s, y], [0, -1, 0, 1.5], [0, 0, 0, 1]])


def vehicle(pose, y, *, x=30, kind="bus", score=0.9):
    right, _, forward = pose[:3, :3].T @ ([x, y, 1.5] - pose[:3, 3])
    u = float(640 + 800 * right / forward)
    h = float((3.2 if kind == "bus" else 1.65) * 800 / forward)
    return {
        "class_name": kind,
        "confidence": score,
        "bbox_xyxy": [u - h, 360 - h / 2, u + h, 360 + h / 2],
    }


class VehiclePassageTests(unittest.TestCase):
    def setUp(self):
        self.tracker = VehiclePassages("session", ".", K, 1280, 720)

    def test_competing_labels_do_not_count_twice_or_hide_separate_buses(self):
        first, second = vehicle(camera(), -6), vehicle(camera(), 6)
        rows = [
            dict(first, class_name="truck", confidence=0.7),
            first,
            second,
            dict(first, bbox_xyxy=[0, 0, math.nan, 20]),
            dict(first, bbox_xyxy=[0, 0, 60, 60], class_name="person"),
        ]
        self.assertEqual(vehicle_boxes(rows), [first, second])

    def test_moving_camera_passing_parked_vehicles(self):
        for i in range(81):
            pose = camera(y=-8 + 0.2 * i, yaw=0.25 * math.sin(i / 11))
            self.tracker.observe(
                i,
                START + i / 10,
                pose,
                [vehicle(pose, 0), vehicle(pose, 5, kind="car")],
            )
        (event,) = self.tracker.events()
        self.assertEqual(event["event_type"], "vehicle_sighting")
        self.assertEqual(event["metadata"]["frame_count"], 81)
        self.assertNotIn("motion_start_s", event["metadata"])

    def test_angular_jump_separates_adjacent_cars_but_camera_pan_does_not(self):
        # Both steps move by more than a box width in the image. Only the
        # second moves the line of sight in world coordinates.
        for i, (yaw, y) in enumerate([(0, 0), (0.08, 0), (0.08, -4.2)]):
            pose = camera(yaw=yaw)
            box = vehicle(pose, y, x=100, kind="car")
            self.tracker.observe(i, START + i / 10, pose, [box])
        self.assertEqual(
            [[o.frame for o in tr.obs] for tr in self.tracker.active], [[0, 1], [2]]
        )

    def test_bus_survives_ambiguous_labels_without_absorbing_parked_car(self):
        pose = camera()
        for i in range(60):
            box = vehicle(pose, -10 + 0.4 * min(i, 50))
            if i < 4 or 20 <= i < 25 or i > 46:
                box.update(class_name="truck", confidence=0.38)
            if i > 50:
                box.update(class_name="car", confidence=0.92)
            self.tracker.observe(i, START + i / 10, pose, [box])
        (event,) = self.tracker.events()
        m = event["metadata"]
        self.assertEqual(m["vehicle_type"], "bus")
        self.assertEqual((m["frame_start"], m["frame_end"]), (0, 50))

    def test_clipped_car_requires_sustained_motion_relative_to_background(self):
        # Pan the whole image one pixel per frame. Only one sequence also
        # moves the texture inside the clipped box for three consecutive steps.
        rng = np.random.default_rng(0)
        noise = cv2.GaussianBlur(
            rng.integers(0, 256, (200, 400), dtype=np.uint8), (5, 5), 1
        )
        k = np.array([[240, 0, 160], [0, 240, 100], [0, 0, 1]])
        car = {
            "class_name": "car",
            "confidence": 0.85,
            "bbox_xyxy": [200, 70, 320, 130],
        }
        for steps, expected in [
            ([0, 1, 2, 3], []),
            ([0, 9, 18, 19], []),
            ([0, 9, 18, 27], ["dynamic_object_motion"]),
        ]:
            with self.subTest(steps=steps), TemporaryDirectory() as root:
                rgb = Path(root) / "rgb"
                rgb.mkdir()
                tracker = VehiclePassages("session", root, k, 320, 200)
                for i, shift in enumerate(steps):
                    image = noise[:, 40 - i : 360 - i].copy()
                    image[70:130, 200:] = noise[70:130, 200 - shift : 320 - shift]
                    self.assertTrue(cv2.imwrite(str(rgb / f"{i:06d}.png"), image))
                    tracker.observe(i, START + i / 10, camera(), [car])
                tracker.observe(21, START + 2.1, camera(), [])
                self.assertEqual([e["event_type"] for e in tracker.events()], expected)

    def test_parked_fleet_counts_peak_concurrent_buses_once(self):
        pose = camera()
        for i in range(30):
            boxes = [vehicle(pose, 7 * j) for j in range(-2, 3)]
            if i != 12:
                boxes.pop(i % len(boxes))
            self.tracker.observe(i, START + i / 10, pose, boxes)
        (event,) = self.tracker.events()
        self.assertEqual(event["event_type"], "vehicle_sighting")
        m = event["metadata"]
        self.assertEqual((m["max_visible"], m["frame"], m["frame_count"]), (5, 12, 30))
        self.assertEqual(len(m["evidence_views"][0]["boxes"]), 5)
        self.assertEqual(m["boxes"], m["evidence_views"][0]["boxes"])

    def test_passage_revises_sighting_using_capture_time_and_actual_evidence(self):
        records = {}
        for i in range(51):
            pose = camera(y=2 + 0.04 * i)
            boxes = [vehicle(pose, -8 + 0.4 * i)]
            frame, ts = 100 + 2 * i, START + 0.123 * i
            records[frame] = (ts, pose[:3, 3].round(3).tolist(), boxes)
            self.tracker.observe(frame, ts, pose, boxes)
            if i == 8:
                (initial,) = self.tracker.events()
                self.assertEqual(initial["event_type"], "vehicle_sighting")
        (event,) = self.tracker.events()
        self.assertEqual(event["event_id"], initial["event_id"])
        self.assertEqual(event["event_type"], "dynamic_object_motion")
        self.assertEqual(event["event_time_s"], START)
        m = event["metadata"]
        self.assertEqual(m["vehicle_type"], "bus")
        self.assertEqual(
            (m["frame_start"], m["frame_end"], m["frame_count"]), (100, 200, 51)
        )
        self.assertEqual(
            (m["timestamp"], m["timestamp_end"], m["duration_s"]), (START, ts, 6.15)
        )
        self.assertTrue(START <= m["motion_start_s"] < m["motion_end_s"] <= ts)
        self.assertEqual(m["position_source"], "camera_observer")
        self.assertEqual(event["position_m"], records[m["frame"]][1])
        for view, path in zip(
            m["evidence_views"], event["evidence_paths"], strict=True
        ):
            self.assertTrue(path.endswith(f"/{view['frame']:06d}.png"))
            self.assertEqual(
                (view["timestamp"], view["position"], view["boxes"]),
                records[view["frame"]],
            )
        json.dumps(event, allow_nan=False)

    def test_occluded_bus_rejoins_without_inventing_frames(self):
        for i in range(101):
            boxes = [] if 40 <= i < 60 else [vehicle(camera(), -12 + 0.24 * i)]
            self.tracker.observe(i, START + i / 10, camera(), boxes)
        (event,) = self.tracker.events()
        self.assertEqual(event["event_type"], "dynamic_object_motion")
        m = event["metadata"]
        self.assertEqual((m["frame_count"], m["duration_s"]), (81, 10))
        self.assertTrue(all(not 40 <= f < 60 for f in m["evidence_frames"]))
        self.assertEqual(len(m["motion_segments"]), 2)
        self.assertLess(m["motion_segments"][0][1], START + 4)
        self.assertGreaterEqual(m["motion_segments"][1][0], START + 6)

    def test_opposite_direction_after_occlusion_is_a_separate_passage(self):
        for i in range(101):
            boxes = (
                [] if 40 <= i < 60 else [vehicle(camera(), -10 + 0.4 * min(i, 100 - i))]
            )
            self.tracker.observe(i, START + i / 10, camera(), boxes)
        a, b = self.tracker.events()
        self.assertNotEqual(a["event_id"], b["event_id"])
        self.assertEqual(
            [e["event_type"] for e in (a, b)], ["dynamic_object_motion"] * 2
        )
        self.assertEqual(
            (a["metadata"]["frame_end"], b["metadata"]["frame_start"]), (39, 60)
        )

    def test_two_buses_travelling_together_keep_distinct_passages(self):
        for i in range(51):
            boxes = [vehicle(camera(), -10 + 0.4 * i + offset) for offset in (-4, 4)]
            self.tracker.observe(
                i, START + i / 10, camera(), boxes if i % 2 else boxes[::-1]
            )
        a, b = self.tracker.events()
        self.assertNotEqual(a["event_id"], b["event_id"])
        for e in (a, b):
            self.assertEqual(e["event_type"], "dynamic_object_motion")
            self.assertEqual(e["metadata"]["frame_count"], 51)
            self.assertEqual(e["metadata"]["max_visible"], 1)


class VehicleWorkerTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        weights = patch("online_vehicles.vehicle_weights", return_value=Path("fake.pt"))
        weights.start()
        self.addCleanup(weights.stop)

    def worker(self, detect):
        return VehicleWorker(
            "session", self.root, K, 1280, 720, "cpu", self.root, detector=detect
        )

    def test_localization_and_activity_share_one_detection_job(self):
        calls = []
        with self.worker(lambda image: calls.append(image) or []) as worker:
            job = worker.prepare("image")
            self.assertEqual(job.result(), [])
            worker.submit(0, START, None, "image", prepared=job)
        self.assertEqual(calls, ["image"])
        self.assertEqual(worker.stats["frames"], 1)

    def test_queue_preserves_empty_frames_order_and_flushes_final_revision(self):
        # A synthetic detector consumes its input as an index rather than reading a model.
        def detect(i):
            return [] if i < 5 or i >= 56 else [vehicle(camera(), -10 + 0.4 * (i - 5))]

        with self.worker(detect) as worker:
            for i in range(60):
                worker.submit(i, START + 0.1 * i, camera() if i else None, i)
                self.assertLess(len(worker.pending), 6)
            self.assertFalse(worker.output.exists())
            self.assertEqual(worker.events[0]["event_type"], "dynamic_object_motion")
        rows = [json.loads(line) for line in worker.output.read_text().splitlines()]
        self.assertEqual(
            rows, [{"frame_index": i, "vehicles": detect(i)} for i in range(60)]
        )
        self.assertEqual((worker.stats["frames"], worker.stats["boxes"]), (60, 51))
        (final,) = worker.events
        self.assertEqual(final["metadata"]["frame_end"], 55)
        self.assertEqual(final["metadata"]["timestamp_end"], START + 5.5)
        self.assertFalse(worker.pending)

    def test_reject_nonchronological_frame_or_time(self):
        with self.worker(lambda _: []) as worker:
            worker.submit(5, START, None, None)
            for frame, ts in [
                (5, START + 1),
                (4, START + 1),
                (6, START),
                (6, START - 1),
            ]:
                with self.assertRaises(ValueError):
                    worker.submit(frame, ts, None, None)
        self.assertEqual(worker.stats["frames"], 1)
        self.assertEqual(worker.events, [])

    def test_detector_failure_leaves_previous_run_intact(self):
        def fail(_):
            raise RuntimeError("inference failed")

        worker = self.worker(fail)
        worker.output.write_text("previous\n")
        with self.assertRaisesRegex(RuntimeError, "inference failed"), worker:
            worker.submit(0, START, camera(), None)
        self.assertEqual(worker.output.read_text(), "previous\n")


if __name__ == "__main__":
    unittest.main()
