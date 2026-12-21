"""CPU regressions for depth-backed cone counting in settled windows."""

from __future__ import annotations

import json
import unittest
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
from cone_instances import _footprint, _match_history, _ordered, refine_cone_instances
from row_instances import STRIPES, _Member, striped_cone_supported


class TestConeInstances(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dataset = Path(temp.name)
        for folder in ("rgb", "depth"):
            (self.dataset / folder).mkdir()
        self.k = np.array([[220.0, 0, 240], [0, 220.0, 95], [0, 0, 1]])
        self.pose = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 1.4], [0, 0, 0, 1]])
        self.frames = range(18)
        self.poses = {i: self.pose for i in self.frames}
        # A level road with no depth at all in the cone body.
        self.depth = np.zeros((240, 480), dtype=np.float32)
        self.depth[192:] = 1.4 * self.k[1, 1] / (np.arange(192, 240)[:, None] - 95)

    def capture(self, centers, *, orange=False):
        image = np.full((240, 480, 3), 26, dtype=np.uint8)
        rows = []
        for tid, center in enumerate(centers, start=1):
            x, y, u, v = box = [center - 14, 144, center + 14, 192]
            if orange:
                image[y:v, x:u] = [20, 120, 220]
            else:
                for band in (11, 20, 29):
                    image[y + band : y + band + 4, x:u] = 220
            rows.append(
                {
                    "track_id": tid,
                    "class_name": "traffic_cone",
                    "position_m": [(center - 240) / 65, 3.4, 0.34],
                    "first_frame": 0,
                    "last_frame": self.frames[-1],
                    "observations": [{"frame_idx": i, "box": box, "conf": 0.8} for i in self.frames],
                }
            )
        for i in self.frames:
            self.assertTrue(cv2.imwrite(str(self.dataset / "rgb" / f"{i:06d}.png"), image))
            np.save(self.dataset / "depth" / f"{i:06d}.npy", self.depth)
        return rows

    def refine(self, rows, **kwargs):
        return refine_cone_instances(
            rows, dataset=self.dataset, poses=self.poses, camera_k=self.k, track_ids=count(100), **kwargs
        )

    def test_cluttered_window_preserves_irregular_spacing_and_distinct_neighbours(self):
        rows = self.capture([70, 115, 310])
        # Two IDs on the same physical cone, plus a close but separate cone.
        rows.append({**rows[0], "track_id": 9})
        result, audit = self.refine(rows)
        self.assertEqual(len(result), 3)
        self.assertEqual([g["layout"] for g in audit["layouts"]], ["line"])
        self.assertEqual(len(audit["groups"][0]), 3)
        gaps = np.diff(sorted(r["position_m"][0] for r in result))
        self.assertGreater(gaps[1], 3 * gaps[0])
        self.assertTrue(any({1, 9} <= set(t["merged_track_ids"]) for t in result))
        self.assertEqual(self.refine(reversed(rows)), (result, audit))
        for r in result:
            (best,) = [o for o in r["observations"] if o["frame_idx"] == r["best_frame"]]
            self.assertEqual(best["box"], r["best_box"])
            self.assertEqual(len(set(r["frames"])), r["num_obs"])
        json.dumps([result, audit], allow_nan=False)

    def test_time_boundary_and_unrelated_classes(self):
        rows = self.capture([90])
        later = {**rows[0], "track_id": 7, "last_frame": 20}
        stale = {**rows[0], "track_id": 8, "observations": [{"frame_idx": 18}]}
        unrelated = {"class_name": "bench", "track_id": 10}
        with patch("cone_instances._read_views", return_value=([], set())) as read:
            result, _ = self.refine([*rows, later, stale, unrelated], current_frame=17)
            self.assertEqual(result, [*rows, unrelated])
            self.assertTrue(all(c.args[1] <= 17 for c in read.call_args_list))
            self.assertTrue(all(7 not in [tid for _, tid in c.args[2].values()] for c in read.call_args_list))

    def test_one_overview_can_split_without_reusing_existing_ids(self):
        rows = self.capture([120, 200])
        wide = {
            **rows[0],
            "observations": [
                {"frame_idx": i, "box": [100, 144, 218, 192], "conf": 0.91} for i in self.frames
            ],
        }
        unrelated = {"class_name": "bench", "track_id": 100}
        # Stub only the stripe detector. Use the real depth and RGB data.
        proposals = [(STRIPES, r["observations"][0]["box"], 0.87) for r in rows]
        with patch("cone_instances._cones", return_value=proposals):
            result, _ = self.refine([wide, unrelated])
        self.assertEqual([r["track_id"] for r in result], [1, 100, 101])
        self.assertEqual(result[1], unrelated)
        for r in (result[0], result[2]):
            self.assertEqual(r["cone_instance"]["source_track_ids"], [1])
            self.assertEqual(r["num_obs"], 6)

    def test_unverified_orange_panel_is_deferred(self):
        result, audit = self.refine(self.capture([177], orange=True))
        self.assertFalse(result)
        self.assertEqual([r["track_id"] for r in audit["deferred"]], [1])

    def test_local_bands_on_another_object_do_not_create_a_cone(self):
        rows = self.capture([120])
        # The detector and the stripe recovery path both see a short run of
        # highlights. Repetition and valid ground alone do not prove a cone.
        image = np.full((240, 480, 3), 108, dtype=np.uint8)
        for y in (155, 164, 173):
            image[y:y+4, 117:123] = (80, 198, 206)
        for i in self.frames:
            self.assertTrue(cv2.imwrite(str(self.dataset / "rgb" / f"{i:06d}.png"), image))
        box = rows[0]["observations"][0]["box"]
        self.assertFalse(striped_cone_supported(image[:, :, 1], box))
        with patch("cone_instances._cones", return_value=[(STRIPES, box, .91)]):
            result, audit = self.refine(rows)
        self.assertFalse(result)
        self.assertEqual(audit["measured_cones"], 0)
        self.assertEqual(audit["deferred"][0]["track_id"], 1)

    def test_sunlit_cones_keep_their_broad_contrast(self):
        image = np.full((48, 32), 95, dtype=np.uint8)
        for y in (13, 22, 31):
            image[y:y+4] = 246
        self.assertTrue(striped_cone_supported(image, [0, 0, 32, 48]))
        self.assertFalse(striped_cone_supported(image, [-2, 0, 32, 48]))

    def test_partial_views_do_not_veto_a_long_detection(self):
        rows = self.capture([120])

        def read(_dataset, frame, *_args):
            return [], ({1} if frame in (0, 3, 6) else set())

        with patch("cone_instances._read_views", side_effect=read):
            result, audit = self.refine(rows)
        self.assertEqual(result, rows)
        self.assertFalse(audit["deferred"])

    def test_invalid_ground_cannot_create_an_instance(self):
        self.depth.fill(0)
        rows = self.capture([80, 150])
        result, audit = self.refine(rows)
        self.assertEqual(rows, result)
        self.assertEqual(audit["measured_cones"], 0)
        self.assertFalse(audit["groups"])

    def test_depth_units_agree(self):
        gray = np.zeros_like(self.depth)
        args = (0, [200, 144, 228, 192], 0.8, 1, gray)
        metres = _footprint(*args, self.depth, self.pose, self.k)
        milli = _footprint(*args, np.rint(self.depth * 1000).astype(np.uint16), self.pose, self.k)
        np.testing.assert_allclose(metres.xyz, milli.xyz, atol=0.001)

    def test_prior_cannot_create_missing_slots_or_change_geometry(self):
        members = [_Member(STRIPES, np.array([x, 0.0, 0.0]), tid=i) for i, x in enumerate([1.2, 3.1, 7.3])]
        entities = {
            str(i): {"class_name": "traffic_cone", "pos": [x, 0.0, 0.0]}
            for i, x in enumerate([1.3, 3.2, 5.0, 7.4])
        }
        anchors = ({"row": list(entities)}, entities)
        self.assertEqual(_match_history(members, "line", anchors), {0: "0", 1: "1", 2: "3"})
        self.assertEqual([m.xyz[0] for m in members], [1.2, 3.1, 7.3])

    def test_four_corners_are_ordered_around_the_perimeter(self):
        group = [
            _Member(STRIPES, np.array([x, y, 0.0]), tid=i)
            for i, (x, y) in enumerate([(0, 0), (2, 3), (0, 3), (2, 0)])
        ]
        layout, ordered = _ordered(group)
        self.assertEqual(layout, "quadrilateral")
        self.assertEqual(len(ordered), 4)
        self.assertTrue(all(np.linalg.norm(m.xyz - ordered[i - 1].xyz) <= 3.0 for i, m in enumerate(ordered)))


if __name__ == "__main__":
    unittest.main()
