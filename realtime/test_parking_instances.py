"""CPU-only fixtures for the local A-frame solver and its showcase bindings."""

from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from incremental_showcase import _objects
from parking_instances import refine_parking_instances


class ParkingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dataset = Path(tmp.name)
        (self.dataset / "rgb").mkdir()
        (self.dataset / "depth").mkdir()
        self.k = np.array([[500., 0, 360], [0, 500, 55], [0, 0, 1]])
        self.poses = {}
        self.groups = {"row": ["a", "b", "c"]}
        self.entities = {"row": dict(class_name="temporary_sign", desc_zh="A 字停车牌")}
        for i, eid in enumerate(self.groups["row"]):
            self.entities[eid] = dict(pos=[(i-1)*1.7, 5., -.96])

    def scene(self, missing=False, invalid_depth=False):
        """Move the camera laterally past two detections, a duplicate and a vertical sign."""
        tracks = [dict(track_id=tid, class_name="sign", position_m=self.entities[eid]["pos"], observations=[])
                  for tid, eid in [(1, "a"), (2, "b"), (9, "b"), (8, "a")]]
        tracks[2]["merged_track_ids"] = [22]
        for f in range(3):
            self.poses[f] = np.array([[1., 0, 0, .07*f], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
            image = np.full((300, 720, 3), 150, np.uint8)
            depth = np.full(image.shape[:2], 5., np.float32)
            depth[185:] = 650. / (np.arange(185, 300)[:, None] - 55)
            if invalid_depth:
                depth[:, 430:] = 0
            for x in [190, 360] + ([] if missing else [530]):
                x -= 7*f
                for side in (-1, 1):
                    cv2.line(image, (x+side*4, 121), (x+side*22, 179), (20,)*3, 13)
            cv2.imwrite(str(self.dataset / "rgb" / f"{f:06d}.png"), image)
            np.save(self.dataset / "depth" / f"{f:06d}.npy", depth)
            for t, (x, w, pad) in zip(tracks, [(190, 28, 0), (360, 28, 0), (360, 36, 6), (84, 15, 0)]):
                x -= 7*f
                t["observations"].append(dict(frame_idx=f, box=[x-w, 116-pad, x+w, 185+pad], conf=.9))
        return tracks

    def solve(self, tracks, current_frame=None):
        return refine_parking_instances(
            tracks, dataset=self.dataset, poses=self.poses, camera_k=self.k, current_frame=current_frame,
            track_ids=count(1_000_000_000), anchors=(self.groups, self.entities),
        )

    def test_rgbd_recovers_visible_member_and_preserves_unrelated_sign(self):
        tracks = self.scene()
        rows, audit = self.solve(tracks)
        self.assertEqual(audit["groups"], [[1, 2, 1_000_000_000]])
        self.assertEqual(audit["absorbed"], [9])
        self.assertEqual(audit["recovered"], [1_000_000_000])
        by_id = {t["track_id"]: t for t in rows}
        self.assertIs(by_id[8], tracks[-1])
        self.assertEqual(by_id[2]["merged_track_ids"], [2, 22])
        for tid, eid in zip(audit["groups"][0], self.groups["row"]):
            row = by_id[tid]
            self.assertEqual(row["anchor_entity_id"], eid)
            self.assertEqual(row["frames"], [0, 1, 2])
            self.assertNotEqual(row["position_m"], self.entities[eid]["pos"])
            self.assertTrue(any(o["frame_idx"] == row["best_frame"] and o["box"] == row["best_box"]
                                for o in row["observations"]))

    def test_history_alone_and_invalid_depth_do_not_create_members(self):
        for case in (dict(missing=True), dict(invalid_depth=True)):
            with self.subTest(case=case):
                _, audit = self.solve(self.scene(**case))
                self.assertEqual(audit["groups"], [[1, 2]])
                self.assertFalse(audit["recovered"])

    def test_future_observations_cannot_complete_row(self):
        tracks = self.scene()
        rows, audit = self.solve(tracks, current_frame=1)
        self.assertEqual(rows, tracks)
        self.assertFalse(audit["groups"])

    def test_simultaneous_separated_boxes_prevent_absorption(self):
        tracks = self.scene()
        tracks[2]["observations"].append(dict(frame_idx=8, box=[420, 100, 480, 181]))
        tracks[1]["observations"].append(dict(frame_idx=8, box=[300, 100, 350, 181]))
        _, audit = self.solve(tracks)
        self.assertFalse(audit["absorbed"])

    def test_short_labels_keep_unique_keys_and_bound_member_boxes(self):
        rows, audit = self.solve(self.scene())
        tracks = {t["track_id"]: t for t in rows if t.get("anchor_entity_id")}
        for row in tracks.values():
            row["matched_entity_id"] = row["anchor_entity_id"]
        ref = dict(entity_id="a", track_id=1, bbox=tracks[1]["observations"][0]["box"])
        group = dict(group_entity_id="row", name="标牌组", member_track_ids=audit["groups"][0],
                     class_name="temporary_sign", position_m=[0, 5, -1], overview_track_ids=[],
                     overview_frame=0, overview_box=[160, 110, 570, 190], member_reference_frame=0,
                     member_reference_boxes=[ref])
        state = dict(groups=[group], session_id="20260101_120000")
        args = (state, tracks, set(self.entities), Mock(), [0, 1, 2], [[0, 0, 0]], "inc")
        objects, groups = _objects(*args)
        self.assertEqual([o["index"] for o in objects], [1, 2, "S1"])
        self.assertEqual(groups[0]["group_members"], ["inc:1", "inc:2", "inc:1000000000"])
        self.assertEqual(objects[-1]["sign_group_view_id"], "inc:row")
        self.assertNotIn("1000000000", str(objects[-1]["safety"]))
        self.assertEqual(objects[-1]["track_id"], 1_000_000_000)
        self.assertIn("#22", objects[1]["safety"]["review_note_zh"])
        ref["entity_id"] = "b"
        with self.assertRaisesRegex(ValueError, "Stale member box"):
            _objects(*args)


if __name__ == "__main__":
    unittest.main()
