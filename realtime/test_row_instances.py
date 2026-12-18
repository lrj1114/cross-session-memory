"""CPU tests with synthetic pinhole geometry and tiny RGB-D fixtures."""

import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import row_instances as rows


def _fixture(root, frames=12, centers=(150, 310, 465)):
    pose = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    k = np.array([[320.0, 0, 320.0], [0, 320.0, 180.0], [0, 0, 1.0]])
    (root / "rgb").mkdir()
    (root / "depth").mkdir()
    image = np.full((360, 640, 3), 140, dtype=np.uint8)
    y, _ = np.indices(image.shape[:2])
    # Horizontal ground at -1.4 m, upright cone faces at 4 m in camera Z.
    depth = 448 / np.maximum(1, y - 180)
    for center in centers:
        image[226:297, center - 15 : center + 15] = 40
        for band in [252, 264, 276]:
            image[band - 3 : band + 3, center - 10 : center + 10] = (89, 203, 202)
        depth[226:297, center - 15 : center + 15] = 4.0
    for frame in range(frames):
        cv2.imwrite(str(root / "rgb" / f"{frame:06d}.png"), image)
        np.save(root / "depth" / f"{frame:06d}.npy", depth.astype(np.float32))
    return {
        "dataset": root,
        "camera_k": k,
        "poses": {i: pose for i in range(frames)},
        "workers": 2,
    }


def _track(tid, box, cls="traffic_cone"):
    return {
        "track_id": tid,
        "class_name": cls,
        "first_frame": 0,
        "last_frame": 11,
        "num_obs": 12,
        "position_m": [0, 4.0, -1.0],
        "observations": [{"frame_idx": f, "box": box, "conf": 0.8} for f in range(12)],
    }


class RowInstanceTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_single_wide_input_recovers_three_independent_measurements(self):
        args = _fixture(self.root)
        source = [
            _track(700, [100, 217, 514, 301]),
            _track(9, [100, 217, 514, 301], "tree"),
        ]
        snapshot = copy.deepcopy(source)
        tracks, audit = rows.reconstruct_rows(
            source, **args, previous_tracks=[_track(31, [288, 227, 332, 295])]
        )
        self.assertEqual(source, snapshot)
        self.assertEqual(tracks[0], source[1])
        self.assertEqual(audit["counts"], {"striped_cone": 3})
        (group,) = audit["groups"]
        self.assertEqual(group["layout"], "line")
        self.assertEqual(audit["retired"][0]["overview"], group["track_ids"])
        self.assertEqual(audit["previous"][0]["direct"], [group["track_ids"][1]])
        self.assertEqual(group["full_frames"], list(range(12)))
        # The unequal physical gaps are measured independently.
        self.assertGreater(group["gaps_m"][0], group["gaps_m"][1])
        np.testing.assert_allclose(group["gaps_m"], [2.0, 1.94], atol=0.055)
        self.assertEqual(len({tuple(t["best_box"]) for t in tracks[1:]}), 3)
        for t in tracks[1:]:
            self.assertLess(t["best_box"][2] - t["best_box"][0], 60)
            self.assertEqual(t["num_obs"], 12)
            self.assertAlmostEqual(t["position_m"][1], 4.0, delta=0.11)
            self.assertEqual(t["frames"], sorted(set(t["frames"])))
            self.assertTrue(
                any(
                    v["frame_idx"] == t["best_frame"] and v["box"] == t["best_box"]
                    for v in t["observations"]
                )
            )
        json.dumps((tracks, audit), allow_nan=False)

    def test_two_members_remain_independent_without_filling_a_gap(self):
        args = _fixture(self.root, centers=(150, 465))
        tracks, audit = rows.reconstruct_rows([], **args)
        self.assertEqual(len(tracks), 2)
        self.assertEqual(audit["groups"], [])
        self.assertEqual(audit["retired"], [])

    def test_previous_ids_never_seed_geometry(self):
        args = _fixture(self.root)
        first, _ = rows.reconstruct_rows(
            [], previous_tracks=[_track(95000000, [1, 5, 333, 299])], **args
        )
        second, _ = rows.reconstruct_rows([], **args)
        self.assertEqual(first, second)

    def test_missing_or_unlocalized_frame_is_never_admitted(self):
        args = _fixture(self.root)
        del args["poses"][1]
        (self.root / "depth" / "000005.npy").unlink()
        tracks, audit = rows.reconstruct_rows([], **args)
        self.assertEqual(audit["frames_scanned"], 10)
        self.assertEqual(audit["missing_frames"], [5])
        self.assertEqual(len(tracks), 3)
        for t in tracks:
            self.assertFalse({1, 5} & set(t["frames"]))

    def test_no_frames_preserves_original_objects(self):
        args = _fixture(self.root, frames=0)
        original = [_track(5, [35, 80, 499, 133])]
        result, audit = rows.reconstruct_rows(original, **args)
        self.assertEqual(result, original)
        self.assertFalse(audit["groups"])

    def test_single_frame_or_missing_depth_cannot_seed_members(self):
        args = _fixture(self.root, frames=1)
        self.assertFalse(rows.reconstruct_rows([], **args)[0])
        np.save(self.root / "depth" / "000000.npy", np.zeros((360, 640), np.float32))
        self.assertEqual(
            rows._frame(self.root, 0, args["poses"][0], args["camera_k"], {}), []
        )

    def test_white_red_posts_need_two_bands_with_white_between(self):
        patch = np.full((140, 100, 3), 90, np.uint8)
        patch[20:115, 47:55] = 230
        for y in (41, 63):
            patch[y : y + 11, 47:55] = (55, 55, 185)
        detected = list(rows._posts(*cv2.split(patch)))
        self.assertEqual([d[0] for d in detected], [rows.POST])
        self.assertFalse(list(rows._cones(*cv2.split(patch))))
        patch[52:63, 47:55] = 30
        self.assertFalse(list(rows._posts(*cv2.split(patch))))

    def test_warning_cone_needs_a_dark_base(self):
        patch = np.full((100, 70, 3), 130, np.uint8)
        patch[18:75, 24:46] = (28, 155, 109)
        patch[75:96, 8:61] = 31
        self.assertEqual(
            rows._sign_kind(patch, (0, 0, 70, 100), "temporary_sign"), rows.WARNING
        )
        patch[75:96] = 130
        self.assertNotEqual(
            rows._sign_kind(patch, (0, 0, 70, 100), "temporary_sign"), rows.WARNING
        )

    def test_perimeter_and_branch_are_not_straightened_together(self):
        members = [
            rows._Member(rows.STRIPES, np.array([x, y, 0.0]))
            for x, y in ((0, 0), (3, 0), (3, 2), (0, 2))
        ]
        layout, _, offsets = rows._layout(members)
        self.assertEqual(layout, "perimeter")
        self.assertIsNone(offsets)
        line = [
            rows._Member(rows.STRIPES, np.array([x, 0.0, 0.0])) for x in (0, 2, 4, 6)
        ]
        branch = rows._Member(rows.STRIPES, np.array([3, 1.5, 0.0]))
        self.assertEqual(rows._straight_core(line + [branch]), line)

    def test_disjoint_visits_do_not_suffice_for_a_group(self):
        members = [
            rows._Member(rows.PARKING, np.array([i, 0.0, 0.0]), {i: None})
            for i in range(3)
        ]
        self.assertEqual(list(rows._components(members)), [])

    def test_intrinsics_and_poses_fail_closed(self):
        for k, p in [(np.zeros((3, 3)), np.eye(4)), (np.eye(3), np.zeros((3, 3)))]:
            with self.assertRaises(ValueError):
                rows.reconstruct_rows([], dataset=self.root, camera_k=k, poses={0: p})

    def test_handoff_preserves_class_ambiguity(self):
        args = _fixture(self.root)
        cone = _track(12, [304, 226, 336, 294])
        sign = dict(
            _track(13, [305, 226, 335, 294], "sign"), first_frame=12, last_frame=23
        )
        match = rows._sign_handover(cone, [sign], args["poses"], args["camera_k"])
        self.assertEqual(match["replaced_by"], [13])
        other = dict(sign, track_id=14)
        self.assertIsNone(
            rows._sign_handover(cone, [sign, other], args["poses"], args["camera_k"])
        )
        self.assertIsNone(
            rows._sign_handover(
                cone, [dict(sign, first_frame=36)], args["poses"], args["camera_k"]
            )
        )

    def test_repeated_views_of_one_body_do_not_authorize_a_second_body(self):
        def make_view(frame, box):
            return rows._View(
                frame,
                rows.STRIPES,
                box,
                0.9,
                np.array([0.0, 4.0, -1.0]),
                4.0,
                0.9,
                100.0,
                "rgb_stripes",
            )

        one = [make_view(f, (5, 5, 40, 85)) for f in range(6)]
        two = [make_view(f, (50, 5, 85, 85)) for f in range(6)]
        a, b = np.array([0.0, 4.0, -1.0]), np.array([0.86, 4.0, -1.0])
        self.assertFalse(rows._distinct_footprints(b, a, one, one))
        self.assertTrue(rows._distinct_footprints(b, a, one, two))

    def test_saturated_stripes_require_three_peaks(self):
        patch = np.full((48, 32), 45, np.uint8)
        for y in (16, 25, 34):
            patch[y - 2 : y + 2] = 255
        self.assertGreater(rows._contrast_score(patch, (0, 0, 32, 48)), 0.8)
        patch[32:36] = 45
        self.assertEqual(rows._contrast_score(patch, (0, 0, 32, 48)), 0.0)


if __name__ == "__main__":
    unittest.main()
