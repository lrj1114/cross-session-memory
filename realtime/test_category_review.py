"""Class-confusion regression tests using local synthetic views, no GPU or recording."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from category_review import (
    PROMPTS,
    _height,
    _rectify,
    _round_cover,
    _views,
    review_categories,
)
from perception_tracker import (
    YOLO_COCO_MAP,
    HybridPerceptionTracker,
    class_mobility,
    map_gdino_label,
)
from semantic_gate import _defer_live, prepare_fusion
from static_observations import VEHICLES, possible_fire_label, separate_parts


def track(tid, cls, box=(10, 10, 110, 90), depth=4.0):
    obs = [
        {
            "frame_idx": f,
            "source_track_id": tid,
            "source": "test",
            "class_name": cls,
            "conf": 0.9,
            "box": list(box),
            "quality": 1.0 - f * 0.01,
            "position_m": [0.0, 0.0, 0.0],
            "depth_m": depth,
            "motion_ratio": 0.0,
            "truncated": False,
        }
        for f in range(12)
    ]
    return {
        "class_name": cls,
        "mobility": class_mobility(cls),
        "track_id": tid,
        "best_frame": 0,
        "best_box": list(box),
        "observations": obs,
        "max_conf": 0.9,
        "motion_state": "parked" if cls in VEHICLES else "static",
    }


def votes(label, h=-1.4, spread=0.05, pink=0.0, **overrides):
    scores = dict.fromkeys(PROMPTS, 0.18)
    scores[label] = 0.31
    return [
        dict(frame=f, scores=scores, height_m=h, spread_m=spread, value=128, red=0.0, pink=pink, **overrides)
        for f in (0, 3, 6, 9)
    ]


def review(rows, evidence):
    original = deepcopy(rows)
    with patch("category_review._classify", return_value=evidence):
        new, audit = review_categories(rows, dataset=None, poses={}, camera_k=np.diag([320.0, 320.0, 1.0]))
    assert rows == original
    json.dumps([new, audit], allow_nan=False)
    return {r["track_id"]: r for r in new}, {r["track_id"]: r for r in audit["rows"]}


class CategoryReviewTests(unittest.TestCase):
    def test_coco_and_open_vocabulary(self):
        self.assertEqual(YOLO_COCO_MAP[1], "bicycle")
        self.assertEqual(YOLO_COCO_MAP[3], "motorcycle")
        self.assertNotEqual(YOLO_COCO_MAP.get(10), "fire_cabinet")
        self.assertIn("motorcycle", VEHICLES)
        self.assertEqual(class_mobility("motorcycle"), "movable")
        self.assertEqual(map_gdino_label("motorcycle"), "motorcycle")
        self.assertEqual(map_gdino_label("fire extinguisher cabinet"), "fire_cabinet")
        self.assertFalse(HybridPerceptionTracker._compatible(None, "fire_cabinet", "electrical_box"))

    def test_cabinet_marker_survives_containment(self):
        crop = np.zeros((50, 40, 3), np.uint8)
        crop[:, :] = (5, 5, 220)
        self.assertFalse(possible_fire_label(crop, [0, 0, 40, 50]))
        crop[10:18, 9:31] = 255
        self.assertTrue(possible_fire_label(crop, [0, 0, 40, 50]))
        car = {"cls": "car", "conf": 0.9, "box": [0, 0, 300, 300], "cloud": (None, 4.0)}
        child = {**car, "cls": "sign", "box": [10, 10, 50, 60], "possible_fire_label": True}
        self.assertEqual(len(separate_parts([car, child], [])), 2)
        panel = dict(track(1, "sign"), pending_asset_review=True)
        cabinet = dict(track(2, "fire_cabinet"), pending_asset_review=True)
        rows, audit = review([panel, cabinet], {1: votes("motorcycle")})
        self.assertEqual(set(rows), {2})
        self.assertEqual(audit[1]["reason"], "unresolved_asset_label")

    def test_live_defer_only_on_conflict(self):
        t = SimpleNamespace(
            cls="drain_grate", observations=[{"camera_relative_height_m": 1.0}], dimensions=[1.0, 1.0, 0.15]
        )
        self.assertTrue(_defer_live(t, "drain_grate"))
        t.observations[0]["camera_relative_height_m"] = -1.5
        self.assertIsNone(_defer_live(t, "drain_grate"))
        self.assertTrue(_defer_live(t, "glass"))
        self.assertTrue(_defer_live(t, "plate"))
        t.observations[0]["box"] = [10, 80, 380, 110]
        self.assertTrue(_defer_live(t, "drain_grate"))
        t.cls = "sign"
        self.assertTrue(_defer_live(t, "motorcycle"))
        self.assertIsNone(_defer_live(t, "sign"))

    def test_live_deferral_revisits_with_full_post_pass_only(self):
        t = dict(track(1, "drain_grate"), semantic=[{"action": "defer_category"}])
        with TemporaryDirectory() as temp, patch("semantic_gate.SemanticGate"):
            root = Path(temp)
            (root / "tentative_tracks.json").write_text(json.dumps([t]))
            staged, _ = prepare_fusion([], root, root)
            self.assertEqual(staged, [])
            staged, _ = prepare_fusion([], root, root, review_deferred=True)
            self.assertEqual(staged[0]["track_id"], 1)

    def test_view_spacing_and_no_motion(self):
        t = track(1, "tree")
        t["observations"][0]["occlusion"] = 0.6
        t["observations"][4]["motion_ratio"] = 0.6
        self.assertEqual([o["frame_idx"] for o in _views(t)], [1, 5, 8, 11])

    def test_ground_rectification_in_local_gravity_frame(self):
        pose = np.diag([1.0, -1.0, -1.0, 1.0])
        pose[:3, 3] = [100.0, 100.0, 107.0]
        k = np.array([[128.0, 0.0, 128.0], [0.0, 128.0, 128.0], [0.0, 0.0, 1.0]])
        depth = np.full((256, 256), 2.0, np.float32)
        box = [98, 98, 158, 158]
        self.assertEqual(_height(depth, box, pose, k), (-2.0, 0.0))
        self.assertEqual(_height(depth * 0, box, pose, k), (None, None))
        im = np.zeros((256, 256, 3), np.uint8)
        cv2.circle(im, (128, 128), 26, (130, 120, 220), -1)
        self.assertTrue(_round_cover(_rectify(im, box, -2.0, pose, k)))
        self.assertIsNone(_rectify(im, box, -2.0, np.eye(4), k))
        im[:] = 0
        im[:, 95:120] = 220
        self.assertFalse(_round_cover(_rectify(im, box, -2.0, pose, k)))

    def test_surface_context_alone_cannot_rescue_curb(self):
        evidence = {
            1: votes("grate"),
            2: votes("grate", h=0.1),
            3: votes("wall", spread=1.2),
            4: votes("curb", rectified={"grate": 0.4}),
            5: votes("paint"),
            6: votes("asphalt"),
            7: votes("asphalt", round_cover=True),
        }
        rows = [track(i, "drain_grate") for i in evidence]
        kept, audit = review(rows, evidence)
        self.assertEqual(set(kept), {1, 7})
        self.assertEqual(audit[4]["track"]["observations"], rows[3]["observations"])
        self.assertEqual(kept[7]["category_review"]["shape"], "cover")

    def test_wide_context_needs_shared_evidence(self):
        rows = [
            track(1, "drain_grate"),
            track(2, "drain_grate", (0, 0, 260, 240)),
            track(3, "drain_grate", (0, 0, 260, 240), 9.0),
        ]
        kept, audit = review(rows, {1: votes("grate"), 2: votes("curb"), 3: votes("curb")})
        self.assertEqual(kept[2]["category_review"]["parent_id"], 1)
        self.assertEqual(audit[2]["action"], "fragment")
        self.assertEqual(audit[3]["action"], "hold")
        # Even a high visual score on a wide box may be explained by a
        # validated smaller subject within the same frames.
        kept, audit = review(rows[:2], {1: votes("grate"), 2: votes("grate")})
        self.assertEqual(kept[2]["category_review"]["parent_id"], 1)
        self.assertEqual(audit[2]["action"], "fragment")

    def test_parked_motorcycle_colors_and_parts(self):
        rows = [
            track(1, "bicycle"),
            track(2, "sign", (12, 16, 36, 40)),
            track(3, "sign", (12, 16, 36, 40), 7.0),
            track(4, "bicycle", (160, 20, 220, 90)),
            track(5, "sign", (12, 16, 36, 40)),
        ]
        kept, audit = review(
            rows,
            {
                1: votes("motorcycle", pink=0.1),
                2: votes("case"),
                3: votes("case"),
                4: votes("bicycle"),
                5: votes("sign"),
            },
        )
        self.assertEqual(set(kept), {1, 3, 4, 5})
        self.assertEqual(kept[1]["appearance"]["description"], "粉色摩托车")
        self.assertEqual(kept[1]["parts"][0]["observations"], rows[1]["observations"])
        self.assertEqual(audit[2]["parent_id"], 1)
        self.assertEqual(kept[4]["class_name"], "bicycle")

    def test_moving_sign_hypothesis_cannot_become_parked(self):
        t = track(1, "sign")
        for obs in t["observations"]:
            obs["position_m"][0] = obs["frame_idx"]
        kept, audit = review([t], {1: votes("motorcycle")})
        self.assertFalse(kept)
        self.assertEqual(audit[1]["reason"], "vehicle_fragment_without_parked_support")
        bike = track(2, "motorcycle", depth=9.0)
        kept, _ = review([t, bike], {1: votes("motorcycle"), 2: votes("motorcycle")})
        self.assertEqual(set(kept), {2})

    def test_tree_prioritizes_measured_trunk_and_cart_requires_height(self):
        rows = [track(1, "tree"), track(2, "cart"), track(3, "cart"), track(4, "tree")]
        rows[0]["observations"][2]["box"] = [0, 10, 20, 120]
        rows[0]["observations"][3]["box"] = [1, 13, 25, 120]
        kept, audit = review(
            rows, {1: votes("tree"), 2: votes("tiles"), 3: votes("cart", spread=0.5), 4: votes("curb")}
        )
        self.assertEqual(set(kept), {1, 3})
        self.assertEqual(kept[1]["best_box"], rows[0]["observations"][2]["box"])
        self.assertEqual(kept[1]["best_frame"], 2)
        self.assertEqual(audit[4]["action"], "hold")

    def test_sign_to_trunk_needs_visual_consensus_and_metric_geometry(self):
        rows = [
            track(1, "sign", (10, 10, 35, 140)),
            track(2, "sign", (10, 10, 35, 140)),
            track(3, "sign"),
            track(4, "sign", (10, 10, 35, 140), depth=14.0),
            track(5, "sign", (10, 10, 35, 140)),
            track(6, "sign", (10, 10, 35, 140)),
        ]
        # Occasional jumps to a large horizontal crop cannot update tree geometry.
        rows[0]["observations"][4].update(box=[0, 0, 210, 45], quality=2)
        evidence = {i: votes("tree") for i in range(1, 7)}
        evidence[2][-1] = votes("parking")[-1]
        evidence[5] = evidence[5][:2]
        evidence[6][0]["scores"]["lamp"] = 0.30
        kept, audit = review(rows, evidence)
        self.assertEqual([r["class_name"] for r in kept.values()], ["tree"] + ["sign"] * 5)
        self.assertEqual(kept[1]["original_class_name"], "sign")
        self.assertEqual(kept[1]["best_box"], rows[0]["best_box"])
        self.assertEqual(kept[1]["duplicate_observations"], [rows[0]["observations"][4]])
        self.assertNotIn(4, kept[1]["frames"])
        self.assertEqual(audit[1]["supported_frames"], [0, 3, 6, 9])
        self.assertEqual(audit[1]["excluded_frames"], [4])

    def test_lamp_needs_prior_tree_consensus_and_a_single_trunk_location(self):
        lamp = track(1, "lamp_post", (10, 10, 50, 140))
        lamp["semantic_review"] = {"views": [{"frame": f, "visual_top": "tree"} for f in (0, 6, 11)]}
        lamp["structure_family"] = "lamp_post"
        lamp["observations"][1]["position_m"] = [1.4, 0, 0]
        lamp["observations"][1]["quality"] = 2.0
        actual_lamp = dict(deepcopy(lamp), track_id=2)
        actual_lamp["semantic_review"]["views"][1]["visual_top"] = "lamp_post"
        mixed = dict(deepcopy(lamp), track_id=3)
        mixed["observations"][0]["position_m"] = [2.5, 0, 0]
        mixed["observations"][9]["position_m"] = [2.5, 0, 0]
        uncertain = dict(deepcopy(lamp), track_id=4)
        kept, audit = review(
            [lamp, actual_lamp, mixed, uncertain],
            {1: votes("tree"), 3: votes("tree"), 4: votes("lamp")},
        )
        self.assertEqual(kept[1]["class_name"], "tree")
        self.assertEqual(kept[1]["original_class_name"], "lamp_post")
        self.assertNotIn("structure_family", kept[1])
        self.assertEqual(audit[1]["excluded_frames"], [1])
        self.assertEqual(audit[1]["original_structure_family"], "lamp_post")
        self.assertNotIn(2, audit)
        for t in [2, 3, 4]:
            self.assertEqual(kept[t]["class_name"], "lamp_post")


if __name__ == "__main__":
    unittest.main()
