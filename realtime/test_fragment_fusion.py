"""CPU-only checks for cross-view fragments and evidence conservation."""

import json
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from fragment_fusion import _panel_visits, fuse_fragments


def track(tid, label, box, x=0.0, *, frames=range(5), depth=5.0, z=0.0, score=0.75):
    obs = [
        {
            "frame_idx": frame,
            "source_track_id": tid,
            "box": list(box),
            "depth_m": depth,
            "position_m": [x, 0.0, z],
            "conf": score,
            "quality": score,
            "class_name": label,
            "source": "test",
            "truncated": False,
        }
        for frame in frames
    ]
    return {
        "track_id": tid,
        "class_name": label,
        "position_m": [x, 0.0, z],
        "dimensions_m": [0.6, 0.4, 0.15],
        "observations": obs,
        "num_obs": len(obs),
        "frames": list(frames),
        "best_frame": frames[0],
        "best_score": score,
        "best_box": list(box),
        "sources": ["test"],
    }


def provenance(rows):
    result = Counter()
    for t in rows:
        for o in t["observations"] + t.get("duplicate_observations", []):
            result[o["source_track_id"], o["frame_idx"]] += 1
        result.update(provenance(t.get("parts", [])))
    return result


class FragmentTest(unittest.TestCase):
    def test_panel_position_balances_independent_passes_only(self):
        frames = [*range(20), 70, 71, 72]
        panel = track(11, "sign", [10, 20, 70, 60], frames=frames)
        poses = {f: np.eye(4) for f in frames}
        for o in panel["observations"]:
            f = o["frame_idx"]
            if f < 70:
                poses[f][:3, 3] = [0.1 * f, -8, 0]
            else:
                poses[f][:3, 3] = [8, 0.3 * (f - 70), 0]
                o["position_m"] = [1.6, 0, 0]

        def signature(frame, box):
            return None, np.array([[0.1], [0.1], [0.9]])

        result = _panel_visits(panel, poses, signature)
        self.assertEqual(result["center_m"], [0.8, 0, 0])
        self.assertEqual([len(v["frames"]) for v in result["visits"]], [20, 3])
        self.assertIsNone(_panel_visits(panel, poses, lambda *args: None))
        panel["observations"][-1]["truncated"] = True
        self.assertIsNone(_panel_visits(panel, poses, signature))
        panel["observations"][-1]["truncated"] = False
        for f in frames[-3:]:
            poses[f][:3, 3] = [0.3 * (f - 70), -8, 0]
        self.assertIsNone(_panel_visits(panel, poses, signature))

    def test_ground_panels_use_a_measured_union_and_keep_raw_support(self):
        a = track(1, "drain_grate", [10, 10, 80, 40])
        a["duplicate_observations"] = [dict(a["observations"][0], source_track_id=81)]
        a["merged_track_ids"] = [1, 81]
        b = track(2, "drain_grate", [73, 15, 143, 46], 0.82)
        b["observations"][0]["truncated"] = True
        src = [a, b]
        old = deepcopy(src)
        merged, audit = fuse_fragments(src)
        self.assertEqual(old, src)
        self.assertEqual(merged, fuse_fragments(src[::-1])[0])
        self.assertEqual(len(merged), 1)
        row = merged[0]
        self.assertEqual(row["best_box"], [10, 10, 143, 46])
        self.assertEqual(row["position_m"], [0.41, 0.0, 0.0])
        self.assertEqual(row["dimensions_m"], [1.42, 0.4, 0.15])
        self.assertEqual(row["frames"], list(range(5)))
        self.assertNotEqual(row["best_frame"], 0)
        self.assertEqual(row["merged_track_ids"], [1, 2, 81])
        self.assertEqual(provenance(src), provenance(merged))
        self.assertEqual(audit["merges"][0]["evidence"][0]["reason"], "ground_seam")
        json.dumps([merged, audit], allow_nan=False)

    def test_ground_adjacency_alone_is_not_identity(self):
        a = track(1, "drain_grate", [10, 10, 80, 40])
        for b in (
            track(2, "drain_grate", [115, 10, 185, 40], 0.75),
            track(3, "drain_grate", [75, 10, 145, 40], 0.75, z=0.55),
            track(4, "drain_grate", [75, 10, 145, 40], 0.75, frames=range(2)),
            track(5, "drain_grate", [75, 10, 145, 40], 1.7),
        ):
            self.assertEqual(len(fuse_fragments([a, b])[0]), 2)
        b = track(6, "drain_grate", [11, 11, 82, 42], 0.2)
        a["category_review"] = {"shape": "grate"}
        b["category_review"] = {"shape": "cover"}
        self.assertEqual(len(fuse_fragments([a, b])[0]), 2)
        a["category_review"]["shape"] = "cover"
        self.assertEqual(len(fuse_fragments([a, b])[0]), 1)

    def test_context_does_not_vote_or_create_an_object_when_parent_is_missing(self):
        a = track(3, "drain_grate", [10, 10, 60, 50])
        b = track(5, "drain_grate", [1, 1, 610, 510], 1.4, score=0.95)
        b["category_review"] = {"action": "fragment", "parent_id": 3, "supported_frames": [0, 1, 2, 3]}
        result, _ = fuse_fragments([a, b])
        self.assertEqual(result[0]["part_track_ids"], [5])
        self.assertEqual(result[0]["best_box"], a["best_box"])
        self.assertEqual(result[0]["position_m"], a["position_m"])
        self.assertEqual(provenance([a, b]), provenance(result))
        result, audit = fuse_fragments([b])
        self.assertFalse(result)
        self.assertEqual(audit["held"][0]["track_id"], 5)

    def test_sign_panel_and_attached_post_use_independent_views(self):
        a = track(20, "sign", [10, 10, 90, 100], z=1.2)
        pole = track(12, "pillar", [39, 97, 55, 162], 0.1, z=0.2, score=0.9)
        row, audit = fuse_fragments([a, pole])
        self.assertEqual(len(row), 1)
        self.assertEqual(row[0]["class_name"], "sign")
        self.assertEqual(row[0]["best_box"], [10, 10, 90, 162])
        self.assertEqual(audit["merges"][0]["evidence"][0]["reason"], "sign_post")
        pole = track(10, "pillar", [77, 97, 90, 162], 0.1, z=0.2)
        self.assertEqual(len(fuse_fragments([a, pole])[0]), 2)

    def test_projection_needs_distinct_localized_views(self):
        a = track(1, "sign", [10, 10, 30, 80], frames=[1, 3, 5])
        b = track(2, "pillar", [10, 10, 30, 80], 0.75, frames=[2, 4, 6])
        self.assertEqual(len(fuse_fragments([a, b])[0]), 2)
        args = {"camera_k": np.eye(3), "poses": {f: np.eye(4) for f in range(1, 7)}}
        self.assertEqual(len(fuse_fragments([a, b], **args)[0]), 1)
        del args["poses"][6]
        self.assertEqual(len(fuse_fragments([a, b], **args)[0]), 2)

    def test_covers_require_overlap_and_reciprocal_projection(self):
        box = [10, 20, 70, 36]
        a = track(7, "manhole_cover", box, frames=[0, 1, 3, 5])
        b = track(8, "manhole_cover", box, 0.65, frames=[0, 2, 4, 6])
        args = {"camera_k": np.eye(3), "poses": {i: np.eye(4) for i in range(7)}}
        self.assertEqual(len(fuse_fragments([a, b])[0]), 2)
        self.assertEqual(len(fuse_fragments([a, b], **args)[0]), 1)
        b["observations"][0]["box"] = [80, 20, 140, 36]
        self.assertEqual(len(fuse_fragments([a, b], **args)[0]), 2)

    def test_co_visible_objects_block_an_overlap_bridge(self):
        a = track(1, "sign", [1, 10, 40, 80])
        b = track(2, "sign", [1, 10, 100, 80])
        c = track(3, "sign", [61, 10, 100, 80])
        result, audit = fuse_fragments([a, b, c])
        self.assertEqual(len(result), 2)
        self.assertEqual(audit["conflicts"][0]["pair"], [1, 3])
        for key in ["row_instance", "group_entity_id", "part_of_class"]:
            self.assertEqual(len(fuse_fragments([dict(a, **{key: True}), b])[0]), 2)

    def test_single_boundary_crop_abstains_but_repeated_separation_is_a_veto(self):
        a = track(1, "sign", [1, 10, 40, 80])
        b = track(2, "sign", [1, 10, 40, 80])
        b["observations"][3].update(box=[70, 10, 100, 80], truncated=True)
        self.assertEqual(len(fuse_fragments([a, b])[0]), 1)
        b["observations"][4].update(box=[70, 10, 100, 80], truncated=True)
        self.assertEqual(len(fuse_fragments([a, b])[0]), 2)

    def test_matching_sign_color_filters_background_but_not_another_sign(self):
        a = track(1, "sign", [1, 10, 40, 80])
        b = track(2, "sign", [1, 10, 40, 80])
        b["observations"][-1]["box"] = [70, 10, 100, 80]
        with TemporaryDirectory() as root:
            rgb = Path(root) / "rgb"
            rgb.mkdir()
            image = np.zeros((90, 110, 3), dtype=np.uint8)
            image[:, :45, 0] = 200
            for frame in (0, 4):
                cv2.imwrite(str(rgb / f"{frame:06d}.png"), image)
            rows, audit = fuse_fragments([a, b], dataset=root)
            self.assertEqual(len(rows), 1)
            self.assertEqual(audit["merges"][0]["evidence"][0]["outliers"], [(2, 4)])
            self.assertEqual(provenance([a, b]), provenance(rows))
            image[:, 70:, 0] = 200
            cv2.imwrite(str(rgb / "000004.png"), image)
            self.assertEqual(len(fuse_fragments([a, b], dataset=root)[0]), 2)

    def test_sign_with_a_partial_post_can_switch_to_a_horizontal_background(self):
        a = track(21, "sign", [10, 10, 50, 60])
        b = track(22, "sign", [10, 10, 50, 95])
        b["observations"][-1]["box"] = [60, 70, 155, 90]
        with TemporaryDirectory() as root:
            rgb = Path(root) / "rgb"
            rgb.mkdir()
            # Split a blue panel around a hue histogram boundary. The post
            # and gray margins leave <30% support in each individual bin.
            hsv = np.zeros((100, 160, 3), dtype=np.uint8)
            hsv[10:60, 10:24] = (99, 195, 210)
            hsv[10:60, 24:38] = (101, 195, 210)
            for frame in (0, 4):
                cv2.imwrite(str(rgb / f"{frame:06d}.png"), cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
            rows, audit = fuse_fragments([a, b], dataset=root)
            self.assertEqual(len(rows), 1)
            self.assertEqual(audit["merges"][0]["evidence"][0]["outliers"], [(22, 4)])
            self.assertEqual(provenance([a, b]), provenance(rows))
            b["observations"][-1]["box"] = [60, 10, 100, 95]
            self.assertEqual(len(fuse_fragments([a, b], dataset=root)[0]), 2)

    def test_alternating_sign_panels_require_reciprocal_geometry_and_color_layout(self):
        face = [10, 10, 70, 55]
        a = track(31, "sign", face, frames=range(0, 17, 2))
        b = track(32, "sign", face, 0.8, frames=[1, 3, 5, 6, 7, 9, 10])
        c = track(33, "sign", face, 0.9, frames=[12, 14, 16])
        # One tracker jumps to a narrower portrait sign in a busy scene.
        b["observations"][-1]["box"] = [85, 10, 108, 52]
        args = {"camera_k": np.eye(3), "poses": {i: np.eye(4) for i in range(17)}}
        self.assertEqual(len(fuse_fragments([a, b], **args)[0]), 2)
        with TemporaryDirectory() as root:
            rgb = Path(root) / "rgb"
            rgb.mkdir()
            image = np.full((90, 170, 3), 235, np.uint8)
            image[32:55, 10:70] = (220, 70, 0)
            image[10:52, 85:108] = (220, 70, 0)
            for frame in range(17):
                cv2.imwrite(str(rgb / f"{frame:06d}.png"), image)
            self.assertEqual(len(fuse_fragments([a, b], dataset=root)[0]), 2)
            rows, audit = fuse_fragments([a, b, c], dataset=root, **args)
            self.assertEqual(len(rows), 1)
            self.assertEqual(provenance([a, b, c]), provenance(rows))
            self.assertEqual(rows[0]["fragment_track_ids"], [31, 32, 33])
            self.assertIn((32, 10), [v for e in audit["merges"][0]["evidence"] for v in e["outliers"]])
            self.assertEqual(rows, fuse_fragments([c, b, a], dataset=root, **args)[0])
            # A retained conflict with another comparable sign always vetoes.
            b["observations"][-1]["box"] = [85, 10, 145, 55]
            self.assertEqual(len(fuse_fragments([a, b], dataset=root, **args)[0]), 2)
            b["observations"][-1]["box"] = [85, 10, 108, 52]
            # Same average hue with inverted lettering/background order.
            image[10:55, 10:70] = image[10:55, 10:70][::-1].copy()
            cv2.imwrite(str(rgb / "000001.png"), image)
            self.assertEqual(len(fuse_fragments([a, b], dataset=root, **args)[0]), 2)

    def test_tree_trunk_inside_crown_beats_wide_background_crop(self):
        trunk = track(4, "tree", [40, 30, 60, 99], 0.2)
        crown = track(5, "tree", [0, 0, 100, 100], 0.4, z=2.2, score=0.5)
        result, _ = fuse_fragments([trunk, crown])
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["best_box"], trunk["best_box"])

    def test_parked_bike_appearance_survives_detector_switches(self):
        a = track(3, "motorcycle", [10, 10, 100, 100], depth=5.0)
        b = track(4, "sign", [11, 12, 99, 90], 1.8, depth=6.15)
        b["appearance"] = {"color": "粉色", "description": "粉色摩托车"}
        row, _ = fuse_fragments([a, b])
        self.assertEqual(len(row), 1)
        self.assertEqual(row[0]["class_name"], "motorcycle")
        self.assertEqual(row[0]["appearance"], b["appearance"])
        self.assertEqual(len(fuse_fragments([dict(a, motion_state="moving"), b])[0]), 2)
        self.assertEqual(len(fuse_fragments([dict(a, appearance={"color": "红色"}), b])[0]), 2)
        b["observations"][2]["box"] = [120, 10, 215, 90]
        self.assertEqual(len(fuse_fragments([a, b])[0]), 2)

    def test_adjacent_support_for_matching_color_without_merging_by_color_alone(self):
        a = track(1, "motorcycle", [15, 10, 110, 99], frames=[1, 3, 5, 7])
        b = track(2, "motorcycle", [10, 10, 100, 98], 1.6, frames=[1, 2, 3, 4, 6, 8])
        for r in [a, b]:
            r["appearance"] = {"color": "粉色"}
        self.assertEqual(len(fuse_fragments([a, b])[0]), 2)
        args = {"camera_k": np.eye(3), "poses": {f: np.eye(4) for f in range(1, 9)}}
        self.assertEqual(len(fuse_fragments([a, b], **args)[0]), 1)
        b["observations"][0]["box"] = [115, 10, 220, 99]
        self.assertEqual(len(fuse_fragments([a, b], **args)[0]), 2)


if __name__ == "__main__":
    unittest.main()
