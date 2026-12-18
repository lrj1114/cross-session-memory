"""Facility tests use synthetic camera observations only."""

from __future__ import annotations

import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from audit_structure_fusion import audit, trace_screenshots
from structure_fusion import fuse_structures

K = np.array([[400.0, 0, 320.0], [0, 400.0, 240.0], [0, 0, 1.0]])
POSES = {f: np.eye(4) for f in range(20)}


def track(i, cls, box, x=0.0, y=0.0, z=0.0, *, depth=5.0, frames=range(6), quality=0.8):
    obs = [
        {
            "frame_idx": f,
            "position_m": [x, y, z],
            "class_name": cls,
            "depth_m": depth,
            "box": list(box),
            "source": "detector",
            "conf": 0.8,
            "quality": quality,
            "truncated": False,
        }
        for f in frames
    ]
    return {
        "track_id": i,
        "class_name": cls,
        "observations": obs,
        "num_obs": len(obs),
        "frames": list(frames),
        "best_frame": frames[0],
        "best_box": list(box),
        "best_score": quality,
        "position_m": [x, y, z],
        "dimensions_m": [1.0, 1.0, 1.0],
    }


def run_fusion(rows, **kwargs):
    before = copy.deepcopy(rows)
    result, audit = fuse_structures(rows, poses=POSES, camera_k=K, **kwargs)
    assert before == rows
    json.dumps([result, audit], allow_nan=False)
    return result, audit


class FacilityTests(unittest.TestCase):
    def test_reclassified_support_and_held_alternates_are_counted_once(self):
        source = track(17, "railing", [35, 24, 49, 205])
        for obs in source["observations"]:
            obs["source_track_id"] = source["track_id"]
        pillar = dict(source, track_id=123, class_name="pillar", observations=source["observations"][:4])
        held = dict(source, observations=source["observations"][4:5],
                    duplicate_observations=source["observations"][5:])
        with TemporaryDirectory() as folder:
            run = Path(folder)
            for key, data in {
                "runtime": {"session_id": "current"},
                "base_instances": [source],
                "tracks": [pillar],
                "structure_audit": {"unresolved_parts": [], "summary": {}, "facades": []},
                "railing_audit": {"held": [held]},
            }.items():
                (run / f"{key}.json").write_text(json.dumps(data))
            self.assertEqual(audit(run)["assignments"], {"main": 4, "held": 2})
            pillar["observations"].append(held["duplicate_observations"][0])
            (run / "tracks.json").write_text(json.dumps([pillar]))
            with self.assertRaisesRegex(ValueError, "Missing 0, extra 1"):
                audit(run)

    def test_cabinet_reclassification_requires_all_isolated_evidence(self):
        source = track(11, "sign", [100, 125, 165, 255])
        cabinet = dict(source, class_name="fire_cabinet", observations=source["observations"][2:])
        held = {"track_id": 11, "observations": source["observations"][:2]}
        assets = {"fixed": {"kind": "enclosure", "track_id": 11, "held": [held]}}
        with TemporaryDirectory() as folder:
            run = Path(folder)
            for key, data in {
                "runtime": {"session_id": "current"},
                "base_instances": [source],
                "tracks": [cabinet],
                "structure_audit": {"unresolved_parts": [], "summary": {}, "facades": []},
                "asset_audit": assets,
            }.items():
                (run / f"{key}.json").write_text(json.dumps(data))
            self.assertEqual(audit(run)["assignments"], {"main": 4, "held": 2})
            held["observations"][0] = held["observations"][1]
            (run / "asset_audit.json").write_text(json.dumps(assets))
            with self.assertRaisesRegex(ValueError, "Missing 1, extra 1"):
                audit(run)

    def test_shaft_and_arm_but_not_adjacent_lamp(self):
        tracks = [
            track(1, "lamp_post", [110, 80, 132, 360]),
            track(2, "lamp_post", [100, 50, 212, 355], x=1.8, depth=6.4),
            track(3, "lamp_post", [230, 70, 250, 350], x=0.3),
        ]
        result, log = run_fusion(tracks)
        self.assertEqual(
            [t["merged_track_ids"] if "merged_track_ids" in t else [t["track_id"]] for t in result],
            [[1, 2], [3]],
        )
        self.assertTrue(log["conflicts"])
        self.assertEqual(len(result[0]["duplicate_observations"]), 6)

    def test_unsupported_canopy_held(self):
        whole = track(1, "bench", [120, 220, 267, 300])
        canopy = track(2, "bench", [0, 0, 600, 260], x=1)
        result, log = run_fusion([whole, canopy])
        self.assertEqual(result, [whole])
        self.assertEqual(log["unresolved_parts"][0]["track_id"], 2)

    def test_missing_poses_no_disjoint_join(self):
        a = track(1, "bench", [120, 220, 267, 300], frames=range(4))
        b = track(2, "bench", [121, 220, 267, 300], x=0.7, frames=range(4, 9))
        self.assertEqual(len(fuse_structures([a, b], camera_k=K)[0]), 2)
        combined, log = run_fusion([a, b])
        self.assertEqual(len(combined), 1)
        self.assertGreaterEqual(len(log["links"][0]["projected"]), 3)
        c = track(3, "bench", [290, 220, 437, 300], x=0.4, frames=range(4, 9))
        self.assertEqual(len(run_fusion([a, c])[0]), 2)

    def test_cabinet_and_bin_require_different_visual_evidence(self):
        whole = track(1, "fire_cabinet", [100, 100, 200, 200])
        top = track(2, "electrical_box", [110, 102, 190, 127])
        separate = track(3, "fire_cabinet", [205, 105, 290, 200], x=0.8)
        with TemporaryDirectory() as name:
            folder = Path(name)
            (folder / "rgb").mkdir()
            for radius, expected in ((6, "trash_can"), (20, "fire_cabinet")):
                for f in range(6):
                    im = np.full((240, 320, 3), 125, dtype=np.uint8)
                    cv2.circle(im, (150, 150), radius, (0, 0, 200), -1)
                    cv2.imwrite(str(folder / "rgb" / f"{f:06d}.png"), im)
                result, log = run_fusion([whole, top, separate], dataset=folder)
                self.assertEqual(len(result), 2)
                self.assertEqual(result[0]["class_name"], expected)
                self.assertEqual(result[0]["part_track_ids"], [2])
                self.assertEqual(len(log["containers"]), 1)

    def test_long_facade_requires_building_and_overlapping_observation_support(self):
        rows = [track(i, "building", [10 + 50 * i, 100, 110 + 50 * i, 133], x=2 * i) for i in range(4)]
        grille = track(5, "railing", [65, 102, 150, 130], x=2.2)
        fence = track(6, "railing", [300, 102, 370, 130], x=2.3, y=2)
        result, log = run_fusion([*rows, grille, fence])
        self.assertEqual(len(result), 2)
        self.assertIn(5, result[0]["part_track_ids"])
        self.assertEqual(result[1]["track_id"], 6)
        self.assertAlmostEqual(log["facades"][0]["geometry"]["extent_m"], 6)
        rows[2]["position_m"][1] = 20
        for o in rows[2]["observations"]:
            o["position_m"][1] = 20
        self.assertFalse(run_fusion(rows)[1]["facades"])

    def test_missing_or_duplicate_source_id(self):
        t = track(1, "bench", [120, 220, 267, 300])
        with self.assertRaises(ValueError):
            run_fusion([t, t])
        with self.assertRaises(ValueError):
            run_fusion([t], raw_tracks=[dict(t, track_id=2)])
        self.assertEqual(fuse_structures([t])[0], [t])

    def test_projective_gap_with_one_counterexample(self):
        a = track(1, "bench", [100, 190, 232, 284], frames=range(4))
        b = track(2, "bench", [106, 190, 227, 284], x=1.3, frames=range(9, 14))
        result, audit = run_fusion([a, b])
        self.assertEqual(len(result), 1)
        self.assertGreaterEqual(len(audit["links"][0]["projected"]), 3)
        b["observations"].append(dict(b["observations"][0], frame_idx=2, box=[250, 190, 371, 284]))
        b.update(frames=[2, *b["frames"]], num_obs=6)
        self.assertEqual(len(run_fusion([a, b])[0]), 2)

    def test_two_whole_cabinets_rejoin_without_losing_panels(self):
        rows = []
        for i, frames in ((1, range(6)), (3, range(6, 12))):
            rows.append(track(i, "fire_cabinet", [100, 100, 185, 220], frames=frames))
            rows.append(track(i + 1, "electrical_box", [110, 118, 173, 148], frames=frames))
        rows.append(track(5, "fire_cabinet", [209, 100, 280, 220], x=1, frames=range(6, 12)))
        result, audit = run_fusion(rows)
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["merged_track_ids"], [1, 3])
        self.assertEqual(result[0]["part_track_ids"], [2, 4])
        self.assertEqual(audit["instances"][0]["parts"], 12)
        self.assertEqual(audit["instances"][0]["input_ids"], [1, 2, 3, 4])
        self.assertEqual(audit["summary"]["resolved_groups"], 1)
        self.assertEqual(len(fuse_structures(rows, camera_k=K)[0]), 3)

    def test_tenuous_conflicting_labels_not_independent_items(self):
        cone = track(1, "traffic_cone", [100, 110, 190, 216], frames=range(18))
        confused = track(2, "bench", [100, 110, 192, 216], frames=range(4))
        distant = track(3, "bench", [102, 113, 191, 222], depth=6.1, x=2.2, frames=range(4))
        result, audit = run_fusion([cone, confused, distant])
        self.assertEqual(result, [cone, distant])
        self.assertEqual(audit["unresolved_parts"][0]["reason"], "conflicting_category")
        self.assertEqual(audit["unresolved_parts"][0]["track_id"], 2)

    def test_clipped_part_of_bin_is_not_another_bin(self):
        full = track(1, "trash_can", [100, 110, 190, 216], frames=range(18))
        part = track(2, "trash_can", [110, 120, 138, 142], depth=6.0, x=1)
        result, audit = run_fusion([full, part])
        self.assertEqual(result, [full])
        self.assertEqual(audit["unresolved_parts"][0]["track_id"], 2)
        self.assertEqual(len(audit["unresolved_parts"][0]["observations"]), 6)

    def test_screenshot_trace_is_not_number_matching(self):
        old = track(1, "bench", [100, 110, 190, 216])
        current = track(9, "bench", [100, 110, 190, 216])
        unrelated = track(1, "bench", [200, 100, 290, 200])
        records = [(t, "main", t["observations"][0]) for t in (current, unrelated)]
        exact, missing = trace_screenshots([old], records, [1, 9])
        self.assertEqual(exact["matches"][0]["instance_id"], 9)
        self.assertEqual(exact["status"], "exact")
        self.assertEqual(missing["status"], "missing_in_baseline")
        self.assertEqual(trace_screenshots([old], records * 2, [1])[0]["status"], "ambiguous")


if __name__ == "__main__":
    unittest.main()
