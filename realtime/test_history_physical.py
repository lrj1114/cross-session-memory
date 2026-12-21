"""Physical reconstruction on synthetic RGB-D geometry and an in-memory ledger."""

import json
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from history_ground import Camera, evidence, overlaps, review
from history_physical import plan


def slots(camera, observation):
    return {"kind": "continuous_slots"}


class GroundEvidence(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        (root / "pose").mkdir()
        (root / "depth").mkdir()
        (root / "camera_info.json").write_text(
            json.dumps(
                {
                    "intrinsics": [[100, 0, 120], [0, 100, 80], [0, 0, 1]],
                    "width": 240,
                    "height": 160,
                }
            )
        )
        # Five downward-facing poses moving 10 pixels (15 cm) per frame.
        poses = np.tile(np.diag([1.0, -1, -1, 1]), (5, 1, 1))
        poses[:, 2, 3] = 1.5
        poses[:, 0, 3] = np.arange(-2, 3) * 0.15
        np.savetxt(root / "pose/poses.txt", poses.reshape(-1, 16))
        self.camera = Camera(root, np.eye(4))
        self.depth = np.full((160, 240), 1.5, dtype=np.float32)
        np.save(root / "depth/000002.npy", self.depth)
        self.full = self.camera.measure(2, [70, 60, 170, 100])
        self.half = self.camera.measure(2, [70, 60, 170, 80])
        self.support = []
        for f in range(5):
            x = 70 - (f - 2) * 10
            measurement = self.camera.measure(f, [x, 60, x + 100, 100], self.depth)
            self.support.append({**measurement, "score": 0.8})

    def test_upper_half_joins_whole_using_independent_full_views(self):
        self.support[2]["score"] = 0.95  # best view lies halfway along the baseline
        self.assertEqual(self.full["center"], [0, 0, 0])
        np.testing.assert_allclose(self.camera.project(0, self.full["center"]), [140, 80])
        proof = evidence(self.camera, [self.full, self.half], self.support, visual=slots)
        self.assertEqual(proof["reason"], "continuous_slots")
        self.assertEqual(proof["coverage"], 1)
        self.assertEqual(proof["baseline_m"], 0.6)
        self.assertEqual(proof["box"], self.support[proof["frame"]]["box"])
        self.assertSetEqual(set(proof["support_frames"]), set(range(5)))

    def test_neighbor_height_and_nonplanar_depth_are_not_ground_duplicates(self):
        nearby = self.camera.measure(2, [115, 60, 215, 100])
        raised = self.camera.measure(2, self.full["box"], self.depth - 0.16)
        for other in [nearby, raised]:
            self.assertFalse(overlaps(self.camera, self.full, other))
        slope = np.broadcast_to(np.linspace(1, 2, 240), self.depth.shape)
        self.assertIsNone(self.camera.measure(2, self.full["box"], slope))
        self.assertIsNone(self.camera.measure(2, self.full["box"], self.depth * 0))
        self.assertIsNone(self.camera.measure(3, self.full["box"]))

    def test_repeated_frames_and_conflicting_visual_proofs_cannot_confirm(self):
        pair = [self.full, self.half]
        repeated = self.support[:3] * 3
        self.assertIsNone(evidence(self.camera, pair, repeated, visual=slots))

        def conflict(camera, view):
            return {"kind": "round_cover" if view["frame"] < 2 else "continuous_slots"}

        self.assertIsNone(evidence(self.camera, pair, self.support, visual=conflict))
        self.camera.poses[:, 0, 3] = 0
        self.assertIsNone(evidence(self.camera, pair, self.support, visual=slots))

    def test_transitive_overlap_requires_one_proof_for_the_entire_group(self):
        # A-B and B-C each overlap by 75%, A-C only by 50%.
        rows = [
            {
                "entity_id": key,
                "obs_id": f"obs-{key}",
                "frame": 2,
                "frames": [2],
                "box": [x, 60, x + 100, 100],
                "evidence_json": "{}",
            }
            for key, x in zip("ABC", (45, 70, 95), strict=True)
        ]
        result = review(self.camera, rows, self.support)
        self.assertEqual(result["pending"], [["A", "B", "C"]])
        self.assertEqual(result["merges"], [])


class HistoryPlan(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            CREATE TABLE entities(entity_id TEXT PRIMARY KEY, first_seen_seq INTEGER, class_name TEXT);
            CREATE TABLE entity_observations(session_id TEXT, entity_id TEXT, observation_kind TEXT);
        """)
        self.sessions = {}
        self.ground = {}
        self.category = {
            "merges": [],
            "corrections": {},
            "summary": {},
            "conflicts": [],
        }

    def visit(self, sid, seen, merge=None):
        seq = len(self.sessions) + 1
        self.sessions[sid] = {"seq_no": seq}
        for key in seen:
            self.db.execute("INSERT OR IGNORE INTO entities VALUES (?,?,'drain_grate')", (key, seq))
            self.db.execute("INSERT INTO entity_observations VALUES (?,?,'seen')", (sid, key))
        self.ground[sid] = {"merges": []}
        if merge:
            self.ground[sid]["merges"].append(
                {"members": list(merge), "primary": merge[0], "target": "drain_grate"}
            )

    def test_baseline_independent_but_later_co_observation_requires_its_own_proof(self):
        self.visit("first", "AB", "AB")
        self.visit("later", "AB")
        isolated = plan(
            self.db,
            {"first": self.ground["first"]},
            self.category,
            {"first": self.sessions["first"]},
        )
        self.assertEqual(isolated["aliases"], {"B": "A"})
        combined = plan(self.db, self.ground, self.category, self.sessions)
        self.assertEqual(combined["aliases"], {})
        self.assertEqual(len(combined["pending"]), 1)

    def test_reviewed_sign_keeps_the_full_view_and_its_later_visit(self):
        first, later = "20260813_152548", "20260827_151638"
        full = f"entity:{first}:dsg:5692549928996307079"
        blurry = f"entity:{first}:dsg:7998392938210001829"
        self.visit(first, [full, blurry])
        self.visit(later, [full])
        self.db.execute("UPDATE entities SET class_name='sign'")
        # Even a new automatic proposal in reverse order must keep the reviewed primary.
        self.category["merges"].append(dict(
            session_id=first, primary=blurry, members=[blurry, full], target="sign"
        ))
        result = plan(self.db, self.ground, self.category, self.sessions)
        self.assertEqual(result["aliases"], {blurry: full})
        self.assertEqual([(g["session_id"], g["entity_id"]) for g in result["groups"]], [(first, full)])
        self.assertEqual(result["groups"][0]["reason"], "reviewed_same_sign")

    def test_failed_plane_needs_positive_vertical_evidence_and_no_valid_revisit(self):
        self.visit("first", "AB")
        self.ground["first"]["invalid"] = ["a", "b"]
        high = dict(valid_ratio=0.8, spread_m=1.1, height_box_m=2.1, context={"door": 0.5})
        self.category["rows"] = [
            dict(
                entity_id=key,
                session_id="first",
                obs_id=key.lower(),
                original="drain_grate",
                views=[high if key == "A" else dict(high, valid_ratio=0.1)],
            )
            for key in "AB"
        ]
        decision = plan(self.db, self.ground, self.category, self.sessions)
        self.assertEqual(decision["changes"], {"A": "unclassified"})
        self.visit("later", "A")
        self.category["rows"].append(dict(self.category["rows"][0], session_id="later", obs_id="c"))
        self.assertFalse(plan(self.db, self.ground, self.category, self.sessions)["held"])

    def test_recurring_proof_keeps_original_identity(self):
        self.visit("first", "A")
        self.visit("second", "AB", "BA")
        self.visit("third", "AB", "AB")
        result = plan(self.db, self.ground, self.category, self.sessions)
        self.assertEqual(result["aliases"], {"B": "A"})
        self.assertEqual([g["entity_id"] for g in result["groups"]], ["A", "A"])
        self.assertFalse(result["pending"])

    def test_shared_alias_must_not_collapse_different_objects_on_a_later_visit(self):
        self.visit("first", "AB", "AB")
        self.visit("second", "BC", "BC")
        self.visit("third", "AC")
        result = plan(self.db, self.ground, self.category, self.sessions)
        self.assertEqual(result["aliases"], {"B": "A"})
        self.assertEqual([g["session_id"] for g in result["pending"]], ["second"])

    def test_category_correction_requires_an_explicit_matching_target(self):
        self.visit("first", "A")
        self.visit("second", "AB")
        self.db.execute(
            "UPDATE entities SET class_name=CASE WHEN entity_id='A' THEN 'sign' ELSE 'fire_cabinet' END"
        )
        self.category["merges"].append(
            {
                "session_id": "second",
                "primary": "B",
                "members": ["A", "B"],
                "target": "fire_cabinet",
            }
        )
        with self.assertRaisesRegex(ValueError, "Inconsistent target classes"):
            plan(self.db, self.ground, self.category, self.sessions)
        self.category["corrections"]["A"] = {"target": "fire_cabinet"}
        result = plan(self.db, self.ground, self.category, self.sessions)
        self.assertEqual(result["aliases"], {"B": "A"})
        self.assertEqual(result["changes"], {"A": "fire_cabinet"})


if __name__ == "__main__":
    unittest.main()
