"""Offline audit invariants independent of GPU, recordings and review state."""

import gzip
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

import numpy as np

from audit_v41_regression import (
    index_tracks,
    lineage,
    load_reviews,
    semantic_index,
    shared_frames,
    trace,
)
from evaluate_realtime import load_gt_phase2_objects, match_objects


class TestRegression(unittest.TestCase):
    def setUp(self):
        self.old = {"track_id": 23, "best_frame": 120, "best_box": [40, 40, 60, 60], "class_name": "pillar"}

    def track(self, tid=90, cls="pillar", box=None):
        box = box or self.old["best_box"]
        return {
            "track_id": tid,
            "best_frame": 123,
            "best_box": box,
            "class_name": cls,
            "observations": [{"frame_idx": 120, "box": box}],
        }

    def trace(self, live=(), final=(), rejected=(), semantic=None, review=None, lost=False):
        frames = {120}

        def view(rows):
            return index_tracks(rows, frames)[120]

        return trace(
            self.old,
            review or {"status": "correct"},
            "",
            view(live),
            view(final),
            {"rejected": rejected},
            semantic or {},
            *lineage(final, frames),
            lost,
        )

    def test_retained_by_same_frame_even_after_best_frame_changes(self):
        result = self.trace([self.track(9)], [self.track()])
        self.assertEqual(result["status"], "confirmed_retained")
        self.assertEqual(result["live_ids"], [9])
        self.assertEqual(result["direct_ids"], [90])
        self.assertEqual(result["final_overlap"][0]["best_frame"], 123)

    def test_group_overview_and_archived_alias_are_excluded_from_single_object_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "reviewed.sqlite3"
            db = sqlite3.connect(path)
            db.executescript("""
                CREATE TABLE entities (entity_id TEXT, class_name TEXT, mobility TEXT,
                  entity_kind TEXT, status TEXT, position_m TEXT);
                CREATE TABLE entity_observations (entity_id TEXT, session_id TEXT,
                  observation_kind TEXT, position_m TEXT);
                INSERT INTO entities VALUES
                  ('member', 'temporary_sign', 'movable', 'object', 'live', '[0,0,0]'),
                  ('alias', 'sign', 'movable', 'object', 'archived', '[0,0,0]');
                INSERT INTO entity_observations VALUES
                  ('member', '20260827_151638', 'seen', '[0,0,0]'),
                  ('alias', '20260827_151638', 'seen', '[0,0,0]');
            """)
            db.close()
            truth = load_gt_phase2_objects(path)
        self.assertEqual([row["entity_id"] for row in truth], ["member"])
        prediction = {"class_name": "temporary_sign", "position_m": np.zeros(3)}
        overview = dict(prediction, group_observation={"group_entity_id": "group:entrance"})
        member = dict(prediction, position_m=[0.25, 0, 0])
        pairs, _, candidates = match_objects(truth, [overview, member])
        self.assertEqual(pairs, [(0, 1, 0.25)])
        self.assertEqual(candidates, {1})

    def test_name_correction_must_match_note(self):
        review = {"status": "error", "note": "是白色展示牌"}
        corrected = self.trace(final=[self.track(cls="sign")], review=review)
        self.assertEqual(corrected["status"], "note_correction")
        other = self.trace(final=[self.track(cls="door")], review=review)
        self.assertEqual(other["status"], "class_changed")

    def test_background_requires_explicit_evidence(self):
        label = {"status": "error", "note": "应该是地面"}
        item = self.track()
        result = self.trace([item], semantic={90: {"action": "hold", "reason": "与背景相似"}}, review=label)
        self.assertEqual(result["status"], "note_background_hold")
        self.assertEqual(self.trace(review=label)["status"], "unlinked")

    def test_moving_vehicle_is_excluded_from_static_tracks(self):
        item = self.track()
        item["motion_state"] = "moving"
        self.assertEqual(self.trace([item])["status"], "held_motion")

    def test_window_hold_only_applies_to_discarded_frames(self):
        item = self.track()
        decisions = semantic_index(
            {
                "rows": [{"track_id": 90, "action": "keep"}],
                "window_views": [{"track_id": 90, "observations": item["observations"]}],
            }
        )
        row = self.trace([item], semantic=decisions)
        self.assertEqual(row["status"], "window_hold")
        self.assertEqual(row["semantic"][0]["remaining_track_action"], "keep")
        self.assertNotIn((121, 90), decisions)
        self.assertEqual(decisions[90]["action"], "keep")

    def test_reconstructed_common_frames_require_two_direct_links(self):
        data = Path(__file__).parent / "testdata/v4_shared_boxes.json.gz"
        old = json.loads(gzip.decompress(data.read_bytes()))
        frames = {o["frame_idx"] for t in old for o in t["observations"]}
        raw = index_tracks(old, frames)
        absent = index_tracks([], frames)
        incomplete = shared_frames(old, raw, absent, {}, {}, {}, {})
        self.assertEqual(len(incomplete), 60)
        self.assertEqual({r["result"] for r in incomplete}, {"待核"})
        self.assertTrue(any(r["pair"] == [1023, 1043] and r["frame"] == 3504 for r in incomplete))

    def test_no_retention_from_id_or_weak_overlap(self):
        missing = self.trace(final=[self.track(23, box=[5, 5, 10, 10])])
        self.assertEqual(missing["status"], "unlinked")
        self.assertEqual(self.trace(lost=True)["status"], "unlocalized")
        weak = self.trace(final=[self.track(23, box=[47, 40, 67, 60])])
        self.assertEqual(weak["status"], "partial_overlap")
        self.assertEqual(weak["direct_ids"], [])
        conflict = self.trace(final=[self.track(23), self.track(99)])
        self.assertEqual(conflict["status"], "ambiguous")

    def test_blocked_or_part_independently_traceable(self):
        outer = self.track(17, "car", [0, 0, 100, 100])
        rejection = {"reason": "contained_part", "box": self.old["best_box"], "parent_box": outer["best_box"]}
        result = self.trace(final=[outer], rejected=[rejection])
        self.assertEqual(result["parent_ids"], [17])
        self.assertEqual(result["status"], "absorbed_part")
        self.assertEqual(result["direct_ids"], [])
        held = self.trace(rejected=[rejection])
        self.assertEqual(held["status"], "part_candidate")
        occluded = self.trace(rejected=[{"reason": "human_occlusion", "box": self.old["best_box"]}])
        self.assertEqual(occluded["status"], "human_occlusion")

    def test_gate_hold_vs_merged_and_unresolved_parts(self):
        item = self.track()
        held = self.trace([item], semantic={90: {"action": "hold"}})
        self.assertEqual(held["status"], "semantic_hold")
        orphan = self.trace([item], semantic={90: {"action": "part"}})
        self.assertEqual(orphan["status"], "part_candidate")
        outer = self.track(17, "door", [0, 0, 100, 100])
        outer["parts"] = [item]
        self.assertEqual(self.trace([item], [outer])["parent_ids"], [17])

    def test_duplicate_can_later_become_part(self):
        body = self.track(17, "sign", [10, 10, 100, 100])
        detail = [43, 40, 51, 60]
        rejected = [
            {"box": self.old["best_box"], "parent_box": detail, "parent_class": "sign", "reason": "duplicate_box"},
            {"box": detail, "parent_box": body["best_box"], "class_name": "sign", "reason": "contained_part"},
        ]
        row = self.trace(final=[body], rejected=rejected)
        self.assertEqual(row["status"], "duplicate_box")
        self.assertEqual(row["duplicate_targets"], [17])
        self.assertEqual(row["direct_ids"], [])

    def test_split_constrains_lineage_to_its_source_frame(self):
        a = self.track(923, box=[5, 5, 20, 20])
        b = self.track(10000000, box=[70, 50, 90, 70])
        a["observations"][0].update(source_track_id=923, frame_idx=119)
        b["duplicate_observations"] = [{"source_track_id": 923, "frame_idx": 120, "box": self.old["best_box"]}]
        result = self.trace([self.track(923)], [a, b])
        self.assertEqual(result["status"], "lineage")
        self.assertEqual(result["source_ids"], [10000000])

    def test_read_only_annotation_namespace(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "reviews.db"
            db = sqlite3.connect(p)
            db.execute("CREATE TABLE v4_reviews (kind TEXT, id TEXT, status TEXT)")
            db.execute(
                "INSERT INTO v4_reviews VALUES ('track','ab:4','correct'),('track','ac:4','error'),('event','ab:7','error')"
            )
            db.commit()
            db.close()
            self.assertEqual(load_reviews(p, "ab"), {4: {"id": "ab:4", "kind": "track", "status": "correct"}})
            self.assertFalse(load_reviews(p, "aa"))


if __name__ == "__main__":
    unittest.main()
