"""Offline-only checks. Never load a model or contact a VLM endpoint."""

import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np
from audit_associations import audit_tracks, reference_objects
from online_updater import (
    LEDGER_SCHEMA,
    OnlineMemoryUpdater,
    init_phase1_only_db,
    red_white_post,
    vehicle_appearance_distance,
)
from perception_tracker import OnlineTrack
from slow_worker import AsyncSlowWorker


def track(tid, cls, pos):
    return OnlineTrack(
        tid,
        cls,
        "movable",
        0,
        8,
        frames=list(range(9)),
        best_frame=4,
        best_box=[20, 30, 120, 150],
        best_truncated=False,
        positions=[np.asarray(pos, dtype=float)],
        dims_list=[np.ones(3)],
    )


class UpdateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source.sqlite3"
        with sqlite3.connect(self.source) as db:
            db.executescript(LEDGER_SCHEMA.read_text())
            db.executescript("""
                INSERT INTO sessions VALUES ('base',1,'2025','map_v1','[]',0,'{}');
                INSERT INTO sessions VALUES ('later',2,'2026','map_v1','[]',0,'{}');
                INSERT INTO entities VALUES ('a','car','movable','replaced','[100,0,0]',1,2,'A','object');
                INSERT INTO entity_observations VALUES
                  ('x','a','base',NULL,NULL,NULL,NULL,NULL,'[0,0,5]','seen','live','{}');
                INSERT INTO entity_observations VALUES
                  ('y','a','later',NULL,NULL,NULL,NULL,NULL,'[100,0,0]','state','replaced','{}');
            """)
        db.close()
        self.con = init_phase1_only_db(self.source, self.root / "out.sqlite3", "query", "2027")
        self.addCleanup(self.con.close)
        self.worker = AsyncSlowWorker(self.con, threading.Lock(), "query", self.root, enable_vlm=False)
        (self.root / "pose").mkdir()
        np.savetxt(self.root / "pose/poses.txt", np.eye(4))
        self.updater = OnlineMemoryUpdater(
            self.con,
            "query",
            self.root,
            self.root,
            np.array([[200.0, 0, 200], [0.0, 200.0, 200], [0.0, 0.0, 1.0]]),
            400,
            400,
            self.worker,
        )

    def test_first_session_isolation(self):
        self.assertEqual(
            tuple(self.con.execute("SELECT position_m,status,last_seen_seq FROM entities").fetchone()),
            ("[0,0,5]", "live", 1),
        )
        self.assertEqual(self.con.execute("SELECT count(*) FROM entity_observations").fetchone()[0], 1)
        with self.assertRaises(ValueError):
            init_phase1_only_db(self.source, self.source, "query", "2027")

    def test_batch_one_to_one_and_height(self):
        a, b = track(1, "car", [1.0, 0.0, 5.0]), track(2, "car", [0.3, 0.0, 5.0])
        self.updater.assign_tracks([a, b])
        self.assertEqual(self.updater.update_from_track(a, 8)["action"], "ambiguous")
        self.assertEqual(self.updater.update_from_track(b, 8)["action"], "continued")
        self.assertEqual(self.updater._match_entity(track(3, "car", [0.0, 0.0, 10.0]))[0], None)
        self.assertEqual(self.updater._match_entity(track(4, "car", [99.0, 0.0, 5.0]))[0], None)
        self.assertFalse(self.worker.all_candidates)

    def test_post_requires_two_stripes_and_gap(self):
        img = np.full((120, 24, 3), 200, np.uint8)
        box = [0, 0, 24, 120]
        img[15:35] = (0, 0, 180)
        self.assertFalse(red_white_post(img, box))
        img[65:85] = (0, 0, 180)
        self.assertTrue(red_white_post(img, box))
        img[35:65] = (10, 10, 10)
        self.assertFalse(red_white_post(img, box))

    def test_low_saturation_change(self):
        a = np.full((80, 80, 3), 20, np.uint8)
        b = np.full_like(a, 230)
        box = [0, 0, 80, 80]
        self.assertGreater(vehicle_appearance_distance(a, box, b, box), 0.4)
        self.assertEqual(vehicle_appearance_distance(a, box, a, box), 0.0)

    def test_free_space_two_views_and_late_sighting(self):
        pose = np.eye(4)
        depth = np.full((400, 400), 5.0, np.float32)
        for i, x in enumerate([0.0, 1.0, -1.0]):
            pose[0, 3] = x
            self.assertFalse(self.updater.active_frustum_check(i, pose, depth, []))
        depth.fill(7.0)
        self.assertFalse(self.updater.active_frustum_check(4, pose, depth, []))
        pose[0, 3] = 0.0
        self.assertEqual(len(self.updater.active_frustum_check(5, pose, depth, [])), 1)
        self.assertFalse(self.worker.all_candidates)
        self.updater.update_from_track(track(1, "car", [0, 0, 5]), 8)
        self.updater.finalize_departures()
        self.assertFalse(self.worker.all_candidates)

    def test_strict_vlm_boolean(self):
        v = {
            "confidence": "high",
            "same_place": True,
            "box_is_target": True,
            "history_visible": True,
            "history_has_target": False,
        }
        self.assertTrue(self.worker._is_confirmed("appeared", v))
        v["history_visible"] = "false"
        self.assertFalse(self.worker._is_confirmed("appeared", v))

    def test_replacement_atomic_graph_and_observations(self):
        cand = {
            "entity_id": "a",
            "change_type": "replaced",
            "track_id": 1,
            "position_m": [0.0, 0.0, 5.0],
            "history_views": [],
            "class_name": "car",
            "mobility": "movable",
            "first_frame": 0,
            "detected_frame": 8,
            "query_rgb_path": "rgb.png",
            "best_box": [1, 2, 3, 4],
        }
        new_id = self.worker._commit_confirmed(cand, {"desc_zh": "新车"}, None)
        self.assertEqual(
            tuple(self.con.execute("SELECT status,last_seen_seq FROM entities WHERE entity_id='a'").fetchone()),
            ("replaced", 1),
        )
        self.assertEqual(
            tuple(self.con.execute("SELECT src_id,dst_id,edge_type FROM graph_edges").fetchone()),
            ("a", new_id, "REPLACED_BY"),
        )
        obs = self.con.execute(
            "SELECT entity_id,observation_kind FROM entity_observations WHERE session_id='query'"
        )
        self.assertEqual(dict(obs.fetchall()), {"a": "state", new_id: "seen"})
        self.assertFalse(self.con.execute("PRAGMA foreign_key_check").fetchall())

    def test_ledger_rollback_keeps_old_vehicle_if_bad_new_observation(self):
        cand = {
            "entity_id": "a",
            "change_type": "replaced",
            "track_id": 3,
            "position_m": [0.0, 0.0, 5.0],
            "history_views": [],
            "class_name": "car",
            "mobility": "unknown",
            "first_frame": 0,
            "detected_frame": 8,
            "query_rgb_path": "rgb.png",
            "best_box": [1, 2, 3, 4],
        }
        with self.assertRaises(sqlite3.IntegrityError):
            self.worker._commit_confirmed(cand, {"desc_zh": "新车"}, None)
        self.assertEqual(self.con.execute("SELECT status FROM entities WHERE entity_id='a'").fetchone()[0], "live")
        self.assertEqual(
            self.con.execute("SELECT count(*) FROM entity_observations WHERE session_id='query'").fetchone()[0], 0
        )

    def test_audit_group_disambiguation_and_nearest_observation(self):
        old = {"group:object": "object", "group:members": "group"}
        positions = {"group:object": [[100, 100], [0, 0]]}
        tracks = [
            {"track_id": 1, "matched_entity_id": "group:object", "position_m": [1, 0, 10]},
            {"track_id": 2, "matched_entity_id": "group:object", "position_m": [3, 4, 0]},
            {"track_id": 3, "matched_entity_id": "group:members", "position_m": [0, 0, 0]},
        ]
        audit = audit_tracks(tracks, old, positions, 2.8)
        self.assertEqual(audit["group_links"], 1)
        self.assertEqual(audit["historical_object_links"], 2)
        self.assertEqual(audit["extra_object_links"], 1)
        self.assertEqual(audit["reviewed_near_objects"], 1)
        self.assertEqual(audit["far_link_details"][0]["track_id"], 2)
        self.assertEqual(audit["far_link_details"][0]["distance_m"], 5)
        # A state transition alone is not a positive sighting.
        self.assertFalse(reference_objects(self.source, "later")[1])

    def test_departure_commits_state_and_keeps_old_last_seen(self):
        cand = {
            "entity_id": "a",
            "change_type": "departed",
            "position_m": [0.0, 0.0, 5.0],
            "history_views": [],
            "class_name": "car",
            "first_frame": 0,
            "detected_frame": 8,
        }
        self.assertIsNone(self.worker._commit_confirmed(cand, {"summary_zh": "离开"}, None))
        self.assertEqual(
            tuple(self.con.execute("SELECT status,last_seen_seq FROM entities WHERE entity_id='a'").fetchone()),
            ("departed", 1),
        )
        self.assertEqual(
            tuple(
                self.con.execute(
                    "SELECT entity_id,status_after FROM entity_observations WHERE session_id='query'"
                ).fetchone()
            ),
            ("a", "departed"),
        )

    def test_high_confidence_same_vehicle_writes_seen(self):
        cand = {
            "entity_id": "a",
            "track_id": 8,
            "position_m": [0.0, 0.0, 5.0],
            "query_rgb_path": "test.png",
            "best_box": [1, 2, 3, 4],
            "first_frame": 0,
            "detected_frame": 8,
        }
        self.worker._record_same_vehicle(cand, {"same_object": True})
        self.assertEqual(
            tuple(self.con.execute("SELECT status,last_seen_seq FROM entities WHERE entity_id='a'").fetchone()),
            ("live", 2),
        )
        self.assertEqual(
            tuple(
                self.con.execute(
                    "SELECT entity_id,observation_kind FROM entity_observations WHERE session_id='query'"
                ).fetchone()
            ),
            ("a", "seen"),
        )

    def test_fixed_appearance_keeps_mobility(self):
        cand = {
            "change_type": "appeared",
            "track_id": 2,
            "position_m": [1, 2, 3],
            "history_views": [],
            "class_name": "fire_cabinet",
            "mobility": "immovable",
            "first_frame": 1,
            "detected_frame": 3,
            "query_rgb_path": "rgb.png",
            "best_box": [1, 2, 3, 4],
        }
        eid = self.worker._commit_confirmed(cand, {"desc_zh": "箱"}, None)
        self.assertEqual(
            self.con.execute("SELECT mobility FROM entities WHERE entity_id=?", (eid,)).fetchone()[0], "immovable"
        )


if __name__ == "__main__":
    unittest.main()
