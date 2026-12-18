"""Offline-only checks. Never load a model or contact a VLM endpoint."""

import json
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
    init_memory_db,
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


def sign_track(tid, x, box):
    row = track(tid, "temporary_sign", [x, 0, 5])
    row.best_box = box
    row.observations = [{"frame_idx": f, "box": box, "class_name": "temporary_sign",
                         "depth_m": 5.0, "conf": .9, "position_m": [x, 0, 5]}
                        for f in (3, 4, 5)]
    return row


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

    def test_facade_overlap_must_match_orientation_and_offset(self):
        wall=track(101,"building",[0.,0.,0.])
        wall.facade_geometry={"axis":[1.,0.],"extent_m":12}
        prior=dict(class_name="building",entity_kind="object",pos=np.array([4.,.2,0.]),
                   facade_geometry=dict(wall.facade_geometry))
        self.updater.entities["wall"]=prior
        self.assertEqual(self.updater._matches(wall)[0][1],"wall")
        prior["pos"]=np.array([0.,1.7,0.])
        self.assertFalse(self.updater._matches(wall))
        prior["pos"]=np.array([0.,.1,0.])
        prior["facade_geometry"]["axis"]=[0.,1.]
        self.assertFalse(self.updater._matches(wall))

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

    def test_reviewed_furniture_reserves_chair_and_records_table_without_change(self):
        self.con.execute(
            "INSERT INTO entities VALUES ('chair','furniture','movable','live','[0,0,5]',1,1,'办公椅','object')"
        )
        self.updater._load_baseline_entities()
        chair = track(1, "furniture", [0.15, 0, 5])
        table = track(2, "furniture", [0.55, 0, 5])
        rows = [
            ({"instance_type": kind, "instance_views": [{"frame_idx": 4}, {"frame_idx": 7}],
              "furniture_review": {"entity_id": kind, "name": name, "link_kind": action}}, row)
            for kind, name, action, row in (
                ("chair", "办公椅", "continued", chair),
                ("table", "折叠桌", "coverage_completion", table),
            )
        ]

        table.mobility = "invalid"
        with self.assertRaises(sqlite3.IntegrityError):
            self.updater.record_reviewed_furniture(rows)
        self.assertEqual(self.updater.obs_counter, 0)
        self.assertFalse(self.updater.seen_entities)
        self.assertEqual(self.con.execute(
            "SELECT count(*) FROM entity_observations WHERE session_id='query'"
        ).fetchone()[0], 0)

        table.mobility = "movable"
        associations = self.updater.record_reviewed_furniture(rows)
        self.assertEqual([r["action"] for r in associations.values()], ["continued", "coverage_completion"])
        self.assertEqual([row.matched_entity_id for row in (chair, table)], ["chair", "table"])
        duplicate = track(3, "furniture", [0.16, 0, 5])
        self.updater.assign_tracks([duplicate], exclude_seen=True)
        self.assertEqual(self.updater.update_from_track(duplicate, 8)["action"], "ambiguous")
        self.assertFalse(self.worker.all_candidates)
        self.assertEqual(self.con.execute("SELECT count(*) FROM events").fetchone()[0], 0)
        observations = self.con.execute(
            """SELECT entity_id, bbox_2d, position_m, observation_kind, evidence_json
               FROM entity_observations WHERE session_id='query' ORDER BY entity_id"""
        ).fetchall()
        self.assertEqual([tuple(row)[:4] for row in observations], [
            ("chair", "[20, 30, 120, 150]", "[0.15, 0.0, 5.0]", "seen"),
            ("table", "[20, 30, 120, 150]", "[0.55, 0.0, 5.0]", "seen"),
        ])
        self.assertEqual(json.loads(observations[0]["evidence_json"])["frames_sampled"], [4, 7])
        self.assertEqual(json.loads(observations[1]["evidence_json"])["instance_type"], "table")

    def seed_signs(self, positions, group=None):
        for eid, x in positions.items():
            self.con.execute("INSERT INTO entities VALUES (?, 'temporary_sign','movable','live',?,1,1,?,'object')",
                             (eid, f"[{x},0,5]", eid))
        if group:
            self.con.execute("INSERT INTO entities VALUES (?, 'temporary_sign','movable','live','[0,0,5]',1,1,?,'group')",
                             (group, "入口组"))
            self.con.executemany("INSERT INTO graph_edges VALUES (?,?,'IN_GROUP','base',1)",
                                 [(eid, group) for eid in positions])
        self.updater = OnlineMemoryUpdater(self.con, "query", self.root, self.root, self.updater.k, 400, 400, self.worker)
        self.updater.query_poses.update(dict.fromkeys((3, 4, 5), np.eye(4)))

    def test_group_overview_keeps_independent_member_ids_and_records_once(self):
        self.seed_signs({"near": -1, "mid": 0, "far": 1}, group="entry")
        rows = [sign_track(1, -1, [149, 177, 171, 223]), sign_track(2, 0, [189, 177, 211, 223]),
                sign_track(3, 1, [229, 177, 251, 223]), sign_track(4, .02, [145, 175, 256, 225])]
        # The online path defers until the additional views can be considered.
        for row in rows:
            result = self.updater.update_from_track(row, row.best_frame, defer_groups=True)
            self.assertEqual(result["action"], "group_pending")
        self.updater.finalize_group_matching()
        self.assertEqual([t.matched_entity_id for t in rows], ["near", "mid", "far", None])
        group, = self.updater.record_groups(rows)
        self.assertEqual(group["overview_track_id"], 4)
        self.assertEqual(group["observed_member_ids"], ["far", "mid", "near"])
        self.assertEqual(set(group["member_track_ids"]), {1, 2, 3})
        self.assertEqual(self.updater.group_metadata(4)["group_observation"]["supported_frames"], [3, 4, 5])
        self.assertEqual(self.updater.group_metadata(2), {"group_entity_id": "entry"})
        self.assertEqual(self.updater.record_groups(rows), [group])
        observed = self.con.execute("SELECT entity_id FROM entity_observations WHERE session_id='query' ORDER BY entity_id")
        self.assertEqual([r[0] for r in observed], ["entry", "far", "mid", "near"])
        members = self.con.execute("SELECT src_id FROM graph_edges WHERE dst_id='entry' AND session_id='query' ORDER BY src_id")
        self.assertEqual([r[0] for r in members], ["far", "mid", "near"])
        self.assertFalse(self.worker.all_candidates)

    def test_compact_group_needs_independent_frames_and_complete_linkage(self):
        self.seed_signs({"a1": 0, "b1": 1, "e1": 2, "c1": 5, "d1": 8})
        rows = [sign_track(t, x, box) for t, x, box in [
            (1, 0, [189, 177, 211, 223]), (2, 1, [229, 177, 251, 223]),
            (3, 5, [350, 177, 371, 223]), (4, 8, [348, 177, 377, 223]),
            (5, .52, [175, 174, 297, 225]), (6, 2, [269, 177, 291, 223]),
        ]]
        self.updater.assign_tracks(rows)
        for row in rows:
            self.updater.update_from_track(row, row.last_frame)
        group, = self.updater.record_groups(rows)
        self.assertEqual(group["observed_member_ids"], ["a1", "b1", "e1"])
        self.assertEqual(group["overview_track_id"], 5)
        self.assertEqual(group["overview_box"], [175, 174, 297, 225])
        self.assertEqual(self.updater.group_metadata(5)["group_observation"]["covered_member_ids"], ["a1", "b1", "e1"])
        self.assertEqual(self.updater.group_metadata(3), {})
        self.assertEqual(self.updater.group_metadata(4), {})

    def test_overview_alone_does_not_count_a_missing_member(self):
        self.seed_signs({"near": -1, "mid": 0, "far": 1}, group="entry")
        row = sign_track(4, .02, [145, 175, 256, 225])
        self.updater.assign_tracks([row])
        action = self.updater.update_from_track(row, row.last_frame)
        self.assertEqual(action["action"], "group_observation")
        group, = self.updater.record_groups([row])
        self.assertEqual(group["observed_member_ids"], [])
        self.assertEqual(group["pending_member_ids"], ["far", "mid", "near"])
        self.assertIsNone(row.matched_entity_id)
        self.assertEqual(self.con.execute("SELECT count(*) FROM graph_edges WHERE session_id='query'").fetchone()[0], 0)
        self.assertFalse(self.worker.all_candidates)

    def test_new_group_can_be_reused_from_the_previous_replay(self):
        self.seed_signs({"near": -1, "mid": 0, "far": 1})
        members = [sign_track(1, -1, [149, 177, 171, 223]), sign_track(2, 1, [229, 177, 251, 223]),
                   sign_track(5, 0, [189, 177, 211, 223])]
        self.updater.assign_tracks(members)
        for row in members:
            self.updater.update_from_track(row, row.last_frame)
        group, = self.updater.record_groups(members)
        gid = group["group_entity_id"]
        # A later state or location in a mutable projection may not leak
        # backwards into a comparison anchored at sequence 2.
        self.con.execute("INSERT INTO sessions VALUES ('future',3,'2030','map_v1','[]',0,'{}')")
        self.con.execute("UPDATE entities SET status='archived',position_m='[100,0,5]' WHERE entity_id=?", (gid,))
        self.con.execute("""INSERT INTO entity_observations
                         VALUES ('future_group',?,'future',NULL,NULL,NULL,NULL,NULL,'[100,0,5]','state','archived','{}')""",
                         (gid,))
        self.con.commit()
        seeded = init_memory_db(self.root / "out.sqlite3", self.root / "next.sqlite3", "next", "2029", prior_seq=2)
        self.addCleanup(seeded.close)
        newer = OnlineMemoryUpdater(seeded, "next", self.root, self.root, self.updater.k, 400, 400)
        self.assertEqual(newer.groups[gid], ["far", "mid", "near"])
        self.assertEqual(newer.session_seq, 3)
        self.assertEqual(tuple(seeded.execute("SELECT status,last_seen_seq,position_m FROM entities WHERE entity_id=?",
                                               (gid,)).fetchone()), ("live", 2, "[0.0, 0.0, 5.0]"))
        self.assertFalse(seeded.execute("SELECT 1 FROM sessions WHERE session_id='future'").fetchone())
        newer.query_poses.update(self.updater.query_poses)
        next_members = [sign_track(3, -1, [149, 177, 171, 223]), sign_track(4, 1, [229, 177, 251, 223]),
                        sign_track(6, 0, [189, 177, 211, 223])]
        newer.assign_tracks(next_members)
        for row in next_members:
            newer.update_from_track(row, row.last_frame)
        updated, = newer.record_groups(next_members)
        self.assertEqual(updated["group_entity_id"], gid)
        self.assertEqual(updated["observed_member_ids"], ["far", "mid", "near"])
        self.assertFalse(seeded.execute("PRAGMA foreign_key_check").fetchall())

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
