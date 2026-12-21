"""Offline-only checks. Never load a model or contact a VLM endpoint."""

import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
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

    def test_segment_assignment_waits_for_competitors_and_excludes_prior_slots(self):
        self.seed_signs({"left": -1, "mid": 0, "right": 1}, group="entry")
        left = sign_track(1, -1, [149, 177, 171, 223])
        mid = sign_track(2, 0, [189, 177, 211, 223])
        for row in (left, mid):
            self.updater.update_from_track(row, 8, defer_groups=True)
        finish = self.updater.finalize_group_matching
        self.assertEqual(finish([1], current_frame=36), 0)
        left.last_frame = 37
        self.assertEqual(finish([2], current_frame=38), 0)
        self.assertEqual(finish([1], current_frame=70), 2)
        self.assertEqual((left.matched_entity_id, mid.matched_entity_id), ("left", "mid"))
        self.assertEqual(finish([1, 2], current_frame=80), 0)
        # A second pass is closer to the occupied middle slot. The right
        # slot is within the assignment tolerance, but is a different sign.
        again = sign_track(3, 0.4, [194, 177, 216, 223])
        self.updater.update_from_track(again, 100, defer_groups=True)
        self.assertEqual(finish([3], current_frame=130), 1)
        self.assertIsNone(again.matched_entity_id)
        self.assertFalse(self.worker.all_candidates)
        self.assertEqual(finish(), 0)
        self.assertEqual(self.updater.seen_entities, {"left", "mid"})
        self.assertEqual(self.updater.obs_counter, 2)

    def test_one_finished_site_does_not_consume_another_pending_site(self):
        self.seed_signs({"left": -1, "right": 1}, group="entry")
        self.seed_signs({"a1": 19, "a2": 21}, group="exit")
        near = sign_track(1, -1, [149, 177, 171, 223])
        far = sign_track(2, 19, [149, 177, 171, 223])
        for row in (near, far):
            self.updater.update_from_track(row, 8, defer_groups=True)
        self.assertEqual(self.updater.finalize_group_matching([1], current_frame=40), 1)
        self.assertEqual(near.matched_entity_id, "left")
        self.assertIsNone(far.matched_entity_id)
        self.assertEqual(set(self.updater.held_group_tracks), {2})
        self.assertEqual(self.updater.finalize_group_matching(), 1)
        self.assertEqual(far.matched_entity_id, "a1")
        self.assertEqual(self.updater.obs_counter, 2)

    def test_provisional_groups_refresh_overviews_without_appending_partial_evidence(self):
        self.seed_signs({"left": -1, "mid": 0, "right": 1})
        rows = [
            sign_track(1, -1, [149, 177, 171, 223]), sign_track(2, 0, [189, 177, 211, 223]),
            sign_track(3, 1, [229, 177, 251, 223]), sign_track(4, 0, [145, 175, 256, 225]),
        ]
        for row, eid in zip(rows, ["left", "mid", "right"]):
            row.matched_entity_id = eid
        preview, = self.updater.record_groups(rows, provisional=True)
        self.assertEqual(preview["overview_track_id"], 4)
        self.assertTrue(self.updater.group_metadata(4)["group_observation"])
        self.assertEqual(self.updater.record_groups(rows[:2], provisional=True), [])
        self.assertEqual(self.updater.group_metadata(1), {})
        self.assertEqual(self.updater.group_metadata(4), {})
        self.assertEqual(self.con.execute("SELECT count(*) FROM entities WHERE entity_kind='group'").fetchone()[0], 0)
        self.assertEqual(self.updater.record_groups(rows), [preview])
        self.assertEqual(self.updater.record_groups(rows), [preview])
        self.assertEqual(self.con.execute(
            "SELECT count(*) FROM entity_observations WHERE session_id='query'"
        ).fetchone()[0], 1)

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

    def observe_empty_slot(self):
        self.updater.entities["a"].update(ref_frame_path="base.png", ref_box=[20, 30, 120, 150])
        pose = np.eye(4)
        depth = np.full((400, 400), 7.0, np.float32)
        self.assertFalse(self.updater.active_frustum_check(1, pose, depth, []))
        self.assertFalse(self.updater.active_frustum_check(3, pose, depth, []))
        self.assertEqual(self.updater.finalize_departures(current_frame=40, cam_xy=(20, 0)), 0)
        pose[0, 3] = 1.0
        self.assertEqual(len(self.updater.active_frustum_check(5, pose, depth, [])), 1)

    def test_local_departure_needs_clear_site_and_is_not_requeued_at_end(self):
        self.observe_empty_slot()
        finish = self.updater.finalize_departures
        self.assertEqual(finish(current_frame=10, cam_xy=(20, 0)), 0)
        self.assertEqual(finish(current_frame=40, cam_xy=(12, 0)), 0)
        pending = [track(2, "car", [0.2, 0, 5])]
        self.assertEqual(finish(current_frame=40, cam_xy=(20, 0), pending_tracks=pending), 0)
        self.assertEqual(finish(current_frame=50, cam_xy=(20, 0)), 1)
        self.assertEqual(finish(current_frame=60, cam_xy=(24, 0)), 0)
        self.assertEqual(finish(), 0)
        candidate, = self.worker.all_candidates
        self.assertEqual(candidate["review_stage"], "local")
        self.assertEqual(candidate["submitted_frame"], 50)
        self.assertEqual(candidate["detected_frame"], 5)
        self.assertNotIn("review_stage", self.updater.departure_candidates[0])

    def test_occupied_cone_blocks_spurious_departure_of_a_second_identity(self):
        self.con.execute("UPDATE entities SET class_name='traffic_cone' WHERE entity_id='a'")
        self.updater._load_baseline_entities()
        self.updater.require_current_layout = True
        self.observe_empty_slot()
        tr = track(3, "traffic_cone", [.42, 0, 5.13])
        tr.subtype = "striped_cone"
        tr.matched_entity_id = "different-id"
        self.assertEqual(self.updater.finalize_departures(settled_tracks=[tr]), 0)
        self.assertEqual(self.updater.contested_departures[0]["reason"], "occupied_cone_footprint")
        self.assertEqual(tr.matched_entity_id, "different-id")
        self.assertFalse(self.worker.all_candidates)

    def test_unassigned_cone_contests_departure_without_claiming_slot(self):
        self.con.execute("UPDATE entities SET class_name='traffic_cone' WHERE entity_id='a'")
        self.updater._load_baseline_entities()
        self.observe_empty_slot()
        self.con.execute(
            "INSERT INTO entities VALUES ('b','traffic_cone','movable','live','[2.08,0,5]',1,1,'B','object')"
        )
        self.updater._load_baseline_entities()
        self.updater.entities["a"].update(ref_frame_path="base.png", ref_box=[20, 30, 120, 150])
        owner = track(145, "traffic_cone", [2.08, 0, 5])
        other = track(116, "traffic_cone", [1.277, 0, 5.141])
        self.assertEqual(self.updater.update_from_track(owner, 20)["entity_id"], "b")
        self.assertEqual(self.updater.update_from_track(other, 22)["action"], "ambiguous")
        finish = self.updater.finalize_departures
        self.assertEqual(finish(current_frame=50, cam_xy=(20, 0), settled_tracks=[owner, other]), 0)
        self.assertEqual(finish(settled_tracks=[owner, other]), 0)
        conflict, = self.updater.contested_departures
        self.assertEqual((conflict["entity_id"], conflict["track_id"]), ("a", 116))
        self.assertEqual((conflict["distance_m"], conflict["height_delta_m"]), (1.277, 0.141))
        self.assertFalse(conflict["submitted"])
        self.assertEqual(self.updater.seen_entities, {"b"})
        self.assertIsNone(other.matched_entity_id)
        self.assertFalse(self.worker.all_candidates)

    def test_departure_checks_each_unassigned_track_once_and_respects_height(self):
        self.observe_empty_slot()
        far_above = track(13, "car", [0, 0, 7])
        different = track(14, "sign", [0, 0, 5])
        with patch.object(self.updater, "_matches", wraps=self.updater._matches) as matches:
            for i in range(3):
                self.updater.finalize_departures(current_frame=50 + i, cam_xy=(20, 0),
                                                 settled_tracks=[far_above, different])
            self.assertEqual(matches.call_count, 2)
        self.assertFalse(self.updater.contested_departures)
        self.assertEqual(len(self.worker.all_candidates), 1)

    def test_last_window_conflict_blocks_an_unsent_departure(self):
        self.observe_empty_slot()
        possible = track(6, "car", [1, 0, 5])
        self.assertEqual(self.updater.finalize_departures(settled_tracks=[possible]), 0)
        self.assertEqual(self.updater.contested_departures[0]["track_id"], 6)
        self.assertFalse(self.worker.all_candidates)
        self.assertFalse(self.updater.seen_entities)

    def mock_departure_review(self):
        self.observe_empty_slot()
        self.assertEqual(self.updater.finalize_departures(current_frame=50, cam_xy=(20, 0)), 1)
        self.worker.enable_vlm = True
        self.enterContext(patch("slow_worker.make_comparison_image", return_value=self.root / "fake.jpg"))
        return self.enterContext(patch("slow_worker.call_qwen_vlm", return_value={
            "confidence": "high", "same_place": True, "position_clear": True, "object_gone": True,
            "history_is_target": True,
        }))

    def test_unverified_history_cannot_become_a_departure(self):
        verdict = {"confidence": "high", "same_place": True, "position_clear": True, "object_gone": True}
        self.assertFalse(self.worker._is_confirmed("departed", verdict))
        for value in ("true", 1, False, None):
            self.assertFalse(self.worker._is_confirmed("departed", {**verdict, "history_is_target": value}))

    def test_false_historical_cone_cannot_be_removed_even_with_clear_current_views(self):
        self.updater.entities["a"].update(class_name="traffic_cone", subtype="striped_cone")
        self.observe_empty_slot()
        path = self.root / "history.png"
        # A narrow bright pattern on foliage, without a dark rubber cone body.
        img = np.full((180, 160, 3), 104, dtype=np.uint8)
        for y in (65, 86, 107):
            img[y:y+9, 63:77] = [65, 202, 208]
        self.assertTrue(cv2.imwrite(str(path), img))
        self.updater._held_departures["a"]["history_views"][0]["rgb_path"] = str(path)
        self.assertEqual(self.updater.finalize_departures(current_frame=50, cam_xy=(20, 0)), 1)
        self.worker.enable_vlm = True
        with patch("slow_worker.call_qwen_vlm") as review:
            self.worker._stop.set()
            self.worker._run()
            self.worker.stop_and_drain()
            review.assert_not_called()
        rejected, = self.worker.rejected_candidates
        self.assertEqual(rejected["verdict"]["reason"], "unverified_historical_cone")
        self.assertFalse(self.worker.confirmed_alerts)
        self.assertEqual(self.con.execute("SELECT count(*) FROM events").fetchone()[0], 0)

    def test_early_departure_confirmation_is_durable_only_after_drain(self):
        self.mock_departure_review()
        # Synchronously finish inference before the end of input.
        self.worker._stop.set()
        self.worker._run()
        pending, = self.worker.provisional_departures()
        self.assertTrue(pending["provisional"])
        self.assertEqual(pending["review_stage"], "local")
        self.assertGreaterEqual(pending["total_alert_latency_s"], 4.9)
        self.assertEqual(self.con.execute("SELECT count(*) FROM events").fetchone()[0], 0)
        self.assertEqual(self.con.execute("SELECT status FROM entities").fetchone()[0], "live")
        self.worker.stop_and_drain()
        self.worker.stop_and_drain()
        self.assertFalse(self.worker.provisional_departures())
        self.assertNotIn("provisional", self.worker.confirmed_alerts[0])
        self.assertEqual(self.con.execute("SELECT status FROM entities").fetchone()[0], "departed")
        self.assertEqual(self.con.execute("SELECT count(*) FROM events").fetchone()[0], 1)
        details = json.loads(self.con.execute("SELECT details_json FROM events").fetchone()[0])
        self.assertEqual(details["review_stage"], "local")
        self.assertEqual(details["submitted_frame"], 50)

    def test_rejected_local_probe_is_not_promoted_or_replayed_on_drain(self):
        review = self.mock_departure_review()
        review.return_value["object_gone"] = False
        self.worker.start()
        self.updater.finalize_departures()
        self.worker.stop_and_drain(timeout_s=5)
        review.assert_called_once()
        self.assertFalse(self.worker.provisional_departures())
        self.assertFalse(self.worker.confirmed_alerts)
        self.assertEqual(len(self.worker.rejected_candidates), 1)
        self.assertEqual(self.con.execute("SELECT count(*) FROM events").fetchone()[0], 0)
        self.assertEqual(self.con.execute("SELECT status FROM entities").fetchone()[0], "live")

    def assert_last_window_conflict(self, completed):
        self.mock_departure_review()
        self.worker._stop.set()
        if completed:
            self.worker._run()
            self.assertTrue(self.worker.provisional_departures())
        possible = track(116, "car", [1.2, 0, 5])
        self.updater.finalize_departures(settled_tracks=[possible])
        if not completed:
            self.worker._run()
        self.worker.stop_and_drain()
        self.assertFalse(self.worker.confirmed_alerts)
        rejected, = self.worker.rejected_candidates
        self.assertEqual(rejected["conflict"], "contested_slot")
        self.assertEqual(rejected["contested"], self.updater.contested_departures[0])
        self.assertTrue(rejected["contested"]["submitted"])
        self.assertFalse(self.updater.seen_entities)
        self.assertEqual(self.con.execute("SELECT count(*) FROM events").fetchone()[0], 0)
        self.assertEqual(self.con.execute("SELECT status FROM entities").fetchone()[0], "live")

    def test_last_window_conflict_cancels_queued_departure(self):
        self.assert_last_window_conflict(completed=False)

    def test_last_window_conflict_withdraws_confirmed_departure(self):
        self.assert_last_window_conflict(completed=True)

    def assert_revisited(self):
        self.assertFalse(self.worker.provisional_departures())
        self.assertFalse(self.worker.confirmed_alerts)
        rejected, = self.worker.rejected_candidates
        self.assertEqual(rejected["conflict"], "entity_reobserved")
        self.assertEqual(rejected["reobserved_frame"], 78)
        self.assertEqual(self.con.execute("SELECT count(*) FROM events").fetchone()[0], 0)
        self.assertEqual(tuple(self.con.execute("SELECT status,last_seen_seq FROM entities").fetchone()), ("live", 2))
        obs = self.con.execute("SELECT observation_kind FROM entity_observations WHERE session_id='query'")
        self.assertEqual([r[0] for r in obs], ["seen"])

    def test_revisit_withdraws_already_confirmed_local_departure(self):
        self.mock_departure_review()
        self.worker._stop.set()
        self.worker._run()
        self.assertEqual(len(self.worker.confirmed_alerts), 1)
        self.updater.update_from_track(track(3, "car", [0, 0, 5]), 78)
        self.worker.stop_and_drain()
        self.assert_revisited()

    def test_revisit_wins_over_inflight_departure_review(self):
        review = self.mock_departure_review()
        started, resume = threading.Event(), threading.Event()

        def paused_review(*args):
            started.set()
            resume.wait(timeout=5)
            return review.return_value

        review.side_effect = paused_review
        self.worker.start()
        try:
            self.assertTrue(started.wait(timeout=2))
            with self.worker.db_lock:
                self.updater.update_from_track(track(3, "car", [0, 0, 5]), 78)
        finally:
            resume.set()
            self.worker.stop_and_drain(timeout_s=5)
        self.assert_revisited()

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
