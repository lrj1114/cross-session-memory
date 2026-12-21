"""Causal writes from local perception to a real SQLite ledger, without a GPU."""

import json
import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from activity.common import normalized_event
from area_events import save_area_events
from evaluate_realtime import evaluate_incremental
from incremental_map import IncrementalMap
from local_window_settler import LocalWindowSettler, track_to_dict
from online_updater import LEDGER_SCHEMA, OnlineMemoryUpdater
from perception_tracker import OnlineTrack
from slow_worker import AsyncSlowWorker


def observe(track, frame):
    track.add_obs(frame, np.array([0, 0, 5]), np.ones(3), [140, 160, 200, 195], 0.86, 5, False, "park")


def make_track(tid):
    tr = OnlineTrack(tid, "bench", "immovable", 0, 0)
    for f in range(4):
        observe(tr, f)
    return tr


class IncrementalTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.db = self.root / "memory.sqlite3"
        db = sqlite3.connect(self.db)
        db.row_factory = sqlite3.Row
        self.addCleanup(db.close)
        db.executescript(LEDGER_SCHEMA.read_text())
        db.executescript("""
            INSERT INTO sessions VALUES ('old',1,'2025','map_v1','[]',0,'{}');
            INSERT INTO sessions VALUES ('new',2,'2026','map_v1','[]',0,'{}');
            INSERT INTO entities VALUES ('bench','bench','immovable','live','[0,0,5]',1,1,'长椅','object');
            INSERT INTO entity_observations VALUES
                ('old:1','bench','old',NULL,NULL,NULL,NULL,NULL,'[0,0,5]','seen','live','{}');
        """)
        (self.root / "pose").mkdir()
        np.savetxt(self.root / "pose/poses.txt", np.eye(4))
        self.slow = AsyncSlowWorker(db, threading.Lock(), "new", self.root, enable_vlm=False)
        self.updater = OnlineMemoryUpdater(db, "new", self.root, self.root, np.eye(3), 400, 400, self.slow)
        self.live = IncrementalMap(self.updater, self.slow, self.root, 0, 100)
        self.reader = sqlite3.connect(self.db.as_uri() + "?mode=ro", uri=True)
        self.addCleanup(self.reader.close)

    def test_revisit_replaces_representative_and_same_frame_box_together(self):
        self.updater.require_current_layout = True
        a, b = make_track(1), make_track(2)
        old, new = track_to_dict(a), track_to_dict(b)
        old["evidence_quality"] = {"score": 0.7}
        new["evidence_quality"] = {"score": 1.0}
        new["best_box"] = [145, 165, 196, 190]
        for view in new["observations"]:
            if view["frame_idx"] == new["best_frame"]:
                view["box"] = new["best_box"]
                view["conf"] = .95
        self.live.tracks[1] = a
        self.live.rows[1] = old
        self.assertTrue(self.live._fold_revisit(new))
        self.assertEqual(old["best_box"], new["best_box"])
        self.assertEqual(a.observations[a.frames.index(a.best_frame)]["box"], a.best_box)
        self.assertEqual(len(a.frames), 4)
        self.assertAlmostEqual(a.max_conf, .95)
        self.assertTrue(self.live._fold_revisit(track_to_dict(make_track(3))))
        self.assertEqual(a.observations[a.frames.index(a.best_frame)]["box"], new["best_box"])

    def test_area_events_are_published_separately_from_activity(self):
        self.live.area_events = [{
            "event_id": "new_area:new:000006", "session_id": "new", "event_type": "new_area",
            "metadata": {"area_id": "area:new", "status": "confirmed", "map_revision": "v2",
                         "frame_start": 4, "frame_end": 7, "confirmed_at_frame": 10, "frame_idx": 6},
            "event_time_s": 2.5, "position_m": [1, 0, 0], "summary_zh": "发现新区域",
            "evidence_paths": ["frame.jpg"], "human_review": "pending",
        }]
        save_area_events(self.updater.con, "new", self.live.area_events)
        self.live.publish(10, [], "finished")
        state = json.loads((self.root / "live_map.json").read_text())
        self.assertEqual(state["area_events"], self.live.area_events)
        self.assertEqual(state["stats"]["area_events"], 1)
        self.assertEqual(state["events"], [])
        self.assertEqual(json.loads((self.root / "activity/events.json").read_text())["events"], [])

    def observations(self):
        return self.reader.execute(
            "SELECT entity_id,valid_interval FROM entity_observations WHERE session_id='new'"
        ).fetchall()

    def tracks(self):
        return [
            json.loads(row[0])
            for row in self.reader.execute("SELECT payload FROM online_map WHERE kind='track'")
        ]

    def measure_row(self, *, at=30, final=False):
        self.updater.require_current_layout = True
        rows = []
        for tid in (1, 2, 3):
            tr = OnlineTrack(tid, "traffic_cone", "movable", at - 3, at - 3)
            for frame in range(at - 3, at + 1):
                x = 50 * tid
                tr.add_obs(frame, np.array([1.5 * tid, 0, 5]), np.ones(3), [x, 70, x + 22, 118],
                           0.91, 5, False, "park")
            self.live.accept(tr)
            rows.append(dict(track_to_dict(tr), row_instance=True, subtype="striped_cone"))
        layout = {"track_ids": [1, 2, 3], "class_name": "traffic_cone", "subtype": "striped_cone",
                      "layout": "line", "reference_frames": [at]}
        self.live.on_window(rows, at, {"input_ids": [1, 2, 3], "layouts": [layout]})
        with patch.object(self.updater, "_find_phase1_clear_views", return_value=[{}, {}]):
            self.live.advance(at, final=final)
        self.assertEqual(len(self.slow.all_candidates), 3)
        self.assertFalse(self.live.groups)
        verdict = {"same_place": True, "box_is_target": True, "history_visible": True, "history_has_target": True,
                       "confidence": "high"}
        return [dict(cand, seq=i, verdict=verdict) for i, cand in enumerate(self.slow.all_candidates, 1)]

    def test_reviewed_row_is_published_when_complete_without_claiming_an_appearance(self):
        first, second, third = self.measure_row()
        self.slow.rejected_candidates.extend([second, first])
        self.assertTrue(self.live.advance(40))
        self.live.publish(40, [])
        self.assertEqual(len(self.observations()), 2)
        self.assertFalse(self.live.groups)
        self.slow.rejected_candidates.append(third)
        self.assertTrue(self.live.advance(50))
        live = self.live.publish(50, [])
        group, = live["groups"]
        self.assertEqual(group["member_track_ids"], [1, 2, 3])
        self.assertEqual(group["member_entity_ids"], ["instance:new:1", "instance:new:2", "instance:new:3"])
        self.assertEqual(len(self.observations()), 3)
        self.assertEqual(self.reader.execute("SELECT count(*) FROM graph_edges").fetchone()[0], 0)
        self.assertFalse(self.live.advance(60))
        self.live.advance(99, final=True)
        self.live.finish()
        final = self.live.publish(99, [], "finished")
        self.assertEqual(final["groups"], live["groups"])
        self.assertEqual(len(self.observations()), 4)
        self.assertEqual(self.reader.execute("SELECT count(*) FROM graph_edges").fetchone()[0], 3)
        self.assertEqual(self.reader.execute("SELECT count(*) FROM events").fetchone()[0], 0)
        self.assertTrue(all(self.live.rows[i]["association"]["observation_only"] for i in (1, 2, 3)))

    def test_confirmed_appearance_keeps_its_reviewed_id_in_the_group(self):
        first, second, third = self.measure_row()
        self.slow.rejected_candidates.extend([first, second])
        verdict = dict(third["verdict"], history_has_target=False)
        eid = self.slow._commit_confirmed(third, verdict, None)
        self.slow.confirmed_alerts.append(dict(third, verdict=verdict, new_entity_id=eid))
        self.live.advance(40)
        self.live.publish(40, [])
        group, = self.live.groups
        self.assertEqual(group["member_entity_ids"], ["instance:new:1", "instance:new:2", eid])
        self.assertEqual(self.reader.execute("SELECT entity_id FROM events").fetchall(), [(eid,)])
        self.assertEqual(len(self.observations()), 3)

    def test_pending_uncertain_or_stale_reviews_do_not_create_early_identities(self):
        first, _, _ = self.measure_row()
        for override in ({"confidence": "low"}, {"history_has_target": "true"}, {"box_is_target": False},
                         {"history_visible": False}, {"same_place": False}, {"skipped": True}, {"error": "timeout"}):
            with self.subTest(override=override):
                self.slow.rejected_candidates[:] = [dict(first, verdict=first["verdict"] | override)]
                self.assertFalse(self.live.advance(40))
        for override in ({"best_box": [1, 2, 3, 4]}, {"best_frame": 3}, {"class_name": "car"},
                         {"change_type": "replaced"}, {"detected_frame": 51}, {"detected_frame": 29},
                         {"first_frame": 1}, {"review_stage": None}, {"entity_id": "bench"}):
            with self.subTest(override=override):
                self.slow.rejected_candidates[:] = [first | override]
                self.assertFalse(self.live.advance(50))
        self.slow.rejected_candidates[:] = [first]
        self.updater.held_group_tracks[1] = self.live.tracks[1]
        self.assertFalse(self.live.advance(60))
        self.updater.held_group_tracks.clear()
        self.updater.layouts.clear()
        self.assertFalse(self.live.advance(70))
        self.live.publish(70, [])
        self.assertFalse(self.observations())

    def test_last_window_group_waits_until_the_final_review(self):
        self.live.publish(90, [])
        reviews = self.measure_row(at=99, final=True)
        self.assertFalse(self.observations())
        self.slow.rejected_candidates.extend(reviews)
        self.live.finish()
        final = self.live.publish(99, [], "finished")
        self.assertEqual(len(final["groups"]), 1)
        self.assertEqual(len(self.observations()), 4)
        self.assertEqual(self.live.stats["reviewed_members_registered"], 0)

    def test_retires_absorbed_ids_and_records_only_one_observation_before_flush(self):
        a, b = make_track(1), make_track(2)
        self.live.accept(a)
        self.live.accept(b)
        self.live.publish(4, [])
        self.assertEqual([r["phase"] for r in self.tracks()], ["tracking", "tracking"])
        self.assertFalse(self.observations())
        row = {**track_to_dict(a), "merged_track_ids": [1, 2]}
        self.live.on_window([row], 30, {"input_ids": [1, 2]})
        # More observations arrive before the worker result reaches the frame loop.
        for idx in [31, 32]:
            observe(a, idx)
        self.live.advance(33, [10, 0])
        self.live.publish(33, [])
        self.assertEqual(self.observations(), [("bench", "[0, 32]")])
        self.assertEqual(len(self.tracks()), 1)
        self.assertEqual(self.tracks()[0]["merged_track_ids"], [1, 2])
        self.assertEqual(self.tracks()[0]["phase"], "settled")
        self.assertEqual(self.tracks()[0]["matched_entity_id"], "bench")
        self.assertEqual(self.tracks()[0]["num_obs"], 6)
        observe(b, 60)
        self.live.revisit(b)
        self.live.advance(99, final=True)
        self.live.finish()
        self.live.publish(99, [], "finished")
        self.assertEqual(len(self.observations()), 1)
        self.assertEqual(self.tracks()[0]["num_obs"], 7)
        self.assertEqual(self.live.rows[1]["observations"][-1]["source_track_id"], 2)
        self.assertTrue(self.live.stats["consistency_checked"])
        self.assertFalse(self.slow.all_candidates)

    def test_closest_match_wins_even_if_first_id_is_farther(self):
        a, b = make_track(1), make_track(2)
        a.positions = [np.array([2, 0, 5]) for _ in a.positions]
        self.live.accept(a)
        self.live.accept(b)
        self.live.on_window([track_to_dict(a), track_to_dict(b)], 30, {"input_ids": [1, 2]})
        self.live.advance(31, [10, 0])
        self.live.publish(31, [])
        self.assertEqual(
            [(r["track_id"], r["matched_entity_id"]) for r in self.tracks()], [(1, None), (2, "bench")]
        )
        self.assertEqual(len(self.observations()), 1)

    def test_events_update_same_id_and_provisional_changes_can_disappear(self):
        self.slow.confirmed_alerts.append({"seq": 3, "provisional": True})
        for end in (24, 49):
            ev = normalized_event(
                "new",
                "person-1",
                "human_activity",
                [1, 2, 0],
                "站立",
                ["1.png"],
                0.9,
                {"timestamp": 0, "frame_end": end, "frame_start": 0},
            )
            self.live.actions.put(ev)
            self.live.advance(end)
            self.live.publish(end, [])
            seen = self.reader.execute("SELECT details_json FROM events WHERE session_id='new'").fetchall()
            self.assertEqual([json.loads(r[0])["frame_end"] for r in seen], [end])
            self.assertEqual(len(json.loads((self.root / "live_map.json").read_text())["events"]), 1)
            self.assertEqual(
                self.reader.execute("SELECT count(*) FROM online_map WHERE kind='change'").fetchone()[0],
                int(end == 24),
            )
            self.slow.confirmed_alerts.clear()
        self.live.actions.put(ev)
        with self.assertRaisesRegex(ValueError, "outside"):
            self.live.advance(48)

    def test_local_settler_skips_unaccepted_and_never_requeues(self):
        tr = make_track(7)
        self.live.accept(tr)
        source = {7: tr, 8: make_track(8)}
        worker = LocalWindowSettler(committed_only=True, on_settled=self.live.on_window, async_worker=False)
        self.assertEqual(worker.poll(source, 24, (20, 0)), 0)
        self.assertEqual(worker.poll(source, 30, (1, 0)), 0)
        self.assertEqual(worker.poll(source, 31, (20, 0)), 1)
        self.live.advance(32, [20, 0])
        self.live.publish(32, [])
        self.assertEqual(self.observations(), [("bench", "[0, 3]")])
        self.assertEqual(worker.poll(source, 90, (20, 0)), 0)
        self.assertEqual(len(worker.flush(source, 99)), 1)
        self.assertFalse(self.live.pending)

    def test_revised_group_and_bus_replace_earlier_rows_before_finish(self):
        from types import SimpleNamespace

        from test_activity_episodes import event, human

        a = event(1, "行走", (2, 4, 6), human(140), [0, 0, 0], sid="new")
        b = event(2, "行走", (3, 4, 6), human(205), [1, 0, 0], sid="new")
        bus = normalized_event(
            "new", "vehicle:1", "vehicle_sighting", [1, 1, 0], "大巴可见", [], .9,
            {"timestamp": 1., "frame_start": 7, "frame_end": 10},
        )
        self.live.actions.put(b)
        self.live.vehicles = SimpleNamespace(detections={}, events=[bus])
        self.live.advance(10)
        self.live.publish(10, [])
        self.assertEqual(set(self.live.events), {b["event_id"], bus["event_id"]})
        self.live.actions.put(a)
        self.live.vehicles.events = [dict(bus, event_type="dynamic_object_motion")]
        self.live.advance(20)
        self.live.publish(20, [])
        ledger = dict(self.reader.execute("SELECT event_id,event_type FROM events"))
        self.assertEqual(ledger, {a["event_id"]: "human_activity", bus["event_id"]: "dynamic_object_motion"})
        self.assertEqual(len(self.live.events[a["event_id"]]["metadata"]["boxes"]), 2)
        raw = json.loads((self.root / "activity/person-windows.json").read_text())
        self.assertEqual(raw["events"], [a, b])
        self.assertEqual(json.loads((self.root / "activity/events.json").read_text())["events"],
                         json.loads((self.root / "live_map.json").read_text())["events"])
        self.live.advance(99, final=True)
        self.live.finish()
        self.live.publish(99, [], "finished")
        self.assertTrue(self.live.stats["consistency_checked"])

    def test_progress_and_evidence_are_checked_against_the_same_frame(self):
        box = {"bbox_xyxy": [1, 3, 7, 9]}
        view = {"frame": 5, "boxes": [box], "position": [0, 1, 2]}
        meta = {**view, "timestamp": 1.0, "frame_start": 3, "frame_end": 8, "evidence_views": [view]}
        event = normalized_event("new", "test", "human_activity", view["position"], "行走", [], 0.9, meta)
        self.live.actions.put(event)
        self.live.advance(10)
        self.live.publish(10, [])
        self.live.advance(99, final=True)
        self.live.finish()
        self.live.publish(99, [], "finished")
        people = self.root / "activity/humans-detected.jsonl"
        people.write_text(json.dumps({"frame_index": 5, "humans": [box]}))
        report = evaluate_incremental(self.root)
        self.assertEqual(report["first_published_frame"]["events"], 10)
        self.assertEqual(report["person_evidence_views"], 1)
        people.write_text(json.dumps({"frame_index": 6, "humans": [box]}))
        with self.assertRaisesRegex(ValueError, "Unverified person"):
            evaluate_incremental(self.root)

    def test_background_error_is_not_reported_as_a_successful_map(self):
        tr = make_track(7)
        self.live.accept(tr)
        with patch("local_window_settler.fuse_local_batch", side_effect=ValueError("bad window")):
            worker = LocalWindowSettler(committed_only=True, on_settled=self.live.on_window)
            with self.assertRaisesRegex(RuntimeError, "Local fusion failed"):
                worker.flush(self.live.pending, 99)
        with self.assertRaisesRegex(RuntimeError, "Unsettled"):
            self.live.advance(99, final=True)
