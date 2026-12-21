import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from map_changes import map_change_events
from v4_review_payload import activity_events, change_candidates


class MapChangeTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "id": "live:run:13", "stage": "live", "seq": 13, "machine_status": "confirmed",
            "change_type": "replaced", "class_label": "汽车", "position_m": [2, -3, 0.4],
            "first_frame": 20, "detected_frame": 53, "comparison": "/comparison.jpg",
            "current_frame": {"url": "/frame?index=53"}, "verdict": {"desc_zh": "车身颜色不同。"},
            "audit": {"summary": "仅供评估的审定结论"},
        }

    def test_live_evidence_and_provenance(self):
        event, = map_change_events([self.row], "session")
        self.assertEqual((event["id"], event["index"], event["session_id"]), ("live:run:13", "L13", "session"))
        self.assertTrue(event["is_model_change"] and event["is_v4_event"])
        self.assertEqual(event["status"], "vlm_confirmed")
        self.assertIn("流式模型判断", event["label"])
        self.assertIn("待人工核实", event["label"])
        self.assertIn("车身颜色不同", event["summary_zh"])
        self.assertNotIn("审定结论", json.dumps(event, ensure_ascii=False))
        self.assertIsNone(event["frame_start"])
        self.assertEqual((event["frame"], event["frame_end"]), (53, 53))
        self.assertEqual([v["image"] for v in event["evidence_views"]], ["/comparison.jpg", "/frame?index=53"])
        self.assertIn("对比图", event["evidence_views"][0]["caption"])
        self.assertIn("53", event["evidence_views"][1]["caption"])

    def test_stage_status_and_optional_images(self):
        replay = dict(self.row, id="replay:run:13", stage="replay", position_m=[0, 1],
                      verdict={"summary_zh": "车辆不同。"}, current_frame=None, comparison="")
        rows = [replay, dict(self.row, machine_status="pending"), dict(self.row, machine_status="unconfirmed")]
        self.assertEqual(map_change_events(rows, "session"), [])
        event, = map_change_events(rows + [self.row], "session", stage="replay")
        self.assertEqual(event["index"], "R13")
        self.assertIn("期末重放", event["label"])
        self.assertIn("车辆不同", event["summary_zh"])
        self.assertEqual(event["position"], [0, 1, 0])
        self.assertEqual(event["evidence_views"], [])

    def test_departure_is_resolved_at_end_of_recording(self):
        departure = dict(self.row, change_type="departed")
        first, second = map_change_events([departure, self.row], "session")
        self.assertIn("期末", first["label"])
        self.assertIn("流式", second["label"])

    def test_local_and_end_of_recording_departures_keep_their_review_stage(self):
        held = dict(self.row, class_name="car", change_type="departed")
        local = dict(held, seq=14, review_stage="local", submitted_frame=90)
        withdrawn = dict(local, seq=15, conflict="entity_reobserved", reobserved_frame=112)
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "alerts.json").write_text(json.dumps({
                "tier1_alerts": [], "tier2_confirmed": [held, local], "rejected_or_pending": [withdrawn],
            }))
            (run / "evaluation.json").write_text(json.dumps({
                "runtime": {"session_id": "session"}, "change_detection": {"gt_change_details": []},
            }))
            rows = change_candidates(run, "live", {}, {"car": "汽车"})
        self.assertEqual(rows[1]["submitted_frame"], 90)
        self.assertEqual(rows[1]["current_frame"]["frame"], 53)
        self.assertEqual(rows[2]["conflict"], "entity_reobserved")
        self.assertEqual(rows[2]["reobserved_frame"], 112)
        first, second = map_change_events(rows, "session")
        self.assertIn("期末", first["label"])
        self.assertIn("流式", second["label"])
        self.assertEqual(second["review_stage"], "local")
        self.assertNotIn("期末", json.dumps(second, ensure_ascii=False))
        replay, = map_change_events([dict(rows[1], stage="replay")], "session", stage="replay")
        self.assertIn("期末重放", replay["label"])

    def test_online_activities_keep_v4_filter_and_skip_stale_replay_candidates(self):
        event = dict(event_id="event:session:online-person:000001:1", event_type="human_activity",
                     summary_zh="一人走过长椅。", event_time_s=1, position_m=[1, 2, 3],
                     metadata={"frame_start": 1, "frame_end": 5}, evidence_paths=[])
        data = {"session_id": "session", "dataset": "data", "events": [event]}
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "poses.ndjson").write_text("{}")
            activity = run / "activity"
            activity.mkdir()
            (activity / "events.json").write_text(json.dumps(data))
            old_rows, old_info = activity_events(run, run, {})
            self.assertNotIn("source", old_info)
            self.assertNotIn("activity_source", old_rows[0])
            (activity / "human-review.json").write_text(json.dumps({
                **data, "candidates": [{"id": "stale", "vlm": {"has_person": False}}],
            }))
            (activity / "events.json").write_text(json.dumps(dict(data, source="online")))
            rows, info = activity_events(run, run, {})
        row, = rows
        self.assertEqual(info["source"], "online")
        self.assertEqual((info["events"], info["candidates"]), (1, 0))
        self.assertEqual(row["activity_source"], "online")
        self.assertEqual(row["source"], "v4")
        self.assertEqual(row["status"], "accepted")

    def test_excludes_invalid_positions(self):
        bad = [None, [], [0], [1, 2, 3, 4], [True, 0], ["1", 2], [0, float("inf")], [1, 2, float("nan")]]
        self.assertEqual(map_change_events([dict(self.row, position_m=p) for p in bad], "session"), [])
