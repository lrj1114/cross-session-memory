"""Synthetic patrol fixtures exercise evidence rules independently of the 26 recordings."""

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock, patch

from cart_review import review_cart_tracks
from landmark_diff import (
    check_return_view,
    save_zone_events_to_ledger,
    verified_landmark_change,
)
from PIL import Image
from qa_evidence import _red_box, correct_slots, matches_subject, time_slots
from vlm_qa import VLMQAAgent


class PatrolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "memory.sqlite3"
        self.db = sqlite3.connect(path)
        self.addCleanup(self.db.close)
        self.db.executescript(
            Path(__file__).with_name("retrieval_schema.sql").read_text()
        )
        self.node(
            "A", "Place", attrs={"place": {"name": "广场", "aliases": ["玻璃门"]}}
        )
        self.node("B", "Place", attrs={"place": {"name": "草地", "aliases": []}})
        self.times = {}
        for seq, day in enumerate(("01", "04"), 1):
            iso = f"2025-05-{day}T{'15:25' if seq == 1 else '10:00'}:00+08:00"
            t = datetime.fromisoformat(iso).timestamp()
            self.times[day] = t
            self.db.execute(
                "INSERT INTO recordings VALUES(?,?,?,?)", (day, seq, iso, "map")
            )
            self.db.execute(
                "INSERT INTO metadata VALUES(?,?)",
                ("capture_bounds:" + day, json.dumps([t, t + 600])),
            )
        self.node("work", "Episode", "04", "A", "human_activity", "行人走过广场")
        self.db.commit()
        self.agent = VLMQAAgent(path)
        self.addCleanup(self.agent.close)
        self.mem = self.agent._mem

    def node(
        self,
        name,
        kind,
        sid=None,
        pid=None,
        cls=None,
        text="",
        attrs=None,
        entity=None,
        offset=0,
    ):
        t = self.times[sid] + offset if sid else None
        self.db.execute(
            "INSERT INTO nodes VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                name,
                kind,
                sid,
                pid,
                cls,
                "verified",
                entity,
                0,
                0,
                0,
                None,
                t,
                t,
                text,
                '["shot.png"]',
                json.dumps(attrs or {}),
            ),
        )

    def test_relative_beats_calculated_date(self):
        bad = {
            "date_start": "2000-01-01",
            "session_ids": ["01"],
            "time_of_day_start": "14:00",
            "reference_time": "2000-01-01",
        }
        self.assertEqual(
            correct_slots(self.mem, "今天上午有几辆车", bad),
            {"relative_time": "今天上午"},
        )
        self.assertEqual(
            time_slots("昨天下午16：00", "2025-01-01"),
            {
                "relative_time": "昨天下午",
                "time_of_day_start": "16:00",
                "time_of_day_end": "16:00",
            },
        )
        self.assertEqual(
            time_slots("5月1日、5月4日", "2025-01-01")["dates"],
            ["2025-05-01", "2025-05-04"],
        )

    def test_place_and_object(self):
        args = correct_slots(
            self.mem,
            "昨天消防栓被遮挡",
            {"place_query": "消防栓", "collection": "observations"},
        )
        self.assertEqual(
            args,
            {"collection": "episodes", "keyword": "消防栓", "relative_time": "昨天"},
        )
        args = correct_slots(
            self.mem,
            "玻璃门灭火器什么时候出现和清理",
            {
                "mode": "count",
                "place_query": "玻璃门",
                "class_name": "fire_cabinet",
                "change_type": "appeared",
            },
        )
        self.assertEqual(
            args,
            {
                "mode": "lifecycle",
                "place_query": "玻璃门",
                "collection": "episodes",
                "keyword": "灭火器",
            },
        )

    def test_no_footage_is_not_zero(self):
        for relative in ("昨天上午", "半小时前"):
            r = self.mem.search_time_window(relative_time=relative)
            self.assertEqual(r["filter"]["matched_sessions_count"], 0)
            self.assertEqual(r["records"], [])
        window = self.mem._resolve_time_bounds(
            relative_time="昨天下午", time_of_day_start="16:00", time_of_day_end="16:00"
        )
        self.assertEqual(window["session_ids"], ["01"])
        self.assertEqual(window["date_start"], "2025-05-01")
        self.assertEqual(
            self.mem.search_time_window(place_query="从未命名的巷子")["matched_count"],
            0,
        )
        self.assertIn("日期无效", self.agent.ask("2月31日有几辆大巴")["answer"])

    def test_query_patrol_selection_and_date_fallback(self):
        chosen = self.agent.ask("第 1 期广场有多少个交通锥？")
        self.assertEqual(chosen["tool_calls"][0]["filter"]["session_ids"], ["01"])
        self.assertIn("没有第 3 期", self.agent.ask("第3期有多少个交通锥？")["answer"])
        reply = self.agent.ask("昨天下午16:00广场有多少个交通锥？")
        actual = reply["tool_calls"][0]["filter"]
        self.assertIn("无法判断当天情况", reply["answer"])
        self.assertEqual(actual["missing_calendar_day"], "2025-05-03")
        self.assertEqual(actual["date_start"], "2025-05-01")
        self.assertEqual(actual["session_ids"], ["01"])
        self.assertEqual((actual["tod_start"], actual["tod_end"]), (900, 1020))
        self.assertEqual(actual["collection"], "observations")

    def test_early_final_requires_lookup(self):
        with patch.object(
            self.agent,
            "_call_vlm",
            side_effect=[
                '{"tool":"resolve_place","arguments":{"query":"广场"}}',
                '{"action":"final_answer","answer":"有人跑步"}',
                '{"tool":"search_time_window","arguments":{"keyword":"行人"}}',
                '{"action":"final_answer","answer":"行人走过广场"}',
            ],
        ) as model:
            r = self.agent.ask("广场有人在做什么？")
            self.assertEqual(4, model.call_count)
            self.assertEqual(r["answer"], "行人走过广场")
            self.assertEqual(r["citations"][0]["id"], "work")

    def test_empty_evidence_rejects_model_claim(self):
        with patch.object(
            self.agent,
            "_call_vlm",
            side_effect=[
                '{"tool":"search_time_window","arguments":{"keyword":"无人机"}}',
                '{"action":"final_answer","answer":"有十架无人机"}',
            ],
        ):
            self.assertIn("无法判断", self.agent.ask("有多少无人机")["answer"])

    def test_lifecycle_includes_late_observations(self):
        for i in range(35):
            self.node(
                str(i), "Episode", "01", "A", "scene_anomaly", "成排灭火器", offset=i
            )
        self.node("after", "Episode", "04", "A", "scene_anomaly", "成排灭火器")
        self.db.commit()
        out = self.mem.aggregate_memory("lifecycle", subject="extinguisher")
        self.assertEqual(out["record_count"], 36)
        self.assertEqual(len(out["present_dates"]), 2)
        self.assertEqual(out["last_seen"]["id"], "after")
        self.assertEqual(
            self.mem.aggregate_memory(
                "frequency", subject="extinguisher", relative_time="今天"
            )["total_occurrences"],
            1,
        )

    def test_cross_boundary_group(self):
        for key, place in (("a", "A"), ("b", "B")):
            self.node(key, "Entity")
            self.node(
                key + "-obs", "Observation", "04", place, "traffic_cone", entity=key
            )
        self.node(
            "group",
            "Observation",
            "04",
            "A",
            "traffic_cone",
            attrs={"observed_member_ids": ["a", "b"]},
        )
        self.db.commit()
        out = self.mem.aggregate_memory(
            "count", collection="observations", place_ids=["A"], class_name="交通锥"
        )
        self.assertEqual(out["unique_entity_count"], 1)
        self.assertEqual(out["including_group_neighbors"], 2)
        self.assertEqual(out["outside_members"][0]["id"], "b-obs")

    def test_unloading_never_uses_unrelated_reviews(self):
        self.node(
            "bottles",
            "Episode",
            "04",
            "A",
            "scene_review",
            "玻璃门对照，未见独立红色瓶组",
            {"review_subject": "entrance_check"},
        )
        self.node(
            "neg",
            "Episode",
            "04",
            "A",
            "human_activity",
            "疑似有人从面包车搬出货物",
            {"action_kind": "unloading", "transfer_confirmed": False},
        )
        self.node(
            "van",
            "Episode",
            "01",
            "B",
            "scene_review",
            "面包车尾门打开，未看到取货",
            {"review_subject": "unloading_check", "transfer_confirmed": False},
        )
        self.db.commit()
        for q in (
            "玻璃门口什么时候卸货",
            "今天有卸货的事件吗",
            "卸货造成堵塞了吗",
            "第2期有人卸货吗",
        ):
            out = self.agent.ask(q)
            self.assertFalse(out["citations"], q)
            self.assertNotIn("红色瓶", out["answer"])
            self.assertNotIn("面包车", out["answer"])
            self.assertNotIn("entrance_check", str(out["tool_calls"]))
        out = self.agent.ask("这么多期视频里面有没有卸货的事件")
        self.assertEqual(
            [(c["id"], c["relation"]) for c in out["citations"]],
            [("van", "卸货线索（未确认）")],
        )
        self.assertIn("0 次", out["answer"])
        self.assertIn(
            "没有第 42 期巡逻录像", self.agent.ask("第42期有人卸货吗")["answer"]
        )

    def test_transfer_direction_and_window(self):
        for name, sid, place, kind, src, dst, text in (
            (
                "one",
                "01",
                "A",
                "cargo_transfer",
                "handcart",
                "bus",
                "将袋子从推车卸到大巴",
            ),
            (
                "two",
                "04",
                "B",
                "unloading_blockage",
                "truck",
                "ground",
                "从货车搬下纸箱阻断通道",
            ),
            ("later", "04", "B", "unloading_blockage", "truck", "ground", "同一段取放"),
            ("pending", "04", "A", "unloading", "van", "ground", "未核实"),
        ):
            self.node(
                name,
                "Episode",
                sid,
                place,
                "human_object_interaction",
                text,
                {
                    "action_kind": kind,
                    "transfer_confirmed": True,
                    "transfer_from": src,
                    "transfer_to": dst,
                    "encounter_id": "same" if name in ("two", "later") else name,
                },
            )
        self.db.execute("UPDATE nodes SET status='pending' WHERE id='pending'")
        self.db.commit()
        for q, expected, ids in (
            ("第1期玻璃门卸货了吗", "1 次从手推车卸货", {"one"}),
            ("草地今天有没有卸货", "确认从机动车卸货 1 次", {"two", "later"}),
            ("有人装货到大巴吗", "向大巴装货 1 次", {"one"}),
            ("从大巴上往外搬货吗", "未确认从大巴卸货", set()),
            ("今天从货车上搬下货物了吗", "确认从货车卸货 1 次", {"two", "later"}),
            ("最新一期卸货堵过路吗", "临时通道堵塞 1 次", {"two", "later"}),
            ("玻璃门今天有卸货吗", "0 次", set()),
        ):
            out = self.agent.ask(q)
            self.assertIn(expected, out["answer"], q)
            self.assertEqual({c["id"] for c in out["citations"]}, ids, q)
        self.mem.recordings[-1]["scene_review_incomplete"] = True
        out = self.agent.ask("最新一期玻璃门卸货吗")
        self.assertIn("识别不完整", out["answer"])
        self.assertNotIn("0 次", out["answer"])
        self.assertNotIn("识别不完整", self.agent.ask("第1期有卸货吗")["answer"])

    def test_failed_checks_are_scoped_by_subject(self):
        self.mem.recordings[-1].update(
            scene_review_incomplete=True, scene_review_issues=["gardening_maintenance"]
        )
        self.assertNotIn("识别不完整", self.agent.ask("今天有卸货吗")["answer"])
        self.assertIn("识别不完整", self.agent.ask("今天园丁浇花了吗")["answer"])
        self.mem.recordings[-1]["scene_review_issues"] = ["unloading_or_cargo"]
        self.assertIn("识别不完整", self.agent.ask("今天有卸货吗")["answer"])
        self.assertNotIn("识别不完整", self.agent.ask("今天园丁浇花了吗")["answer"])

    def test_parking_includes_bus_lot_without_reviewed_counts(self):
        aliases = json.loads(
            Path(__file__).with_name("park_place_aliases.json").read_text()
        )
        self.mem.places["A"]["aliases"] = next(
            a for a in aliases.values() if "大巴停放区" in a
        )
        self.mem.places["B"]["aliases"] = ["园区停车场"]
        for pid, count in [("A", 4), ("B", 1)]:
            self.node(
                "bus-" + pid,
                "Episode",
                "04",
                pid,
                "vehicle_sighting",
                "客车可见",
                {"vehicle_type": "bus", "max_visible": count},
            )
        self.db.commit()
        answer = self.agent.ask("今天上午园区停车场有几辆大巴")["answer"]
        self.assertIn("同框最多可见 4 辆", answer)
        self.assertIn("无法确定", answer)

    def test_typed_evidence(self):
        def matches(q, t, **attrs):
            return matches_subject(q, t, attrs, "human_object_interaction")

        self.assertFalse(matches("watering", "未见浇花"))
        self.assertFalse(
            matches("watering", "园丁整理浇花水带", action_kind="gardening")
        )
        self.assertFalse(
            matches("unloading", "从货车内搬出纸箱", action_kind="cargo_cart")
        )
        self.assertFalse(
            matches("unloading_blockage", "卸货车停在路口", action_kind="unloading")
        )
        self.assertTrue(
            matches(
                "unloading",
                "从车内卸货",
                action_kind="unloading_blockage",
                transfer_confirmed=True,
                transfer_from="truck",
                transfer_to="ground",
            )
        )
        self.assertFalse(
            matches_subject(
                "bus",
                "大巴停在树边",
                {"exclude_from_bus": True, "vehicle_type": "bus"},
                "vehicle_sighting",
            )
        )
        self.assertFalse(
            matches(
                "construction",
                "施工围挡",
                superseded_by="review",
                action_kind="barrier",
            )
        )
        self.assertFalse(
            matches_subject(
                "watering",
                "未见浇水",
                {"review_subject": "garden_check"},
                "scene_review",
            )
        )


class IncrementalIndexTests(unittest.TestCase):
    def test_embedded_reviews_survive_refresh_and_damaged_history_is_refused(self):
        from build_multi_memory import build_multi

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            ledger = root / "ledger.sqlite3"
            qa = root / "qa.sqlite3"
            bundle = root / "reviews.json"
            raw = sqlite3.connect(ledger)
            self.addCleanup(raw.close)
            raw.executescript(
                Path(__file__).with_name("backup").joinpath("schema.sql").read_text()
            )
            shot = root / "rgb/000000.png"
            shot.parent.mkdir()
            Image.new("RGB", (8, 8)).save(shot)
            t = datetime.fromisoformat("2025-01-01T01:00:00+08:00")
            clock = root / "timestamps.json"
            clock.write_text(json.dumps([t.timestamp()]))
            raw.execute(
                "INSERT INTO sessions VALUES('s1',1,?,'map','[]',0,?)",
                (t.isoformat(), json.dumps({"timestamps_path": str(clock)})),
            )
            raw.commit()
            bundle.write_text(
                json.dumps(
                    {
                        "events": [
                            {
                                "event_id": "manual",
                                "session_id": "s1",
                                "position_m": [0, 0, 0],
                                "frame": 0,
                                "summary_zh": "门口临时摆放花盆",
                                "evidence_paths": [str(shot)],
                            }
                        ]
                    }
                )
            )
            build_multi(ledger, qa, extra_events=bundle)
            bundle.unlink()
            raw.execute(
                "INSERT INTO sessions VALUES('s2',2,'2025-01-02T01:00:00+08:00','map','[]',0,?)",
                (json.dumps({"scene_review_incomplete": 1}),),
            )
            raw.commit()
            build_multi(ledger, qa)
            agent = VLMQAAgent(qa)
            try:
                self.assertEqual(len(agent._mem.recordings), 2)
                self.assertIn("识别不完整", agent.ask("今天卸货了吗")["answer"])
                self.assertEqual(
                    agent._mem.search_time_window(keyword="花盆")["records"][0]["id"],
                    "manual",
                )
            finally:
                agent.close()
            target = sqlite3.connect(qa)
            target.execute(
                "UPDATE metadata SET value='[]' WHERE key='extra_events_json'"
            )
            target.commit()
            target.close()
            original = qa.read_bytes()
            with self.assertRaisesRegex(ValueError, "review bundle"):
                build_multi(ledger, qa)
            self.assertEqual(qa.read_bytes(), original)
            raw.execute("DELETE FROM sessions WHERE session_id='s2'")
            raw.commit()
            with self.assertRaisesRegex(ValueError, "history"):
                build_multi(ledger, qa)
            self.assertEqual(qa.read_bytes(), original)


class VideoChecks(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rgb = self.root / "rgb"
        self.rgb.mkdir()
        for f in (0, 6, 7, 8):
            Image.new("RGB", (100, 100), "red").save(self.rgb / f"{f:06d}.png")
        self.poses = {
            i: {"status": "localized", "pose": [[0, 0, 1, -d], [0, 0, 0, 0]]}
            for i, d in [(6, 26), (7, 16), (8, 9)]
        }

    def test_recheck_departure(self):
        prior = self.rgb / "000000.png"
        original = {
            "changed": True,
            "change_type": "departed",
            "summary_zh": "灭火器被清理走",
        }
        self.assertFalse(verified_landmark_change(original))
        self.assertFalse(
            verified_landmark_change(
                check_return_view(original, prior, self.rgb, {})[0]
            )
        )
        reviewed, paths = check_return_view(
            original,
            prior,
            self.rgb,
            self.poses,
            review=Mock(return_value={"confirmed": True, "objects": "灭火器"}),
        )
        self.assertEqual(len(paths), 3)
        self.assertFalse(verified_landmark_change(reviewed))
        self.assertEqual(reviewed["residual_frame"], 8)
        clear = {
            "previous_pile": True,
            "visible_index": 0,
            "same_view": True,
            "full_coverage": True,
            "return_clear": True,
        }
        replies = Mock(side_effect=[{"confirmed": False}, {"confirmed": False}, clear])
        reviewed, _ = check_return_view(
            original, prior, self.rgb, self.poses, review=replies
        )
        self.assertTrue(verified_landmark_change(reviewed))

    def test_cart_requires_independent_color_and_load(self):
        tr = {
            "class_name": "cart",
            "session_id": "s",
            "track_id": "1",
            "frame_start": 6,
            "frame_end": 8,
            "start_s": 5,
            "end_s": 6,
            "num_obs": 3,
            "displacement_m": 1.2,
            "position_end": [1, 1, 1],
        }
        first = {"handcart": True, "body_color": "blue", "load": "extinguishers"}
        second = {"handcart": True, "color": "蓝色", "load": "未知"}
        reply = Mock(side_effect=[first, second])
        result = list(review_cart_tracks("s", self.root, [tr, tr], review=reply))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0]["summary_zh"], "行人推拉蓝色手推车")
        self.assertEqual(result[0]["attributes"]["action_kind"], "handcart")
        self.assertIsNone(_red_box(self.rgb / "000000.png", {}))

    def test_candidate_not_written_as_fact(self):
        base = {
            "id": "e",
            "frame": 6,
            "summary_zh": "施工线索",
            "position": [1, 1, 0],
            "action_kind": "barrier",
        }
        with patch("landmark_diff._insert_event", return_value=1) as insert:
            events = [
                dict(base, status="candidate"),
                dict(base, confirmed=False),
                dict(base, confirmed=True),
            ]
            self.assertEqual(
                save_zone_events_to_ledger(None, "s", self.root, events), 1
            )
            self.assertEqual(
                insert.call_args.kwargs["details"]["action_kind"], "barrier"
            )
