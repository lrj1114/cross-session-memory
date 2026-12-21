"""Patrol summaries are derived from synthetic episodes and scoped again at query time."""

import json
import sqlite3
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import Mock

from patrol_patterns import TOPICS, build_patterns, topics_for
from vlm_qa import VLMQAAgent


class PatternTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "qa.sqlite3"
        self.db = sqlite3.connect(path)
        self.addCleanup(self.db.close)
        self.db.executescript(Path(__file__).with_name("retrieval_schema.sql").read_text())
        self.times = {}
        for pid, name in (("place:a", "玻璃门"), ("place:b", "停车场")):
            self.node(pid, None, None, "Place", place={"name": name, "aliases": []})
        for seq, hour in enumerate((9, 15, 9), 1):
            iso = f"2025-07-{seq:02d}T{hour:02d}:10:00+08:00"
            self.times[str(seq)] = datetime.fromisoformat(iso).timestamp()
            self.db.execute("INSERT INTO recordings VALUES(?,?,?,?)", (str(seq), seq, iso, "map"))
        self.node("sighting", "1", "place:a", "vehicle_sighting", status="pending", vehicle_type="bus")
        self.node("motion", "1", "place:b", "dynamic_object_motion", vehicle_type="bus")
        self.node("bad", "1", "place:a", "vehicle_sighting", vehicle_type="bus", exclude_from_bus=True)
        self.node("old", "1", "place:a", action_kind="waste_cart", superseded_by="new")
        self.node("unknown", "1", "place:a", action_kind="waste_cart", status="pending")
        self.node("pending", "1", "place:a", action_kind="shuttle_arrival", status="pending")
        for name in ("waste1", "waste2"):
            self.node(name, "2", "place:a", action_kind="waste_cart", encounter_id="same")
        self.node("cart1", "1", "place:b", action_kind="cargo_cart", encounter_id="same")
        self.node("cart2", "3", "place:b", action_kind="cargo_cart", encounter_id="same")
        self.node(
            "transfer",
            "3",
            "place:b",
            action_kind="cargo_transfer",
            transfer_from="handcart",
            transfer_to="bus",
            transfer_confirmed=True,
        )
        self.db.commit()
        self.agent = VLMQAAgent(path)
        self.addCleanup(self.agent.close)
        self.agent._call_vlm = Mock(side_effect=AssertionError("unexpected VLM fallback"))

    def node(self, uid, sid, pid, cls="human_object_interaction", status="verified", **attrs):
        stamp = self.times.get(sid)
        self.db.execute(
            "INSERT INTO nodes VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                uid,
                "Episode" if sid else "Place",
                sid,
                pid,
                cls,
                status,
                None,
                0,
                0,
                0,
                None,
                stamp,
                stamp,
                uid,
                '["example.jpg"]',
                json.dumps(attrs),
            ),
        )

    def rebuild(self):
        self.assertEqual(build_patterns(self.db), len(TOPICS))
        self.db.commit()

    def ask(self, q):
        out = self.agent.ask(q)
        self.assertEqual(out["model"], "evidence")
        return out["answer"], {c["id"] for c in out["citations"]}

    def test_persistent_and_legacy_results_match(self):
        q = "班车出发，班车到达，清运垃圾，小推车送货，这四个事件都有吗？"
        old = self.ask(q)
        self.rebuild()
        self.assertEqual(self.ask(q), old)
        text, ids = old
        self.assertIn("班车出发、班车到达均未确认", text)
        self.assertIn("1 条大巴可见", text)
        self.assertIn("1 条大巴行驶", text)
        self.assertIn("1 次观察到推拉垃圾车", text)
        self.assertIn("2 条小推车运货记录", text)
        self.assertIn("放进大巴", text)
        self.assertIn("尚不能确认", text)
        self.assertEqual(ids, {"motion", "cart1", "transfer", "waste1"})
        self.assertEqual(
            self.db.execute("SELECT COUNT(*) FROM nodes WHERE kind='Episode'").fetchone()[0], 11
        )
        summary = self.db.execute(
            "SELECT summary FROM patrol_patterns WHERE topic='cart_delivery'"
        ).fetchone()[0]
        self.assertEqual(json.loads(summary)["cargo_cart"]["ids"], ["cart1", "cart2"])

    def test_rebuild_refreshes_verified_actions_only(self):
        self.rebuild()
        for topic, label in TOPICS.items():
            self.node(topic, "3", "place:a", action_kind=topic)
            self.rebuild()
            text, ids = self.ask(label)
            self.assertIn("已确认 1 条", text)
            self.assertEqual(ids, {topic})
        self.db.execute("UPDATE nodes SET status='rejected' WHERE id='shuttle_departure'")
        self.rebuild()
        self.assertIn("未确认", self.ask("班车一般什么时候出发？")[0])
        self.assertIn("已确认", self.ask("班车什么时候到达？")[0])

    def test_scope_never_reuses_park_totals(self):
        self.rebuild()
        for q in (
            "第1期清运垃圾",
            "今天清运垃圾",
            "停车场清运垃圾",
            "上午清运垃圾",
            "（限定区域，place_id=place:b）清运垃圾",
            "（限定巡逻 session_id=1）清运垃圾",
        ):
            self.assertFalse(self.ask(q)[1], q)
        self.assertEqual(self.ask("玻璃门清运垃圾")[1], {"waste1"})
        self.assertEqual(self.ask("昨天清运垃圾")[1], {"waste1"})
        self.assertEqual(self.ask("7月1日小推车送货")[1], {"cart1"})
        self.assertEqual(self.ask("玻璃门班车出发")[1], {"sighting"})
        self.assertEqual(self.ask("食堂有没有清运垃圾")[1], set())
        self.assertEqual(self.ask("09:05 至 09:20 小推车送货")[1], {"cart1", "transfer"})

    def test_missing_yesterday_is_not_a_previous_patrol(self):
        self.rebuild()
        self.agent._mem.recordings[-1]["end_s"] += 2 * 86400
        text, ids = self.ask("昨天小推车送货")
        self.assertIn("没有巡逻录像", text)
        self.assertFalse(ids)

    def test_unrelated_routes_kept(self):
        for q in (
            "今天上午有人在推小推车运送物资，他们最后是在哪条路上停下来的？",
            "所有巡逻中，碰到过多少次推垃圾车的保洁员？",
            "大巴车有什么时间规律？",
            "玻璃门口的卸货一般是什么时候？",
        ):
            self.assertEqual(topics_for(q), [], q)


if __name__ == "__main__":
    unittest.main()
