"""Regression queries for the portable demo and the two-session park snapshot."""

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

from build_memory import DEFAULT_READ_DB as DEFAULT_DB
from build_memory import PROJECT
from park_qa import EXAMPLES, PARK_TIME, ask, examples
from retrieval import Memory
from smoke_demo import build_demo


def codes(answer):
    return [c["code"] for c in answer["citations"]]


class DemoQA(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "synthetic.sqlite3"
        build_demo(self.path)

    def test_portable_and_read_only(self):
        raw = self.path.read_bytes()
        for question, expected in [
            ("示例入口发生了什么", ["E01"]),
            ("E01涉及哪些物体", ["E01", "O001"]),
            ("O001有哪些关联事件", ["O001", "O001", "E01"]),
            ("E01之前发生了什么", ["E01"]),
        ]:
            with self.subTest(question=question):
                result = ask(question, db_path=self.path)
                self.assertEqual(codes(result), expected)
                json.dumps(result, allow_nan=False)
        self.assertEqual(self.path.read_bytes(), raw)

    def test_input_validation(self):
        for q in ("", None, "a" * 513):
            with self.assertRaises(ValueError):
                ask(q, db_path=self.path)
        for q in ("E00前后发生什么", "P500在哪里", "8月28日有什么事件", "天气怎么样", "E01与E02哪个好"):
            a = ask(q, db_path=self.path)
            self.assertIn(a["status"], ["empty", "unsupported"])
            self.assertFalse(a["citations"])


class MapQuestions(unittest.TestCase):
    def setUp(self):
        self.db = Path(__file__).resolve().parent / "runs/memory-v42.sqlite3"
        if not self.db.is_file():
            self.skipTest("needs local v4.2 reference graph")

    def test_scoped_image_choice(self):
        # The same car was observed in different areas on the two patrols.
        # Take the photo's scope from that sighting, not a previous map's area number.
        with Memory(self.db) as memory:
            first, later = memory.db.execute(
                "SELECT id, place_id, session_id FROM nodes WHERE kind='Observation' AND class_name='car' "
                "AND entity_id=? ORDER BY session_id",
                ("entity:20260813_152548:dsg:5692549928996307026",),
            )
        ref, place, session = first
        self.assertEqual((session, later["session_id"]), ("20260813_152548", "20260827_151638"))
        self.assertIsNotNone(place)
        self.assertIsNotNone(later["place_id"])
        self.assertNotEqual(place, later["place_id"])
        context = {
            "selected": True,
            "place_id": place,
            "session_id": session,
            "image_match": {
                "model": "test",
                "count": 1,
                "matches": [{"id": ref, "kind": "Observation", "similarity": 0.7}],
            },
        }
        result = ask("它在哪里？", context, self.db)
        self.assertEqual(result["status"], "ambiguous")
        self.assertNotIn("image_match", result["context"])
        choice = result["choices"][0]
        for reply in (choice["question"], choice["code"], "第一条"):
            answer = ask(reply, result["context"], self.db)
            self.assertEqual([r["id"] for r in answer["citations"]], [ref])
            self.assertEqual(answer["context"]["place_id"], place)
            self.assertEqual(answer["context"]["session_id"], session)
        # An unrelated new question must not inherit the pending photo's scope.
        other = ask("大巴新增关联了哪些物体？", result["context"], self.db)
        self.assertIn("O217", codes(other))

    def test_repeat_observations_are_not_distinct_objects(self):
        for code, total in (("O066", 3), ("O008", 4)):
            full = ask(code + "观测过几次？", db_path=self.db)
            self.assertIn(f"累计观测 {total} 次", full["answer"])
            self.assertEqual(codes(full), [code] * total)
            refs = full["citations"]
            self.assertEqual(len({r["id"] for r in refs}), total)
            self.assertEqual([r["start_s"] for r in refs], sorted(r["start_s"] for r in refs))
            for r in refs:
                self.assertIn(r["time_label"], full["answer"])
                selected = {"selected": True, "entity_id": r["entity_id"], "session_id": r["session_id"]}
                scoped = ask("它有几条观测记录？", selected, self.db)
                expected = [v["id"] for v in refs if v["session_id"] == r["session_id"]]
                self.assertIn(f"累计观测 {len(expected)} 次", scoped["answer"])
                self.assertEqual([v["id"] for v in scoped["citations"]], expected)
                date = datetime.fromtimestamp(r["start_s"], PARK_TIME).date()
                dated = ask(f"{code} {date} 在哪里？", db_path=self.db)
                self.assertEqual([v["id"] for v in dated["citations"]], expected)

    def test_all_map_targets(self):
        from web.qa_map import build_map

        db = self.db
        graph = build_map(db, "read-only")
        records = {r["id"]: r for r in graph["events"] + graph["observations"]}

        def check(question, anchor=None, **scope):
            context = dict(scope, selected=True) if scope else {}
            result = ask(question, context=context, db_path=db)
            citations = result["citations"]
            # An object may lack any related event. Its actual observation
            # must still be cited, even on an empty relationship query.
            self.assertTrue(citations, result["answer"])
            if anchor:
                self.assertTrue(any(anchor in (c["id"], c["entity_id"]) for c in citations))
            for ref in citations:
                row = records[ref["id"]]
                for key in ("code", "x", "y", "place_id", "session_id", "status_label"):
                    self.assertEqual(ref[key], row[key], ref["id"])
                if row["time"]:
                    self.assertIn(row["time"], ref["time_label"])
                for path in ref["evidence_refs"]:
                    self.assertTrue((PROJECT / path).is_file(), path)

        for place in graph["places"]:
            with self.subTest(place=place["id"]):
                check("介绍一下这里", place_id=place["id"])
        for entity in sorted({r["entity_id"] for r in graph["observations"]}):
            with self.subTest(entity=entity):
                check("这个物体关联哪些事件？", entity, entity_id=entity)
        for event in graph["events"]:
            with self.subTest(event=event["id"]):
                check(event["code"] + "前后发生过哪些事件？", event["id"])
        self.assertEqual(examples(db), EXAMPLES)
        for item in EXAMPLES:
            with self.subTest(example=item):
                check(item["question"])


@unittest.skipUnless(DEFAULT_DB.is_file(), "local two-session graph unavailable")
class ParkQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Both the original 17-place and consolidated 9-place snapshots are in use.
        with Memory(DEFAULT_DB) as memory:
            cls.consolidated = memory.db.execute("SELECT count(*) FROM nodes WHERE kind='Place'").fetchone()[0] == 9

    def test_consolidated_object_handles_resolve_without_renumbering(self):
        with Memory(DEFAULT_DB) as memory:
            row = memory.db.execute("SELECT value FROM metadata WHERE key='history_physical'").fetchone()
            if not row:
                self.skipTest("graph predates the history projection")
            aliases = json.loads(row[0])["aliases"]
            live = {ref for ref, in memory.db.execute(
                "SELECT DISTINCT entity_id FROM nodes WHERE kind='Observation' AND entity_id IS NOT NULL"
            )}
        self.assertFalse(live & aliases.keys())
        slots = {ref: f"O{i:03d}" for i, ref in enumerate(sorted(live | aliases.keys()), 1)}
        for old, primary in aliases.items():
            with self.subTest(old=old):
                self.assertIn(primary, live)
                self.assertIn(slots[primary], codes(ask(slots[old] + "关联了哪些事件？")))

    def test_examples_repeat_across_conversation(self):
        self.assertGreaterEqual(len(EXAMPLES), 16)
        self.assertEqual(len({item["category"] for item in EXAMPLES}), 4)
        context = {}
        for item in EXAMPLES:
            with self.subTest(item=item):
                q = item["question"]
                result = ask(q, context)
                self.assertEqual(result["status"], "ok")
                self.assertEqual(codes(result), codes(ask(q)))
                self.assertTrue(result["citations"])
                self.assertTrue(result["actions"])
                for citation in result["citations"]:
                    self.assertIn(citation["kind"], ["Episode", "Observation"])
                    self.assertTrue(citation["evidence_refs"])
                    self.assertTrue(all((PROJECT / ref).is_file() for ref in citation["evidence_refs"]))
                context = json.loads(json.dumps(result))["context"]

    def test_place_and_date(self):
        first = ask("08-27 玻璃门入口发生过什么？")
        expected = ["E42", "E43", "E44", "E45", "E67"]
        if self.consolidated:
            expected.insert(-1, "E46")
        self.assertEqual(codes(first), expected)
        self.assertEqual(codes(ask("第 2 次巡逻玻璃门入口有哪些事件？")), expected)
        self.assertEqual(ask("第 30 次巡逻玻璃门入口有哪些事件？")["status"], "empty")
        for c in first["citations"]:
            self.assertEqual(c["status_label"], "已复核" if c["code"] == "E46" else "待核")
            self.assertRegex(c["time_label"], r"^第 2 次巡逻 · 2026-08-27 15:\d{2}:\d{2}$")
        follow = ask("这里有什么物体？", first["context"])
        with Memory(DEFAULT_DB) as memory:
            entrance = memory.place_history("玻璃门入口", "20260827_151638")["history"][0]
        self.assertEqual(len(follow["citations"]), min(24, len({r["entity_id"] for r in entrance["objects"]})))
        self.assertTrue(all(c["session_id"] == "20260827_151638" for c in follow["citations"]))
        if self.consolidated:
            self.assertEqual(codes(ask("第六个区域的事件")), ["E17", "E18", "E36", "E62", "E63", "E64"])
            self.assertEqual(codes(ask("P06 08-27 的事件")), ["E62", "E63", "E64"])
        else:
            self.assertEqual(codes(ask("第十二个区域的事件")), ["E18", "E36", "E63", "E64"])
            self.assertEqual(codes(ask("P12 08-27 的事件")), ["E63", "E64"])
        self.assertEqual(codes(ask(("区域09" if self.consolidated else "区域16") + "有人坐过长椅吗？")), ["E22", "E37", "E38"])
        self.assertEqual(ask("区域13发生了什么")["status"], "empty")
        self.assertEqual(ask("西门的事件")["status"], "empty")
        self.assertEqual(ask("8月13日有大巴吗")["status"], "empty")

    def test_reviewed_chair_and_table_queries(self):
        with Memory(DEFAULT_DB) as memory:
            entrance = memory.place_history("玻璃门入口", "20260827_151638")["history"][0]
        if not any("furniture_review" in r["attributes"] for r in entrance["objects"]):
            self.skipTest("local graph predates furniture review")
        chair = ask("08-27 黑色办公椅在哪里？")
        table = ask("08-27 区域01的折叠桌直接关联哪些事件？")
        self.assertEqual([r["attributes"]["name"] for r in chair["citations"]], ["黑色办公椅"])
        self.assertEqual([r["attributes"]["name"] for r in table["citations"]], ["折叠桌"])
        self.assertIn("没有", table["answer"])
        self.assertNotEqual(chair["context"]["object_id"], table["context"]["object_id"])

    def test_place_objects_and_events_in_one_question(self):
        area = "06" if self.consolidated else "12"
        result = ask(f"8月27日地区{area}有哪些物体，发生过什么事件？")
        self.assertEqual(result["intent"], "place_summary")
        self.assertIn("13 个单体" if self.consolidated else "8 个单体", result["answer"])
        self.assertIn("大巴", result["answer"])
        events = ["E62", "E63", "E64"] if self.consolidated else ["E63", "E64"]
        self.assertEqual([v for v in codes(result) if v.startswith("E")], events)
        self.assertIn("O217", codes(result))
        which = "第二条" if self.consolidated else "第一条"
        self.assertIn("O217", codes(ask(which + "关联了哪些物体？", result["context"])))
        self.assertEqual(ask(("区域07" if self.consolidated else "区域13") + "有啥物体和发生过啥事件")["status"], "ok")

    def test_temporal_order_not_row_order(self):
        a = ask("推车移动前后发生过哪些事？")
        self.assertEqual(codes(a), ["E26", "E24", "E25", "E27", "E28"])
        self.assertEqual(
            [c["relation"] for c in a["citations"]], ["中心事件", "之前", "时间重叠", "时间重叠", "之后"]
        )
        self.assertIn("P06", {t["tool"] for t in a["actions"]})
        self.assertEqual(codes(ask("E41之后发生了什么")), ["E41"])
        self.assertEqual(codes(ask("E42之前发生了什么")), ["E42"])
        self.assertEqual(codes(ask("E63前后10秒有哪些事件")), ["E63"])
        expected = ["E63", "E62", "E64"] if self.consolidated else ["E63", "E64"]
        self.assertEqual(codes(ask("E63前后有哪些同一区域的事件")), expected)

    def test_explicit_links_and_direction(self):
        for number in ("E50", "E60"):
            result = ask(f"{number}的关联物体")
            self.assertIn("P11", {s["tool"] for s in result["actions"]})
            old, new = result["citations"][1:]
            self.assertEqual(old["relation"], "替换前物体")
            self.assertEqual(new["relation"], "替换后物体")
            self.assertNotEqual(old["entity_id"], new["entity_id"])
            for obj in [old, new]:
                self.assertIn(number, codes(ask("08-27 " + obj["code"] + "有哪些直接关联的事件")))
        # E26 has both INVOLVES and INTERACTED_WITH to this one entity.
        self.assertEqual(codes(ask("E26涉及哪些物体？")), ["E26", "O081"])
        carts = ask("区域01的手推车和哪些事件有关？")
        if self.consolidated:
            self.assertEqual([c["code"] for c in carts["choices"]], ["O081", "O083"])
            carts = ask("O081", carts["context"])
        self.assertEqual(codes(carts), ["O081", "E26", "E25"])
        self.assertEqual(codes(ask("O081直接关联哪些事件？")), ["O081", "E26"])

    def test_near_not_direct(self):
        a = ask("E04关联哪些物体？")
        self.assertEqual(a["citations"][1]["relation"], "仅空间邻近")
        self.assertIn("没有", ask("O014直接关联哪些事件？")["answer"])
        self.assertEqual(ask("E04直接关联哪些物体？")["status"], "empty")
        nearby = ask("E04附近5米内有哪些物体")
        self.assertIn("P03", {s["tool"] for s in nearby["actions"]})
        for ref in nearby["citations"][1:]:
            self.assertLessEqual(ref["distance_m"], 5)
            self.assertEqual(ref["session_id"], nearby["citations"][0]["session_id"])

    def test_disambiguation_and_followups(self):
        options = ask("换车前后发生了什么？")
        self.assertEqual(options["status"], "ambiguous")
        self.assertEqual([c["code"] for c in options["choices"]], ["E50", "E60"])
        self.assertEqual(codes(ask("第二个", options["context"])), codes(ask("E60前后发生了什么")))
        places = ask("停车区有哪些事件" if self.consolidated else "入口有哪些事件")
        self.assertEqual(places["status"], "ambiguous")
        if self.consolidated:
            self.assertEqual(codes(ask("P05", places["context"])), codes(ask("区域05有哪些事件")))
            lst = ask("区域06发生过哪些事件")
            event = ask("第五条前后发生了什么？", lst["context"])
        else:
            self.assertEqual(codes(ask("P17", places["context"])), ["E24", "E39"])
            lst = ask("区域12发生过哪些事件")
            event = ask("第三条前后发生了什么？", lst["context"])
        self.assertEqual(codes(event), ["E63", "E62", "E64"])
        obj = ask("这件事关联了哪些物体？", event["context"])
        self.assertEqual(codes(obj), ["E63", "O217"])
        self.assertEqual(codes(ask("这个物体关联哪些事件", obj["context"])), ["O217", "E63"])

    def test_keyword_and_changes(self):
        q = ask("有哪些事件提到“手推车”？")
        self.assertEqual(codes(q), ["E03", "E26"])
        self.assertIn("P07", {s["tool"] for s in q["actions"]})
        self.assertEqual(codes(ask("哪里有变化？")), ["E46", "E50", "E60", "E63"])


if __name__ == "__main__":
    unittest.main()
