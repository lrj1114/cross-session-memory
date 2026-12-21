"""Exercise the feedback workflow against an isolated log and the real read-only graph."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent / "web"))
from qa_service import DB, QAService


@unittest.skipUnless(DB.is_file(), "needs the local two-period reference graph")
class Feedback(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.qa = QAService(DB, Path(folder.name) / "qa.sqlite3")

    def test_error_history(self):
        first = self.qa.ask({"question": "大巴新增前后发生了什么？"})
        self.assertTrue(first["citations"])
        self.assertTrue(self.qa.evidence(first["id"], 0, 0).is_file())
        q = {"parent": first["id"], "question": "这个事件关联了哪些物体？"}
        x = self.qa.ask(q)
        bad = {
            "id": x["id"],
            "status": "error",
            "category": "relation",
            "note": "需要核对",
            "correction": "测试用建议",
        }
        self.qa.review(bad)
        self.assertEqual(self.qa.errors()[0]["answer_id"], x["id"])
        self.assertEqual(x["answer"], self.qa.fetch(x["id"])["answer"])
        other = self.qa.ask({"question": q["question"]})
        self.assertNotIn("human_suggestion", other)
        replay = self.qa.ask({"replay": x["id"]})
        self.assertEqual(replay["human_suggestion"], bad["correction"])
        self.assertEqual(replay["answer"], x["answer"])
        self.qa.review({"id": x["id"], "status": "resolved"})
        self.assertFalse(self.qa.errors())
        with self.qa.connect() as con:
            self.assertEqual(con.execute("SELECT count(*) FROM feedback").fetchone()[0], 2)

    def test_boundaries(self):
        for data in [
            {"question": " "},
            {"question": "abc", "parent": "absent"},
            {"question": "abc", "place_id": "fake"},
            {"question": "abc", "place_id": "place:map_v1:999"},
            {"question": "abc", "entity_id": "place:map_v1:001"},
            {"question": "abc", "session_id": "20261231_120000"},
            {"image": "data:image/png;base64,AAAA"},
            {"image": "data:text/html;base64,AAAA"},
            {"image": "http://localhost/image.jpg"},
        ]:
            with self.assertRaises(ValueError):
                self.qa.ask(data)
        with self.assertRaises(ValueError):
            self.qa.review({"id": "absent", "status": "error", "category": "bogus"})
        with self.assertRaises(ValueError):
            self.qa.evidence("absent", -1, 0)
        with self.assertRaises(ValueError):
            QAService(DB, DB)

    def test_map_scope(self):
        first = self.qa.ask({"question": "大巴新增关联了哪些物体？"})
        bus = first["citations"][1]
        r = self.qa.ask(
            {
                "parent": first["id"],
                "question": "有哪些事件记录？",
                "place_id": "place:map_v1:001",
                "session_id": bus["session_id"],
            }
        )
        expected = self.qa.ask({"question": "8月27日玻璃门入口发生过哪些事件？"})
        self.assertEqual(r["citations"], expected["citations"])
        self.assertTrue(r["citations"])
        self.assertTrue(
            all(
                e["place_id"] == "place:map_v1:001" and e["session_id"] == bus["session_id"]
                for e in r["citations"]
            )
        )
        picked = self.qa.ask({"parent": r["id"], "entity_id": bus["entity_id"]})
        self.assertEqual(picked["context"]["object_id"], bus["entity_id"])
        self.assertEqual(picked["citations"][0]["id"], bus["id"])
        self.assertEqual(picked["citations"][1]["id"], first["citations"][0]["id"])
        follow = self.qa.ask({"parent": picked["id"], "question": "这件事关联了哪些物体？"})
        self.assertEqual(follow["citations"], first["citations"])
        self.assertEqual(self.qa.ask({"replay": picked["id"]})["answer"], picked["answer"])
        nearby = self.qa.ask({"entity_id": bus["entity_id"], "question": "它附近10米内有哪些物体？"})
        self.assertEqual(nearby["intent"], "nearby_objects")
        self.assertGreater(len(nearby["citations"]), 1)
        for item in nearby["citations"][1:]:
            self.assertNotEqual(item["entity_id"], bus["entity_id"])
            self.assertEqual(item["session_id"], bus["session_id"])
            self.assertLessEqual(item["distance_m"], 10)

    def test_old_map_and_replay_cannot_resolve_renumbered_targets(self):
        old = self.qa.ask({"question": "E26 前后发生过什么？"})
        with patch.object(self.qa, "snapshot", return_value="1" * 64):
            for payload in (
                {"question": old["question"], "snapshot": old["snapshot"]},
                {"replay": old["id"]},
                {"question": "这个事件关联哪些物体？", "parent": old["id"]},
            ):
                with self.assertRaises(ValueError):
                    self.qa.ask(payload)
        self.assertEqual(self.qa.fetch(old["id"])["answer"], old["answer"])

    def test_image_choices_and_replay(self):
        # Isolate the conversational logic. The browser exercise with --with-image
        # also runs the local encoder on an actual cited frame.
        source = self.qa.ask({"question": "大巴新增关联了哪些物体？"})
        event, bus = source["citations"]
        matches = [{"id": row["id"], "kind": row["kind"], "similarity": 0.8} for row in (event, bus)]
        result = {"model": "test", "count": 2, "matches": matches}
        data = {"image": "data:image/jpeg;base64,AA==", "question": "有哪些关联事件？"}
        with patch.object(self.qa.images, "match", return_value=result) as search:
            response = self.qa.ask(data)
            self.assertEqual(response["status"], "ambiguous")
            self.assertEqual([r["id"] for r in response["citations"]], [event["id"], bus["id"]])
            follow = self.qa.ask({"parent": response["id"], "question": "第二个"})
            self.assertEqual(follow["citations"][0]["id"], bus["id"])
            self.assertEqual(follow["citations"][1]["id"], event["id"])
            matches[0]["similarity"] = 0.99
            answer = self.qa.ask({"image": data["image"], "place_id": event["place_id"]})
            self.assertEqual(search.call_args.args[-1], {"place_id": event["place_id"]})
            self.assertEqual(answer["status"], "ok")
            self.assertIn("余弦相似度", answer["answer"])
            self.assertEqual(self.qa.ask({"replay": answer["id"]})["answer"], answer["answer"])
            self.assertEqual(search.call_count, 2)
            result["matches"] = []
            self.assertEqual(self.qa.ask(data)["status"], "empty")
        with self.qa.connect() as con:
            for row in con.execute("SELECT input, result, question FROM answers"):
                self.assertNotIn("data:image", "".join(row))
