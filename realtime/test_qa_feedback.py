"""Exercise the feedback workflow against an isolated log and the real read-only graph."""

import sys
import tempfile
import unittest
from pathlib import Path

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
        r = self.qa.ask(
            {
                "question": "这里发生过什么事件？",
                "place_id": "place:map_v1:012",
                "session_id": "20260827_151638",
            }
        )
        self.assertEqual(len(r["citations"]), 2)
        self.assertTrue(
            all(
                e["place_id"] == "place:map_v1:012" and e["session_id"] == "20260827_151638"
                for e in r["citations"]
            )
        )
