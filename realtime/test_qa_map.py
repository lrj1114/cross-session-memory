"""Regression checks for the read-only QA map and citation linkage."""

import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from build_memory import Builder, edge
from park_qa import ask
from places import PlaceIndex
from smoke_demo import ENTITY_ID, EPISODE_ID, SESSIONS, START, build_demo
from web.qa_map import build_map


class MapData(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "demo.sqlite3"
        build_demo(self.path)

    def test_read_only_clock_and_scope(self):
        before = self.path.read_bytes()
        data = build_map(self.path, "sample")
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(data["snapshot"], "sample")
        self.assertEqual([s["route"] for s in data["sessions"]], [[], []])
        self.assertEqual(data["places"][0]["polygon_xy"][0], [-5, -5])
        # The demo's 22:13 UTC is already the following day at the park.
        self.assertEqual(data["sessions"][0]["date"], "2023-11-15")
        (event,) = data["events"]
        self.assertEqual((event["seq_no"], event["date"], event["time"]), (2, "2023-11-16", "06:13:20"))
        self.assertEqual(event["links"][0]["entity_id"], ENTITY_ID)
        self.assertEqual([r["code"] for r in data["observations"]], ["O001", "O001"])
        self.assertNotIn("evidence_refs", json.dumps(data, allow_nan=False))

    def test_routes_outside_event_and_graph_priority(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            place = json.loads(db.execute("SELECT attributes FROM nodes WHERE kind='Place'").fetchone()[0])
            builder = Builder(db, PlaceIndex([place["place"]]))
            for i, sid, offset in [(1, SESSIONS[0], 2), (2, SESSIONS[1], 3), (3, SESSIONS[0], 1)]:
                t = START + offset
                builder.add(f"view:{i}", "View", [i, i, 0], "", [], sid=sid, start=t, end=t)
            builder.add(
                "outside",
                "Episode",
                [50, 50, 0],
                "区外事件",
                ["local/path.jpg"],
                sid=SESSIONS[0],
                start=START,
                end=START + 1,
                status="pending",
            )
            edge(db, "outside", ENTITY_ID, "NEAR", SESSIONS[0])
            for rel in ("NEAR", "INTERACTED_WITH"):
                edge(db, EPISODE_ID, ENTITY_ID, rel, SESSIONS[1])
            # Retired slots must be kept even if no observation has the old ID.
            aliases = json.dumps({"aliases": {"entity:demo:aaa": ENTITY_ID}})
            db.execute("INSERT INTO metadata VALUES ('history_physical',?)", (aliases,))
        data = build_map(self.path, "modified")
        self.assertEqual([s["route"] for s in data["sessions"]], [[[3, 3], [1, 1]], [[2, 2]]])
        outside, inside = data["events"]
        self.assertIsNone(outside["place_id"])
        self.assertEqual((outside["x"], outside["y"], outside["status_label"]), (50, 50, "待核"))
        self.assertEqual(outside["links"][0]["relation"], "NEAR")
        self.assertEqual([link["relation"] for link in inside["links"]], ["INTERACTED_WITH"])
        self.assertNotIn("local/path.jpg", json.dumps(data))
        self.assertEqual([r["code"] for r in data["observations"]], ["O002", "O002"])
        self.check_citations(data, self.path, "E02关联哪些物体？")

    def check_citations(self, data, path, prompt):
        records = {r["id"]: r for r in data["events"] + data["observations"]}
        citations = ask(prompt, db_path=path)["citations"]
        self.assertTrue(citations)
        for ref in citations:
            for key in ("code", "session_id", "place_id", "x", "y", "status_label"):
                self.assertEqual(records[ref["id"]][key], ref[key])

    def test_available_park_snapshots(self):
        runs = Path(__file__).resolve().parent / "runs"
        paths = [runs / f"memory-{v}.sqlite3" for v in ("v4", "v41", "v42")]
        paths = [p for p in paths if p.is_file()]
        if not paths:
            self.skipTest("requires a local park graph")
        for path in paths:
            with self.subTest(db=path.name):
                data = build_map(path, path.name)
                with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
                    counts = dict(db.execute("SELECT kind, count(*) FROM nodes GROUP BY kind"))
                self.assertEqual(sum(len(s["route"]) for s in data["sessions"]), counts["View"])
                for key, kind in (
                    ("places", "Place"),
                    ("events", "Episode"),
                    ("observations", "Observation"),
                    ("groups", "GroupObservation"),
                ):
                    self.assertEqual(len(data[key]), counts.get(kind, 0))
                for event in data["events"]:
                    if event["change_type"] == "replaced":
                        self.assertEqual(
                            [link["label"] for link in event["links"] if link["relation"] != "NEAR"],
                            ["替换前物体", "替换后物体"],
                        )
                for group in data["groups"]:
                    self.assertIsNone(group["code"])
                    self.assertEqual(group["status_label"], "预测组")
                self.check_citations(data, path, "大巴新增事件关联了哪些物体？")
                self.check_citations(data, path, "玻璃门入口发生过什么？")
