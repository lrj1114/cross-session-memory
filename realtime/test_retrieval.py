"""Retrieval contract checks and optional real two-recording evidence checks."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from build_memory import HERE, LEDGER, P2, PROJECT, build
from evaluate_realtime import match_changes
from places import FREE_SPACE, MANIFEST
from retrieval import Memory
from smoke_demo import build_demo, check_demo

V3_RUN = HERE / "runs/full-0827-v3"


class Retrieval(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        inputs = (LEDGER, FREE_SPACE, MANIFEST, *(V3_RUN / file for file in (
            "poses.ndjson", "alerts.json", "tracks.json",
        )))
        if not all(path.is_file() for path in inputs):
            raise unittest.SkipTest("real v3 replay and reviewed map assets are unavailable")
        work = tempfile.TemporaryDirectory()
        cls.addClassCleanup(work.cleanup)
        out = Path(work.name) / "graph.sqlite3"
        build(LEDGER, {P2: V3_RUN}, out)
        cls.m = Memory(out)
        cls.addClassCleanup(cls.m.db.close)

    def test_sets_are_not_just_first_page(self):
        result = self.m.call(
            "P02",
            {"field": "class_name", "value": "object_change"},
            {"collection": "episodes"},
            {"mode": "collection", "limit": 1},
        )
        self.assertEqual(result["matched_count"], 4)
        self.assertEqual(len(result["records"]), 1)
        subset = self.m.call(
            "P06",
            {"start_s": 1787815072, "end_s": 1787815700},
            {"result_set_id": result["result_set_id"]},
            {"offset": 1, "fields": ["text"]},
        )
        self.assertEqual(subset["matched_count"], 4)
        self.assertEqual(len(subset["records"]), 3)
        self.assertEqual(set(subset["records"][0]), {"id", "text"})
        r = self.m.call("P01", {}, {"record_type": "Episode", "record_refs": [subset["records"][0]["id"]]})
        self.assertTrue(r["evidence_refs"])
        self.assertEqual(self.m.call("P01", {"ids": []}, {"collection": "episodes"})["matched_count"], 0)

    def test_radius_polygon_yaw(self):
        v = self.m.call("P01", {}, {"collection": "views"})["records"][0]
        center = v["position_m"]
        pose = self.m.call(
            "P05",
            {"center": center, "radius_m": 0, "yaw_deg": v["yaw_deg"] + 360, "tolerance_deg": 0.001},
            {"collection": "views"},
        )
        self.assertIn(v["id"], [x["id"] for x in pose["records"]])
        a = self.m.call("P03", {"center": [0, 0], "radius_m": 10}, {"collection": "episodes"})
        b = self.m.call(
            "P04", {"polygon_xy": [[-10, -10], [10, -10], [10, 10], [-10, 10]]}, {"collection": "episodes"}
        )
        self.assertGreaterEqual(b["matched_count"], a["matched_count"])
        self.assertGreater(a["matched_count"], 0)
        self.assertTrue(all(r["distance_m"] <= 10 for r in a["records"]))

    def test_text_temporal_and_graph(self):
        for text in ["大巴", "蓝色手推车", '_"']:
            found = self.m.call("P07", {"text": text}, {"collection": "episodes"})
            self.assertEqual(found["matched_count"] > 0, text != '_"')
            for r in found["records"]:
                self.assertIn(text, r["text"])
        x = self.m.call("P07", {"text": "大巴"}, {"collection": "episodes"})["records"][0]
        edges = self.m.call(
            "P11", {"start_refs": [x["id"]], "relation": "AT_PLACE"}, {"collection": "relations"}
        )
        self.assertEqual(edges["records"][0]["dst"], x["place_id"])
        back = self.m.call(
            "P11",
            {"start_refs": [x["place_id"]], "relation": "AT_PLACE", "direction": "in"},
            {"record_refs": [edges["records"][0]["id"]], "record_type": "Relation"},
        )
        self.assertEqual(back["records"][0]["src"], x["id"])
        empty = self.m.call("P06", {"start_s": 0, "end_s": 1}, {"collection": "observations"})
        self.assertFalse(empty["records"])

    def test_place_history(self):
        self.assertEqual(self.m.place_history("长椅")["status"], "ambiguous")
        self.assertEqual(self.m.place_history([500, 0])["status"], "unknown")
        p = self.m.place_history("玻璃门入口")
        self.assertEqual(len(p["history"]), 2)
        self.assertNotIn("tracks", p["history"][1])
        self.assertTrue(p["history"][1]["coverage"]["frames"])
        self.assertEqual(len(self.m.place_history("区域11", P2, True)["history"]), 1)
        bench = self.m.place_history("区域11")["history"][0]
        self.assertIn("event:ep:008688-008831", {e["id"] for e in bench["episodes"]})
        bus = self.m.place_history("出口指示牌路段", P2)
        self.assertEqual(bus["place"]["place_id"], "place:map_v1:008")
        self.assertTrue(any(
            e["attributes"]["change_type"] == "appeared" and "大巴" in e["text"]
            for e in bus["history"][0]["episodes"]
        ))
        seen = []
        for (place,) in self.m.db.execute("SELECT id FROM nodes WHERE kind='Place'"):
            for row in self.m.place_history(place)["history"]:
                seen += [e["id"] for e in row["episodes"]]
                self.assertEqual(len(row["objects"]), len({r["entity_id"] for r in row["objects"]}))
                for obj in row["objects"]:
                    self.assertTrue(obj["evidence_refs"] and (PROJECT / obj["evidence_refs"][0]).is_file())
        self.assertEqual(len(seen), len(set(seen)))
        # The 67 source records include two consecutive slices on the same bench.
        self.assertEqual(len(seen), 66)
        self.assertNotIn("event:ep:008832-008929", seen)
        merged = self.m.db.execute(
            "SELECT attributes,evidence_refs FROM nodes WHERE id='event:ep:008688-008831'"
        ).fetchone()
        self.assertEqual(json.loads(merged["attributes"])["frame_end"], 8929)
        self.assertEqual(len(json.loads(merged["evidence_refs"])), 6)
        for d in ["rejected_background", "superseded_by_independent_sign_review"]:
            self.assertEqual(
                self.m.call("P02", {"field": "decision", "value": d}, {"collection": "observations"})[
                    "matched_count"
                ],
                0,
            )

    def test_event_projection_keeps_qa_handles(self):
        from park_qa import _Question

        projection = json.loads(self.m.db.execute(
            "SELECT value FROM metadata WHERE key='event_projection'"
        ).fetchone()[0])
        old = "event:ep:008832-008929"
        kept = "event:ep:008688-008831"
        q = _Question(self.m, {"event_id": old})
        self.assertEqual(q.prev["event_id"], kept)
        for number, ref in enumerate(projection["slots"], 1):
            self.assertEqual(q.ids[f"E{number:02d}"], kept if ref == old else ref)
        self.assertNotIn(old, q.codes)

    def test_bad_scope_and_fields(self):
        for s in [
            {"collection": "episodes", "record_type": "Episode"},
            {"result_set_id": "expired"},
            {"record_type": "View", "record_refs": ["place:map_v1:001"]},
        ]:
            with self.assertRaises(ValueError):
                self.m.call("P01", {}, s)
        for opt in [{"limit": -1}, {"sort": "bogus"}, {"mode": "random"}]:
            with self.assertRaises(ValueError):
                self.m.call("P01", {}, {"collection": "places"}, opt)
        with self.assertRaises(ValueError):
            self.m.call("P02", {"field": "made_up", "value": 0}, {"collection": "episodes"})
        with self.assertRaises(ValueError):
            self.m.call("P09", {"path": "missing.png"}, {"collection": "observations"})


class PortableRetrieval(unittest.TestCase):
    def test_synthetic_database_through_cli(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "demo.sqlite3"
            build_demo(path)
            check_demo(path)

    def test_changes_cannot_count_wrong_vehicle_or_reuse_an_alert(self):
        g = {
            "pos": np.zeros(3),
            "class_name": "car",
            "change_type": "replaced",
            "entity_id": "old",
            "event_id": "a",
            "summary_zh": "x",
        }
        rec = {"position_m": [0, 0, 0], "class_name": "car", "change_type": "replaced", "entity_id": "old"}
        alerts = {
            "tier2_confirmed": [
                dict(rec, entity_id="wrong"),
                dict(rec, change_type="appeared"),
                dict(rec, class_name="bus"),
            ],
            "rejected_or_pending": [rec],
        }
        hits, _ = match_changes([g, dict(g, event_id="b")], alerts)
        self.assertEqual(sum(h["candidate_detected"] for h in hits), 1)
        self.assertFalse(any(h["vlm_confirmed"] for h in hits))
        self.assertFalse(
            match_changes([g], {"tier2_confirmed": [], "rejected_or_pending": []})[0][0]["candidate_detected"]
        )


if __name__ == "__main__":
    unittest.main()
