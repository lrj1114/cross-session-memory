"""CPU checks for accepted extensions, ledger protection, trajectory coverage and the web QA route."""

import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import patch

from area_events import persist_area_events, save_area_events, save_session_poses
from incremental_map import sync_events
from online_updater import init_memory_db
from park_qa import ask
from places import PlaceIndex
from retrieval import Memory
from retrieval_v2 import MemoryV2
from sync_exploration import sync, verify
from web.qa_map import build_map
from workspace_paths import HERE

sys.path.insert(0, str(HERE / "web"))
from qa_service import QAService

BASE = 1_700_000_000
IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]


def event(sid, index=1, status="confirmed"):
    return {
        "event_id": f"new_area:{sid}:000001",
        "session_id": sid,
        "event_type": "new_area",
        "event_time_s": BASE + index * 10 + 1,
        "summary_zh": "新区域证据",
        "position_m": [10, 0, 0],
        "evidence_paths": ["sample.jpg"],
        "human_review": "pending",
        "metadata": {
            "area_id": "area:B",
            "status": status,
            "frame_start": 1,
            "frame_end": 1,
            "frame_idx": 1,
            "confirmed_at_frame": 3,
            "parent_revision": "map_v1" if index == 1 else "v2",
            "timestamp_end": BASE + index * 10 + 1,
            "map_revision": "v2",
        },
    }


def pose(idx, x):
    if x is None:
        return {"frame_idx": idx, "status": "unlocalized", "pose": None}
    return {
        "frame_idx": idx,
        "status": "localized",
        "method": "map_global_reloc",
        "pose": [[1, 0, 0, x], *IDENTITY[1:]],
    }


class AreaLedger(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.folder = Path(root.name)
        self.source = self.folder / "history.sqlite3"
        self.out = self.folder / "out"
        self.qa = self.out / "memory.sqlite3"
        self.runs = self.folder / "runs"
        self.runs.mkdir()
        self.ids = ["first", "second", "third"]
        (self.folder / "map_index").mkdir()
        (self.folder / "map_index/manifest.json").write_text(
            json.dumps({"source_session": self.ids[0], "map_version": "map_v1"})
        )
        (self.folder / "backup").mkdir()
        for name in ("backup/schema.sql", "retrieval_schema.sql"):
            (self.folder / name).write_bytes((HERE / name).read_bytes())
        for source in ("sync_exploration.HERE", "build_multi_memory.HERE"):
            self.enterContext(patch(source, self.folder))
        (self.runs / "all.txt").write_text("\n".join(self.ids))
        with closing(sqlite3.connect(self.source)) as db, db:
            db.executescript((HERE / "backup/schema.sql").read_text())
            for index, sid in enumerate(self.ids):
                start = datetime.fromtimestamp(BASE + 10 * index, UTC).isoformat()
                db.execute(
                    "INSERT INTO sessions VALUES(?,?,?,'map_v1','[]',0,'{}')",
                    (sid, index + 1, start),
                )
            db.execute(
                """INSERT INTO events VALUES('old','second','human_activity',NULL,'[0,0,0]','历史行走',
                                                    '[]',NULL,'pending',NULL,NULL,?, '{}')""",
                (BASE + 10,),
            )
        place = {
            "place_id": "place:map_v1:001",
            "map_version": "map_v1",
            "name": "测试区",
            "summary_zh": "测试区",
            "position_m": [0, 0, 0],
            "polygon_xy": [[-2, -2], [2, -2], [2, 2], [-2, 2]],
            "evidence_refs": [],
        }
        self.index = PlaceIndex([place])
        self.index.reference_poses = [pose(0, 0)]
        mark = patch.object(PlaceIndex, "build", return_value=self.index)
        mark.start()
        self.addCleanup(mark.stop)

    def export(self):
        for index, sid in enumerate(self.ids[1:], 1):
            live = self.runs / sid / "live"
            area = live / "exploration"
            area.mkdir(parents=True)
            times = [BASE + 10 * index + i * (0.1 if index == 1 else 1) for i in range(4)]
            (live / "runtime.json").write_text(
                json.dumps({"session_id": sid, "frames": 4, "dataset": str(live)})
            )
            (live / "timestamps.json").write_text(json.dumps(times))
            rows = [pose(i, x) for i, x in enumerate([0, 10, None, 1])]
            (live / "poses.ndjson").write_text("\n".join(map(json.dumps, rows)))
            item = event(sid, index, "confirmed" if index == 1 else "revisit")
            item["metadata"]["timestamp_end"] = item["event_time_s"] = times[1]
            (area / "sample.jpg").write_bytes(b"fixture")
            item["evidence_paths"] = [str(area / "sample.jpg")]
            item["metadata"].update(
                trajectory_path=str(live / "poses.ndjson"),
                cloud_path=str(area / "sample.pcd"),
            )
            (area / "sample.pcd").touch()
            (area / "events.json").write_text(json.dumps([item]))
            (area / "manifest.json").write_text(
                json.dumps(
                    {
                        "map_version": "map_v1",
                        "map_revision": "v2",
                        "explored_areas": [{"area_id": "area:B"}],
                    }
                )
            )
            (area / "summary.json").write_text(
                json.dumps(
                    {
                        "session_id": sid,
                        "events": [item],
                        "parent_revision": item["metadata"]["parent_revision"],
                        "revision": "v2",
                        "map_index_dir": str(area),
                    }
                )
            )

    def test_immutable_events_and_protected_activity_replay(self):
        item = event("second")
        self.assertEqual(persist_area_events(self.source, "second", [item]), 1)
        with closing(sqlite3.connect(self.source)) as db, db:
            db.execute("UPDATE events SET human_review='verified' WHERE event_type='new_area'")
            self.assertEqual(save_area_events(db, "second", [item]), 0)
            with self.assertRaises(ValueError):
                save_area_events(db, "second", [dict(item, position_m=[0, 0, 0])])
            with self.assertRaises(ValueError):
                sync_events(db, "second", {item["event_id"]: item}, [], 3)
            with self.assertRaises(ValueError):
                sync_events(db, "second", {}, [item], 3)
            with self.assertRaises(ValueError):
                save_area_events(db, "third", [item])
            with self.assertRaises(ValueError):
                save_area_events(db, "third", [event("third", status="pending")])
            self.assertEqual(
                db.execute("SELECT human_review FROM events WHERE event_type='new_area'").fetchone()[0],
                "verified",
            )

    def test_bad_timeline_and_incremental_carry_forward(self):
        with closing(sqlite3.connect(self.source)) as db, db:
            with self.assertRaises(ValueError):
                save_session_poses(db, "second", [pose(1, 0)], [1], self.folder)
            with self.assertRaises(ValueError):
                save_session_poses(db, "second", [pose(0, 1), pose(1, 2)], [1, 1], self.folder)
            save_session_poses(db, "second", [pose(0, 1), pose(1, None)], [1, 2], self.folder)
            save_area_events(db, "second", [event("second")])
        with closing(init_memory_db(self.source, self.folder / "next.sqlite3", "new", "2026-01-01", 2)) as db:
            self.assertEqual(db.execute("SELECT count(*) FROM session_poses").fetchone()[0], 2)
            self.assertEqual(
                db.execute("SELECT count(*) FROM events WHERE event_type='new_area'").fetchone()[0],
                1,
            )

    def test_isolated_sync_and_qa_with_revisit_and_gap(self):
        self.export()
        before = self.source.read_bytes()
        result = sync(self.source, self.runs, self.out)
        self.assertEqual(self.source.read_bytes(), before)
        self.assertEqual(result, verify(self.source, self.runs, self.out))
        self.assertEqual(result["area_events"], 2)
        self.assertEqual(result["routes"]["2"]["localized"], 3)
        with self.assertRaises(FileExistsError):
            sync(self.source, self.runs, self.out)
        data = build_map(self.qa, "snap")
        self.assertEqual(data["sessions"][1]["route"], [[0, 0], [10, 0], [1, 0]])
        self.assertEqual(data["sessions"][1]["route_breaks"], [2])
        self.assertEqual(data["sessions"][2]["route_breaks"], [1, 2])
        self.assertEqual(data["events"][0]["position_source"], "historical_ledger")
        self.assertIsNone(data["events"][1]["place_id"])
        self.assertEqual(data["events"][2]["name"], "新区域复访")
        service = QAService(self.qa, self.folder / "log.sqlite3")
        with patch.object(service, "_get_vlm_agent", side_effect=AssertionError):
            reply = service.ask({"question": "有哪些新区域？哪一期？"})
            self.assertIn("1 个区域", reply["answer"])
            self.assertIn("第 3 期", reply["answer"])
            self.assertEqual(
                [c["id"] for c in reply["citations"]],
                [r["id"] for r in data["events"][1:]],
            )
            self.assertIn("2 帧", service.ask({"question": "第二期走过哪些区域？"})["answer"])
            self.assertEqual(len(service.ask({"question": "第三期有哪些新区域？"})["citations"]), 1)
            self.assertEqual(ask("第 1 期发现新区域了吗？", db_path=self.qa)["status"], "empty")
        with Memory(self.qa) as memory:
            result = memory.call(
                "P02",
                {"field": "area_id", "value": "area:B"},
                {"collection": "episodes"},
            )
            self.assertEqual(result["matched_count"], 2)
        with MemoryV2(self.qa) as memory:
            result = memory.search_time_window(event_type="new_area")
            self.assertEqual([r["area_status"] for r in result["records"]], ["confirmed", "revisit"])
        (self.runs / "second/live/poses.ndjson").write_text("stale")
        with self.assertRaisesRegex(ValueError, "Route verification"):
            verify(self.source, self.runs, self.out)

    def test_incomplete_session_or_wrong_revision_does_not_publish(self):
        self.export()
        path = self.runs / "third/live/exploration/summary.json"
        data = json.loads(path.read_bytes())
        data["parent_revision"] = "incorrect"
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "parent map"):
            sync(self.source, self.runs, self.out)
        self.assertFalse(self.qa.exists())
        self.assertFalse((self.out / "ledger.sqlite3").exists())
        (self.runs / "all.txt").write_text("third\nsecond")
        with self.assertRaisesRegex(ValueError, "ordered"):
            sync(self.source, self.runs, self.out)
