"""A parking zone is independent of track count, vehicle identity and event history."""

import json
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from build_multi_memory import MultiSessionBuilder
from current_state import index_state
from two_wheeler_parking import (
    CLASS,
    index_parking,
    parking_inventory,
    parking_observations,
    save_parking,
)
from vlm_qa import VLMQAAgent
from web.qa_map import build_map

BOXES = [[10, 10, 50, 70], [55, 10, 95, 70], [100, 10, 140, 70]]


def stream(frames, boxes=BOXES):
    return [
        json.dumps(
            {
                "frame_index": f,
                "vehicles": [
                    {"class_name": "motorcycle", "bbox_xyxy": b, "confidence": 0.8}
                    for b in boxes
                ],
            }
        )
        for f in frames
    ]


def tracks():
    return [
        {
            "track_id": i + 1,
            "class_name": "motorcycle",
            "motion_state": "parked",
            "position_m": [i, 0, 0],
            "best_frame": 0,
            "best_box": b,
            "observations": [
                {"frame_idx": f, "box": b, "class_name": "motorcycle"} for f in range(3)
            ],
        }
        for i, b in enumerate(BOXES[:2])
    ]


class ParkingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.path = self.dir / "qa.sqlite3"
        self.db = sqlite3.connect(self.path)
        self.addCleanup(self.db.close)
        self.db.executescript(
            Path(__file__).with_name("retrieval_schema.sql").read_text()
        )
        self.db.execute(
            "CREATE TABLE sessions (session_id TEXT,seq_no INTEGER,metadata_json TEXT)"
        )
        self.db.execute(
            "CREATE TABLE session_poses (session_id TEXT,frame_idx INTEGER,pose TEXT)"
        )

    def test_candidate_needs_repeated_parked_tracks_and_nonoverlapping_boxes(self):
        rows = parking_observations(tracks(), stream(range(3)))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["box"], [10, 10, 140, 70])
        self.assertEqual(rows[0]["track_ids"], [1, 2])
        self.assertFalse(parking_observations(tracks(), stream(range(2))))
        self.assertFalse(
            parking_observations(tracks(), stream(range(3), BOXES[:2] + [BOXES[1]]))
        )
        moving = tracks()
        moving[0]["motion_state"] = "moving"
        self.assertFalse(parking_observations(moving, stream(range(5))))
        distant = tracks()
        distant[1]["position_m"] = [30, 10, 0]
        self.assertFalse(parking_observations(distant, stream(range(3))))

    def test_depth_only_shelter_requires_stationary_reprojections(self):
        (self.dir / "depth").mkdir()
        (self.dir / "camera_info.json").write_text(
            json.dumps({"intrinsics": [[100, 0, 80], [0, 100, 50], [0, 0, 1]]})
        )
        frames = range(0, 20, 5)
        for f in frames:
            np.save(
                self.dir / "depth" / f"{f:06d}.npy", np.ones((80, 160), dtype=float) * 3
            )
            self.db.execute(
                "INSERT INTO session_poses VALUES(?,?,?)",
                ("s", f, json.dumps(np.eye(4).tolist())),
            )

        def rows():
            return parking_observations([], stream(frames), (self.db, "s", self.dir))

        self.assertEqual(rows()[0]["track_ids"], [])
        self.db.execute(
            "UPDATE session_poses SET pose=json_set(pose,'$[1][3]',frame_idx)"
        )
        self.assertFalse(rows())
        self.db.execute("UPDATE session_poses SET pose=NULL")
        self.assertFalse(rows())

    def test_index_revisit_evidence_and_current_count(self):
        index = SimpleNamespace(locate=lambda pos: {"place_id": "place:001"})
        builder = MultiSessionBuilder(self.db, index, {})
        builder.add(
            "place:001",
            "Place",
            [0, 0, 0],
            "路边",
            [],
            place={"name": "路边", "position_m": [0, 0, 0], "aliases": []},
        )
        review = {
            "session_id": "3",
            "inputs": {"1": [0, BOXES[0]], "2": [0, BOXES[1]]},
            "correction": {"mixed_ids": [2], "split_boxes": {"2": BOXES[1:]}},
        }
        for n in range(1, 4):
            sid = str(n)
            self.db.execute(
                "INSERT INTO recordings VALUES(?,?,?,?)",
                (sid, n, f"2025-05-0{n}T08:00:00+08:00", "v1"),
            )
            self.db.execute("INSERT INTO sessions VALUES(?,?,?)", (sid, n, "{}"))
            builder.rgb_dirs[sid] = self.dir
            builder.times[sid] = [1746057600 + 86400 * n]
            (self.dir / "000000.png").touch()
            t = tracks()
            if n == 2:
                for row in t:
                    row["position_m"][0] += 20
            save_parking(self.db, sid, t, stream(range(3)), review if n == 3 else None)
        index_parking(builder, self.db)
        index_state(self.db)
        self.db.commit()
        self.assertEqual(
            sorted(g["visit_count"] for g in parking_inventory(self.path)), [1, 2]
        )
        graph = build_map(self.path, "demo")
        self.assertEqual(len(graph["current_parking"]), 1)
        self.assertFalse(graph["current_objects"])
        with VLMQAAgent(self.path) as agent:
            result = agent.ask("第3期摩托车 #2 是什么情况？")
            self.assertIn("包含多辆车", result["answer"])
            self.assertEqual(len(result["citations"]), 1)
            self.assertIn("2 处", agent.ask("历史上有几处两轮车停车区？")["answer"])
            agg = agent._mem.aggregate_memory
            self.assertEqual(
                agg("count", collection="observations", class_name=CLASS)[
                    "unique_entity_count"
                ],
                1,
            )
            self.assertEqual(
                agg("count", collection="observations", session_ids=["1", "2"])[
                    "unique_entity_count"
                ],
                0,
            )
        with self.assertRaises(ValueError):
            save_parking(self.db, "2", tracks(), stream(range(3)), review)
