"""Current state must not change observation or event history."""

import json
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from current_state import fixed_anchor, index_state
from physical_memory import projected_fixed_candidates
from vlm_qa import VLMQAAgent
from web.qa_map import build_map


class CurrentStateTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "qa.sqlite3"
        self.db = sqlite3.connect(self.path)
        self.addCleanup(self.db.close)
        self.db.executescript(
            Path(__file__).with_name("retrieval_schema.sql").read_text()
        )
        for n in range(1, 4):
            self.db.execute(
                "INSERT INTO recordings VALUES(?,?,?,?)",
                (str(n), n, f"2025-05-0{n}T08:00:00+08:00", "v1"),
            )
        self.node(
            "zone",
            "Place",
            attrs={"place": {"name": "草坪", "aliases": [], "position_m": [0, 0, 0]}},
        )
        for n in (1, 2, 3):
            self.node(
                "evt" + str(n),
                "Episode",
                "object_change",
                n,
                attrs={"change_type": "appeared"},
            )

    def node(
        self, key, kind, cls=None, n=None, x=0, status="observed", eid=None, attrs=None
    ):
        ts = 1746057600 + (n - 1) * 86400 if n else None
        self.db.execute(
            "INSERT INTO nodes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                key,
                kind,
                str(n) if n else None,
                "zone" if n else None,
                cls,
                status,
                eid,
                x,
                0,
                0,
                None,
                ts,
                ts,
                cls or "",
                '["shot.png"]',
                json.dumps(attrs or {}),
            ),
        )

    def entity(
        self, key, visits, cls="bench", status="live", kind="object", pending=False
    ):
        attrs = {"mobility": "immovable", "entity_kind": kind}
        self.node(key, "Entity", cls, status=status, attrs=attrs)
        for i, (seq, x) in enumerate(visits):
            self.node(
                f"view:{key}:{i}",
                "Observation",
                cls,
                seq,
                x,
                "pending" if pending else "observed",
                key,
                dict(attrs, track_id=i + 7),
            )

    def test_one_node_many_photos_neighbours_not_merged(self):
        self.entity("entity:one", [(1, 1), (2, 1), (2, 1), (3, 8)])
        self.entity("entity:two", [(1, 1.1)])
        self.entity("entity:group", [(3, 1)], kind="group")
        self.entity("entity:pending", [(3, 3)], pending=True)
        self.entity("entity:departed", [(1, 1)], status="departed")
        self.entity("entity:old-cone", [(1, 4)], cls="traffic_cone")
        self.entity("entity:recent-cone", [(2, 3), (3, 6)], cls="traffic_cone")
        index_state(self.db)
        self.db.commit()
        graph = build_map(self.path, "example")
        objects = {r["entity_id"]: r for r in graph["current_objects"]}
        self.assertEqual(
            set(objects), {"entity:one", "entity:two", "entity:recent-cone"}
        )
        one = objects["entity:one"]
        self.assertEqual(
            (one["x"], one["visit_count"], one["id"]), (1, 3, "view:entity:one:3")
        )
        self.assertEqual(objects["entity:recent-cone"]["x"], 6)
        self.assertEqual(len(graph["observations"]), 11)
        self.assertEqual(len(graph["events"]), 3)
        with VLMQAAgent(db_path=self.path) as agent:
            a = agent.ask("地图上现在有几张长椅？")
            self.assertIn("2 张长椅", a["answer"])
            self.assertIn("本期看到 1 张", a["answer"])
            self.assertEqual(len(a["citations"]), 2)
            self.assertEqual(
                agent.ask("有几只交通锥，一共多少个？")["citations"][0]["id"],
                "view:entity:recent-cone:1",
            )
            historic = agent.ask("第 1 期有多少个路锥？")
            self.assertEqual(historic["citations"][0]["id"], "view:entity:old-cone:0")
            poly = [[0, -1], [1.05, -1], [1.05, 1], [0, 1]]
            self.assertIn(
                "1 张长椅", agent.ask("框内有几张长椅？", polygon_xy=poly)["answer"]
            )
            neither = agent.ask("第2期轨迹 #99 这张长椅有几期？")
            self.assertIn("无法唯一定位", neither["answer"])

    def test_verified_anchor_overrides_noisy_depth(self):
        self.assertEqual(
            fixed_anchor({1: ([1, 2, 3], 0), 2: ([8, 8, 8], 1), 3: ([1, 2, 3], 0)}), 2
        )

    def test_only_independent_supported_views_block_new_identity(self):
        poses = {n: np.eye(4) for n in range(6)}
        views = []
        for n, pose in poses.items():
            pose[0, 3] = n * 0.2
            views.append({"frame_idx": n, "box": [90 - 2 * n, 90, 110 - 2 * n, 110]})
        entities = {
            key: {
                "pos": np.array([x, 0, 10]),
                "class_name": "bench",
                "mobility": "immovable",
                "entity_kind": "object",
            }
            for key, x in [("a", 0), ("b", 2.0)]
        }
        updater = SimpleNamespace(
            entities=entities,
            query_poses=poses,
            k=np.array([[100, 0, 100], [0, 100, 100], [0, 0, 1]]),
        )
        track = SimpleNamespace(
            mobility="immovable",
            cls="bench",
            center=np.array([0, 0, 7]),
            observations=views,
        )
        self.assertEqual(projected_fixed_candidates(updater, track), ["a"])
        track.observations = views[:4]
        self.assertEqual(projected_fixed_candidates(updater, track), [])
        track.observations = views
        track.mobility = "movable"
        self.assertEqual(projected_fixed_candidates(updater, track), [])
