"""Session isolation and historical cabinet association without a model or recording."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import phase1_category_review as audit


def cabinet(name, frames, position, label_x):
    return {
        "session_id": "today",
        "entity_id": name,
        "obs_id": "obs-" + name,
        "position_m": [position, 0, 3],
        "original": "fire_cabinet",
        "views": [
            {
                "frame": f,
                "source": "ledger" if i == 0 else "native_mesh_depth",
                "box": [30, 15, 90, 155],
                "printed_label": [50, 65, 70, 95],
                "label_local_m": [label_x, 0, 3],
                "height_box_m": 1.2,
                "width_m": 0.7,
                "marker": [51, 65, 68, 95],
                "scores": {"fire_cabinet": 0.32},
            }
            for i, f in enumerate(frames)
        ],
    }


class HistoricalCabinets(unittest.TestCase):
    def setUp(self):
        self.rec = SimpleNamespace(
            poses=np.repeat(np.eye(4)[None], 70, axis=0),
            intrinsics=np.array([[100, 0, 60], [0, 100, 80], [0, 0, 1]]),
        )
        self.a = cabinet("old", [10, 20, 30], 0, -0.05)
        self.b = cabinet("new", [40, 50, 60], 2, 0.05)
        projection = patch.object(
            audit, "_projected", return_value=[{"containment": 0.88}]
        )
        self.projected = projection.start()
        self.addCleanup(projection.stop)

    def test_drift_requires_label_and_body_agreement(self):
        self.projected.side_effect = [[], [{"containment": 0.81}]]
        target, _, proof = audit._pair(self.a, self.b, self.rec)
        self.assertEqual(target, "fire_cabinet")
        self.assertEqual(proof["distance_m"], 2)
        self.assertEqual(proof["label_distance_m"], 0.1)
        self.assertEqual(len(proof["label_frames"]), 6)
        self.projected.side_effect = None
        for body in ([], [{"containment": 0.5}]):
            self.projected.return_value = body
            self.assertIsNone(audit._pair(self.a, self.b, self.rec))

    def test_reject_neighbor_or_unreliable_depth(self):
        for change in (
            {"label_local_m": [0.4, 0, 3]},
            {"marker": None},
            {"printed_label": [80, 60, 90, 90]},
            {"height_box_m": 0.3},
            {"scores": {"fire_cabinet": 0.24}},
        ):
            with self.subTest(change=change):
                other = deepcopy(self.b)
                for v in other["views"]:
                    v.update(change)
                self.assertIsNone(audit._pair(self.a, other, self.rec))

    def test_veto_separate_objects_and_repeated_frames(self):
        self.b["session_id"] = "tomorrow"
        self.assertIsNone(audit._pair(self.a, self.b, self.rec))
        self.b["session_id"] = "today"
        self.b["views"][0].update(frame=10, box=[120, 15, 180, 155])
        self.assertIsNone(audit._pair(self.a, self.b, self.rec))
        self.b["views"] = deepcopy(self.a["views"])
        self.assertIsNone(audit._pair(self.a, self.b, self.rec))

    def test_keep_history_key_but_prefer_measured_full_cabinet(self):
        prior = deepcopy(self.a)
        prior.update(session_id="yesterday", obs_id="first")
        self.a["views"][0].update(height_box_m=0.45, printed_label=None)
        rows = [prior, self.a, self.b]
        groups, conflicts = audit._groups(rows, {"today": self.rec})
        self.assertFalse(conflicts)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["primary"], "old")
        self.assertEqual(groups[0]["preferred_obs_id"], "obs-new")
        self.b["views"][0]["source"] = "native_mesh_depth"
        self.assertEqual(audit._groups(rows, {"today": self.rec})[0], [])

    def test_red_label_is_not_a_sign_merge(self):
        self.a["original"] = self.b["original"] = "sign"
        self.a["views"][0]["color"] = self.b["views"][0]["color"] = "red"
        self.assertIsNone(audit._pair(self.a, self.b, self.rec))
        self.assertEqual(audit._review(self.a), ("review", "possible_cabinet_marker"))

    def test_session_isolation_uses_original_evidence(self):
        db = Mock()
        db.execute.return_value = [
            {
                "class_name": "sign",
                "mobility": "movable",
                "entity_id": "old",
                "session_id": "first",
                "obs_id": "first-observation",
                "native_dsg_id": "1",
                "source_frame_path": None,
                "bbox_2d": None,
                "position_m": "[1,2,3]",
                "evidence_json": json.dumps(
                    {"source_class": "fire_cabinet", "source_mobility": "immovable"}
                ),
            }
        ]
        session = {
            "metadata_json": json.dumps(
                {"snapshot_dsg": "graph.json", "dataset_path": "frames"}
            ),
            "session_id": "first",
        }
        with (
            TemporaryDirectory() as tmp,
            patch.object(audit, "Recording"),
            patch.object(audit, "_classify", return_value={"first-observation": []}),
        ):
            (Path(tmp) / "graph.json").write_text('{"nodes":[]}')
            (row,) = audit._session_data(
                db, session, Path(tmp), None, None, isolated=True
            )
            self.assertEqual(row["original"], "fire_cabinet")
            self.assertEqual(row["views"], [])
            self.assertEqual(audit._review(row), ("review", "no_usable_box"))


if __name__ == "__main__":
    unittest.main()
