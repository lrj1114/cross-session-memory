import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from replay_patrol_localization import detections, integrate, restore_pass
from run_realtime import history_map_index


class ReplayTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def log(self, name, rows):
        path = self.root / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path

    def test_sparse_people_dense_vehicles(self):
        path = self.log("people", [{"frame_index": 1, "boxes": []}])
        self.assertEqual(detections(path, "boxes", 2), {1: []})
        with self.assertRaises(ValueError):
            detections(path, "boxes", 2, dense=True)
        path = self.log("bad", [{"frame_index": 0, "boxes": []}] * 2)
        with self.assertRaises(ValueError):
            detections(path, "boxes", 2)

    def test_replay_never_leaks_future_pose(self):
        frames = [
            {"frame_idx": i, "elapsed_ms": 7, "pose": None if i == 0 else [i]}
            for i in range(3)
        ]
        final = [dict(frames[0], pose=[0], recovered_at_frame=2), *frames[1:]]
        self.log("timestamps.json", [[0, 0.1, 0.2]])
        self.log("poses_live.ndjson", frames)
        self.log("poses.ndjson", final)
        self.log(
            "dynamic_boxes.ndjson",
            [{"frame_idx": i, "dynamic_boxes": []} for i in range(3)],
        )
        recs, _ = restore_pass(self.root, [0, 0.1, 0.2])
        records = []
        integrate(records, recs[0])
        integrate(records, recs[1])
        self.assertIsNone(records[0]["pose"])
        integrate(records, recs[2])
        self.assertEqual(records, final)
        with self.assertRaises(ValueError):
            integrate(
                records,
                {"frame_idx": 3, "backfilled": [dict(final[0], recovered_at_frame=3)]},
            )
        with self.assertRaises(ValueError):
            restore_pass(self.root, [0, 0.1, 0.3])

    def test_map_comes_only_from_selected_ledger_cut(self):
        db = self.root / "ledger.sqlite3"
        with sqlite3.connect(db) as con:
            con.execute("CREATE TABLE sessions(seq_no INTEGER, metadata_json TEXT)")
            con.execute("INSERT INTO sessions VALUES(1, '{}')")
            meta = {"map_index_dir": str(self.root), "map_revision": "map_v1+8"}
            con.execute(
                "INSERT INTO sessions VALUES(8, ?)",
                (json.dumps({"localization_replay": meta}),),
            )
        con.close()
        self.assertEqual(history_map_index(db, 7).name, "map_index")
        with self.assertRaises(FileNotFoundError):
            history_map_index(db, 8)
        self.log(
            "manifest.json", [{"map_version": "map_v1", "map_revision": "map_v1+8"}]
        )
        self.assertEqual(history_map_index(db, 8), self.root)
        self.log("manifest.json", [{"map_version": "map_v1"}])
        with self.assertRaises(ValueError):
            history_map_index(db, 8)
