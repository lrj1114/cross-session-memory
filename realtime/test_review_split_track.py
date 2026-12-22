"""A position correction must preserve history and partition every sampled frame."""

import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image
from review_split_track import project


class SplitTrack(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "input.sqlite3"
        self.out = self.root / "output.sqlite3"
        tracks = self.root / "tracks.json"
        box = [2, 2, 8, 8]
        samples = [{"frame_idx": f, "depth_m": 2, "box": box} for f in (3, 12, 13)]
        track = {
            "track_id": 9,
            "matched_entity_id": "a",
            "class_name": "bench",
            "best_frame": 13,
            "best_box": box,
        }
        tracks.write_text(json.dumps([dict(track, observations=samples)]))
        self.review = {
            "session_id": "later",
            "tracks": str(tracks),
            "obs_id": "old",
            "track_id": 9,
            "class_name": "bench",
            "original_frame": 13,
            "original_box": box,
            "reason": "two corners",
            "segments": [
                {"entity_id": "a", "interval": [3, 3], "frame": 3, "box": box},
                {"entity_id": "b", "interval": [12, 13], "frame": 13, "box": box},
            ],
        }
        with closing(sqlite3.connect(self.source)) as db, db:
            db.executescript((Path(__file__).parent / "backup/schema.sql").read_text())
            db.executescript("""
            CREATE TABLE online_map(session_id,kind,item_id,frame,payload);
            INSERT INTO sessions VALUES ('first',1,'date','map','[]',0,'{}'),('later',2,'date','map','[]',0,'{}');
            INSERT INTO entities VALUES
              ('a','bench','immovable','live','[0,0,2]',1,2,'','object'),
              ('b','bench','immovable','live','[30,0,2]',1,1,'','object');
            INSERT INTO events VALUES ('event','later','human_activity',NULL,'[]','','[]',1,'ok',NULL,NULL,0,'{}');
            """)
            for sample in samples:
                f = sample["frame_idx"]
                Image.new("RGB", (10, 10)).save(self.root / f"{f:06d}.png")
                pose = [
                    [1, 0, 0, 30 if f >= 12 else 0],
                    [0, 1, 0, 0],
                    [0, 0, 1, 0],
                    [0, 0, 0, 1],
                ]
                db.execute(
                    "INSERT INTO session_poses VALUES ('later',?,?,'localized','test',?)",
                    (f, f, json.dumps(pose)),
                )
            info = {
                "track_id": 9,
                "frames_sampled": [3, 12, 13],
                "camera_k": [[10, 0, 5], [0, 10, 5], [0, 0, 1]],
            }
            db.execute(
                """INSERT INTO entity_observations VALUES
                          ('old','a','later','[3,13]',?,?,NULL,NULL,'[0,0,2]','seen','live',?)""",
                (str(self.root / "000013.png"), json.dumps(box), json.dumps(info)),
            )
            db.execute(
                "INSERT INTO online_map VALUES ('later','track','9',15,?)",
                (json.dumps(track),),
            )

    def test_reproject_each_segment_and_retain_ids(self):
        before = self.source.read_bytes()
        self.assertEqual(
            project(self.source, self.out, self.review),
            ["old", "review:later:000013:b"],
        )
        self.assertEqual(before, self.source.read_bytes())
        with closing(sqlite3.connect(self.out)) as db:
            self.assertEqual(
                db.execute(
                    "SELECT entity_id,last_seen_seq FROM entities ORDER BY 1"
                ).fetchall(),
                [("a", 2), ("b", 2)],
            )
            rows = db.execute("""SELECT entity_id,source_frame_path,valid_interval,position_m,evidence_json
                                 FROM entity_observations ORDER BY entity_id""").fetchall()
            self.assertEqual(
                [
                    (k, Path(p).name, json.loads(v), json.loads(x))
                    for k, p, v, x, _ in rows
                ],
                [
                    ("a", "000003.png", [3, 3], [0, 0, 2]),
                    ("b", "000013.png", [12, 13], [30, 0, 2]),
                ],
            )
            first, second = [json.loads(r[-1]) for r in rows]
            self.assertEqual(first["frames_sampled"], [3])
            self.assertEqual(second["frames_sampled"], [12, 13])
            self.assertIsNone(second["track_id"])
            self.assertEqual(second["position_review"]["original_track_id"], 9)
            self.assertEqual(
                db.execute("SELECT event_id FROM events").fetchall(), [("event",)]
            )
            self.assertEqual(
                db.execute(
                    "SELECT json_extract(payload,'$.best_frame') FROM online_map"
                ).fetchone(),
                (3,),
            )
            for sql in (
                "DELETE FROM entity_observations",
                "UPDATE entity_observations SET bbox_2d=NULL",
            ):
                with self.assertRaisesRegex(sqlite3.IntegrityError, "append only"):
                    db.execute(sql)
        with self.assertRaises(FileExistsError):
            project(self.source, self.source, self.review)
        with self.assertRaises(FileExistsError):
            project(self.source, self.out, self.review)

    def test_reject_stale_box_and_missing_samples(self):
        for change in (
            {"interval": [13, 13]},
            {"box": [1, 1, 5, 7]},
            {"entity_id": "other"},
        ):
            review = dict(
                self.review,
                segments=[
                    self.review["segments"][0],
                    dict(self.review["segments"][1], **change),
                ],
            )
            with self.subTest(change=change), self.assertRaises(ValueError):
                project(self.source, self.out, review)
            self.assertFalse(self.out.exists())

    def test_reject_inconsistent_nonrepresentative_frame(self):
        with closing(sqlite3.connect(self.source)) as db, db:
            db.execute(
                "UPDATE session_poses SET pose=json_set(pose,'$[0][3]',100) WHERE frame_idx=12"
            )
        with self.assertRaisesRegex(ValueError, "position at 12"):
            project(self.source, self.out, self.review)
        self.assertFalse(self.out.exists())
