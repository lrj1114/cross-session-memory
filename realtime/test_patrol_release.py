"""Check that the reviewed deployment survives the next increment without writing to it."""

import json
import sqlite3
import unittest
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from prepare_patrol_release import validate_false_track
from run_realtime import history_from_qa, history_map_index, main


class PatrolRelease(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.index = self.root / "qa.sqlite3"
        self.ledger = self.root / "ledger.sqlite3"
        (self.root / "manifest.json").write_text(json.dumps({"map_version": "v3"}))
        with closing(sqlite3.connect(self.ledger)) as db, db:
            db.executescript(
                Path(__file__).with_name("backup").joinpath("schema.sql").read_text()
            )
            replay = {
                "localization_replay": {
                    "map_index_dir": str(self.root),
                    "map_revision": "v3",
                }
            }
            db.executemany(
                "INSERT INTO sessions VALUES (?, ?, 'now', 'v1', '[]', 0, ?)",
                [("a", 1, json.dumps(replay)), ("b", 2, "{}")],
            )
        with closing(sqlite3.connect(self.index)) as qa, qa:
            qa.executescript("""CREATE TABLE metadata(key,value);
                CREATE TABLE recordings(seq_no,session_id);
                INSERT INTO recordings VALUES (1,'a'),(2,'b');""")
            qa.executemany(
                "INSERT INTO metadata VALUES (?,?)",
                [
                    ("source_ledger", str(self.ledger)),
                    ("ledger_sha256", sha256(self.ledger.read_bytes()).hexdigest()),
                ],
            )

    def test_follow_published_chain(self):
        history = history_from_qa(self.index)
        self.assertEqual(history, (self.ledger, 2))
        self.assertEqual(history_map_index(*history), self.root)
        dataset = self.root / "c"
        dataset.mkdir()
        (dataset / "timestamps.json").write_text("[1,2,3]")
        out = self.root / "out"
        with (
            patch(
                "sys.argv",
                [
                    "run_realtime",
                    "--dataset",
                    str(dataset),
                    "--out",
                    str(out),
                    "--continue-qa",
                    str(self.index),
                ],
            ),
            patch("run_realtime.run_pipeline") as run,
            patch("build_multi_memory.build_multi") as build,
        ):
            main()
        selected = run.call_args.kwargs
        self.assertEqual(selected["map_index_dir"], self.root)
        self.assertEqual(selected["reviewed_db"], self.ledger)
        self.assertEqual(selected["prior_seq"], 2)
        self.assertTrue(
            all(selected[k] for k in ("exploration", "dynamic_filter", "incremental"))
        )
        build.assert_called_once_with(out / "memory.sqlite3", self.index)

    def test_reject_mixed_revisions(self):
        with closing(sqlite3.connect(self.index)) as db, db:
            db.execute("UPDATE recordings SET session_id='changed' WHERE seq_no=2")
        with self.assertRaisesRegex(ValueError, "history"):
            history_from_qa(self.index)
        with closing(sqlite3.connect(self.ledger)) as db, db:
            db.execute("UPDATE sessions SET session_id='changed' WHERE seq_no=2")
        with self.assertRaisesRegex(ValueError, "disagree"):
            history_from_qa(self.index)

    def test_reject_ambiguous_object_or_evidence(self):
        entry = {
            "event_id": "event",
            "session_id": "b",
            "entity_id": "track:a",
            "class_name": "cone",
            "change_type": "departed",
            "exclude_history_track": True,
            "reason": "bench",
            "history_session_id": "a",
            "history_track_id": 9,
            "detected_frame": 23,
            "frame": 35,
            "box": [1, 2, 3, 4],
        }
        with closing(sqlite3.connect(self.ledger)) as db:
            db.executescript("""
            CREATE TABLE online_map(session_id,kind,payload);
            INSERT INTO entities VALUES ('track:a','cone','movable','departed','[]',1,1,'','object');
            INSERT INTO events VALUES ('event','b','object_change','departed','[]','','[]',1,'review','track:a',null,0,'{"query_views":[{"frame_idx":23}]}');
            INSERT INTO entity_observations VALUES
            ('seen','track:a','a',null,'/a/rgb/000035.png','[1,2,3,4]',null,null,'[]','seen','live','{"track_id":9}'),
            ('state','track:a','b',null,null,null,null,null,'[]','state','departed','{}');
            """)
            self.assertEqual(
                validate_false_track(db, entry)["observation_ids"], ["seen", "state"]
            )
            for changes in (
                {"frame": 34},
                {"history_session_id": "b"},
                {"box": [1, 2, 3, 5]},
                {"detected_frame": 22},
            ):
                with self.assertRaises(ValueError):
                    validate_false_track(db, {**entry, **changes})
            db.execute(
                "INSERT INTO graph_edges VALUES ('track:a','track:a','NEAR','b',1)"
            )
            with self.assertRaisesRegex(ValueError, "depend"):
                validate_false_track(db, entry)
            self.assertEqual(
                db.execute("SELECT count(*) FROM entity_observations").fetchone()[0], 2
            )
