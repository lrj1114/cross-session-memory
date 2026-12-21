"""Run from realtime with python -m unittest test_history_events."""

import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path

from history_events import project_history_events


def interaction(name, start, **changes):
    details = {
        "id": name,
        "activity_tag": "坐在长椅上",
        "position": [3, 2, 0],
        "frame_start": start,
        "frame": start + 3,
        "frame_end": start + 9,
        "frame_count": 8,
        "timestamp": start / 10,
        "timestamp_end": (start + 9) / 10,
        "nearby_objects": [
            {"entity_id": "seat", "class_name": "bench", "distance_m": 1.5}
        ],
        "evidence_frames": [start, start + 3, start + 9],
        "human_count": 1,
        "boxes": [name],
        "position_end": [9, 1, 0],
        "displacement_m": 6.1,
        **changes,
    }
    return {
        "session_id": "test",
        "event_id": name,
        "event_type": "human_object_interaction",
        "human_review": "legacy_import",
        "entity_id": None,
        "related_entity_id": None,
        "event_time_s": details["timestamp"],
        "position_m": json.dumps(details["position"]),
        "summary_zh": name,
        "evidence_paths": json.dumps([f"{name}.png"]),
        "details_json": json.dumps(details),
    }


class HistoryEvents(unittest.TestCase):
    def test_preserves_evidence_and_first_representative_without_inventing_motion(self):
        first = interaction("a", 10, merged_event_ids=["a", "prior"])
        second = interaction(
            "b",
            20,
            position=[3.4, 2.1, 0],
            human_count=2,
            merged_event_ids=["old", "b"],
        )
        source = [second, first]
        snapshot = [row.copy() for row in source]
        rows, aliases = project_history_events(iter(source))
        self.assertEqual(source, snapshot)
        self.assertEqual(aliases, {"b": "a"})
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].keys(), first.keys())
        self.assertEqual(rows[0]["summary_zh"], "a")
        self.assertEqual(json.loads(rows[0]["evidence_paths"]), ["a.png", "b.png"])
        details = json.loads(rows[0]["details_json"])
        self.assertEqual(details["merged_event_ids"], ["a", "prior", "b", "old"])
        self.assertEqual(details["evidence_frames"], [10, 13, 19, 20, 23, 29])
        self.assertEqual(
            (details["frame"], details["human_count"], details["boxes"]), (13, 1, ["a"])
        )
        self.assertEqual(
            (details["frame_start"], details["frame_end"], details["frame_count"]),
            (10, 29, 16),
        )
        self.assertEqual(
            (details["timestamp"], details["timestamp_end"], details["duration_s"]),
            (1, 2.9, 1.9),
        )
        self.assertIsNone(details["displacement_m"])
        self.assertIsNone(details["position_end"])
        self.assertEqual(project_history_events(rows), (rows, {}))

    def test_requires_same_action_object_session_and_continuity(self):
        bench = {"class_name": "bench", "entity_id": "seat", "distance_m": 1}
        other = dict(bench, entity_id="other")
        second = interaction("b", 20)
        for candidate in (
            dict(second, session_id="other"),
            dict(second, human_review="verified"),
            dict(second, event_type="human_activity"),
            dict(second, entity_id="other"),
            interaction("b", 20, activity_tag="步行经过"),
            interaction("b", 20, nearby_objects=[]),
            interaction("b", 20, nearby_objects=[other]),
            interaction("b", 20, nearby_objects=[bench, other]),
            interaction("b", 20, nearby_objects=[dict(bench, distance_m=3)]),
            interaction("b", 20, nearby_objects=[dict(bench, class_name="sign")]),
            interaction("b", 20, position=[4, 2, 0]),
            interaction("b", 20, timestamp=2.8),
            interaction("b", 20, timestamp=None),
            interaction("b", 21),
        ):
            with self.subTest(candidate=candidate):
                rows = [interaction("a", 10), candidate]
                self.assertEqual(project_history_events(rows), (rows, {}))

    def test_shared_furniture_does_not_link_passers_by(self):
        for tag in ("站立等待", "步行经过", "车旁停留"):
            rows = [
                interaction("a", 10, activity_tag=tag),
                interaction("b", 20, activity_tag=tag),
            ]
            self.assertEqual(project_history_events(rows), (rows, {}))

    def test_consecutive_slices_cannot_drift_away_from_the_first_person(self):
        rows = [
            interaction(str(i), 10 * i, position=[3 + 0.3 * i, 2, 0]) for i in range(4)
        ]
        projected, aliases = project_history_events(reversed(rows))
        self.assertEqual(aliases, {"1": "0", "2": "0"})
        self.assertEqual([r["event_id"] for r in projected], ["3", "0"])


LEDGER = Path(__file__).resolve().parent / "runs/history-v42/ledger.sqlite3"


@unittest.skipUnless(LEDGER.is_file(), "local history-v42 ledger unavailable")
class HistoryLedger(unittest.TestCase):
    def test_only_the_adjacent_bench_slices_change(self):
        with closing(sqlite3.connect(LEDGER.as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            source = [dict(row) for row in db.execute("SELECT * FROM events")]
            rows, aliases = project_history_events(db.execute("SELECT * FROM events"))
        kept, removed = "event:ep:008688-008831", "event:ep:008832-008929"
        self.assertEqual(aliases, {removed: kept})
        self.assertEqual(
            [r for r in rows if r["event_id"] != kept],
            [r for r in source if r["event_id"] not in (kept, removed)],
        )
        merged = next(r for r in rows if r["event_id"] == kept)
        details = json.loads(merged["details_json"])
        self.assertEqual(
            details["evidence_frames"], [8688, 8830, 8831, 8832, 8866, 8929]
        )
        self.assertEqual(len(json.loads(merged["evidence_paths"])), 6)
        self.assertEqual(
            (details["frame"], details["duration_s"], details["human_count"]),
            (8830, 24.2, 1),
        )


if __name__ == "__main__":
    unittest.main()
