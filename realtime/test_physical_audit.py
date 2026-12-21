"""The viewer may only publish measurements from the finished ledger."""

import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from physical_audit import audit_instances, compare_observations


def row(i):
    box = [i * 70, 100, i * 70 + 40, 200]
    return dict(
        track_id=i,
        class_name="traffic_cone",
        position_m=[i * 2, 0, 1],
        matched_entity_id=f"cone{i}",
        best_box=box,
        best_frame=10,
        frames=[10, 11],
        observations=[dict(frame_idx=j, box=box) for j in [10, 11]],
        evidence_quality=dict(decision="keep", previous_frame=11),
    )


class PhysicalAuditTest(unittest.TestCase):
    def setUp(self):
        self.rows = [row(i) for i in range(3)]
        self.group = dict(
            member_track_ids=[0, 1, 2],
            member_entity_ids=["cone0", "cone1", "cone2"],
            layout="line",
            class_name="traffic_cone",
            pending_member_ids=[],
            reference_frames=[10],
        )
        self.state = dict(session_id="new", groups=[self.group], tracks=self.rows)
        self.decisions = [dict(layouts=[dict(track_ids=[0, 1, 2], layout="line")])]

    def audit(self):
        return audit_instances(self.rows, self.state, self.decisions)

    def test_requires_measured_layout_and_unique_members(self):
        self.assertEqual(self.audit()["grouped_nodes"], 3)
        self.state["groups"].append(dict(self.group))
        with self.assertRaisesRegex(ValueError, "Unresolved group"):
            self.audit()
        self.state["groups"].pop()
        self.decisions.clear()
        with self.assertRaisesRegex(ValueError, "No measured layout"):
            self.audit()

    def test_rejects_wrong_frame_measurement_or_independent_part(self):
        self.rows[0]["best_box"] = [0, 0, 10, 10]
        with self.assertRaisesRegex(ValueError, "Representative"):
            self.audit()
        self.rows[0] = row(0)
        self.rows[0]["part_track_ids"] = [2]
        with self.assertRaisesRegex(ValueError, "independent node"):
            self.audit()

    def test_shared_history_group_requires_one_ledger_observation_per_track(self):
        self.state["groups"] = []
        for track in self.rows:
            track["matched_entity_id"] = "legacy"
            track["association"] = dict(action="member", track_id=track["track_id"], entity_id="legacy")
        with self.assertRaisesRegex(ValueError, "More than one node"):
            self.audit()
        with TemporaryDirectory() as work:
            path = Path(work) / "memory.sqlite3"

            def check():
                return audit_instances(self.rows, self.state, self.decisions, ledger=path)

            with closing(sqlite3.connect(path, isolation_level=None)) as db:
                db.executescript("""
                    CREATE TABLE entities(entity_id TEXT, entity_kind TEXT);
                    CREATE TABLE entity_observations(session_id TEXT, entity_id TEXT,
                                                     observation_kind TEXT, evidence_json TEXT);
                    INSERT INTO entities VALUES ('legacy','group');
                """)
                db.executemany("INSERT INTO entity_observations VALUES ('new','legacy','member',?)",
                               [(json.dumps({"track_id": i}),) for i in range(3)])
                self.assertEqual(check()["shared_group_observations"], {"legacy": [0, 1, 2]})
                self.state["groups"] = [dict(self.group, member_entity_ids=["legacy"])]
                with self.assertRaisesRegex(ValueError, "Group references"):
                    check()
                self.state["groups"] = []
                baseline = path.read_bytes()
                for sql in (
                    "UPDATE entities SET entity_kind='object'",
                    "UPDATE entity_observations SET observation_kind='seen' WHERE rowid=1",
                    "UPDATE entity_observations SET session_id='old' WHERE rowid=1",
                    "INSERT INTO entity_observations SELECT * FROM entity_observations WHERE rowid=1",
                ):
                    with self.subTest(sql=sql):
                        altered = path.with_name("altered.sqlite3")
                        altered.write_bytes(baseline)
                        with closing(sqlite3.connect(altered, isolation_level=None)) as changed:
                            changed.execute(sql)
                        with self.assertRaisesRegex(ValueError, "More than one node"):
                            audit_instances(self.rows, self.state, self.decisions, ledger=altered)
                for key, value in (("action", "continued"), ("entity_id", "wrong"), ("track_id", 7)):
                    assoc = self.rows[0]["association"]
                    previous, assoc[key] = assoc[key], value
                    with self.assertRaisesRegex(ValueError, "More than one node"):
                        check()
                    assoc[key] = previous

    def test_duplicate_object_link_is_still_an_error(self):
        self.rows[0]["matched_entity_id"] = self.rows[1]["matched_entity_id"]
        with self.assertRaisesRegex(ValueError, "More than one node"):
            self.audit()

    def test_never_compare_by_id_alone(self):
        old = row(0)
        old["track_id"] = 99
        self.assertEqual(
            compare_observations([old], self.rows)[0]["shared_frames_iou45"], {"0": 2}
        )
        old["track_id"] = 0
        old["observations"][0]["frame_idx"] = 35
        self.assertFalse(
            compare_observations([old], self.rows)[0]["shared_frames_iou45"]
        )


if __name__ == "__main__":
    unittest.main()
