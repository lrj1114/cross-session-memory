"""Regression tests for causal visibility, immutable revisions and evidence reads."""

from pathlib import Path
import sqlite3
import tempfile
import unittest

from event_memory import EventMemoryService, retention_utility, select_retention_tier
from park_memory.layers import MemoryLayers


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.database = self.root / "memory.sqlite3"
        self.memory = EventMemoryService(self.database, evidence_root=self.root)
        self.addCleanup(self.memory.close)
        self.memory.layers.append({
            "id": "map:test", "kind": "map", "subject": "map:test", "available": 10,
            "coordinate_frame": "world", "version": "1",
        })
        for id_, time in (("source:before", 10), ("source:after", 20), ("source:future", 30)):
            self._source(id_, time)

    def _source(self, id_, time, suffix="", **extra):
        return self.memory.write_observation({
            "id": id_, "kind": "source", "subject": "recording:test",
            "locator": f"frame{suffix}.jpg", "capture_start": time, "capture_end": time,
            "available": time, **extra,
        })

    @staticmethod
    def _state(id_, time, **extra):
        return {
            "id": id_, "kind": "state", "subject": "entity:bench",
            "field": "location_and_condition", "previous_id": None, "available": time,
            "status": "observed", "valid_interval": [time, time], "source_ids": ["source:before"],
            "spatial": {"map_id": "map:test", "coordinate_frame": "world"},
            "class_name": "bench", "position_m": [0, 0, 2], "mobility_initial": "immovable",
            "mobility": "immovable", "mobility_reason": "fixed installation",
            "mobility_changed": False, "update_action": "OVERWRITE", **extra,
        }

    @staticmethod
    def _change(id_, time, **extra):
        return {
            "id": id_, "kind": "episode", "subject": "event:bench", "previous_episode_id": None,
            "episode_kind": "change", "event_type": "immovable_object_moved", "available": time,
            "status": "inferred", "lifecycle": "open", "participants": ["entity:bench"],
            "source_ids": ["source:before", "source:after"], "valid_interval": [10, 20],
            "transition": {"before_state_id": "state:before", "after_state_id": "state:after"},
            "occurrence": {"mode": "between_observations", "after": 10, "by": 20},
            **extra,
        }

    @staticmethod
    def _meta(id_, time, **extra):
        return {
            "id": id_, "kind": "meta", "subject": "entity:bench", "previous_id": None,
            "available": time, "volatility_vt": .05, "source_ids": ["source:before"], **extra,
        }

    def test_transition_rollback_and_causal_views(self):
        before = self._state("state:before", 10)
        after = self._state("state:after", 20, previous_id="state:before",
                            source_ids=["source:after"], position_m=[1, 0, 2], mobility="movable",
                            mobility_changed=True, mobility_reason="verified motion")
        self.memory.write_state(before, self._meta("meta:before", 10))
        baseline = [self.memory.read_memory(mode=mode, as_of=10) for mode in ("live", "delta", "meta")]
        event = self._change("episode:moved", 20)
        with self.assertRaises(ValueError):
            self.memory.commit_change_transition(event, after, self._meta("meta:bad", 20, previous_id="missing"))
        self.assertEqual(self.memory.layers.records("episode"), [])
        self.assertEqual([r["id"] for r in self.memory.layers.records("state")], ["state:before"])

        meta = self._meta("meta:after", 20, previous_id="meta:before", source_ids=["source:after"], volatility_vt=.4)
        written = self.memory.commit_change_transition(event, after, meta)
        self.assertEqual([r["id"] for r in written], ["episode:moved", "state:after", "meta:after"])
        self.assertEqual(written[1]["transition_id"], event["id"])
        self.assertEqual(written[2]["transition_id"], event["id"])
        self.assertEqual(self.memory.commit_change_transition(event, after, meta), written)
        self.assertEqual([self.memory.read_memory(mode=mode, as_of=10) for mode in ("live", "delta", "meta")], baseline)
        self.assertEqual(self.memory.read_memory("entity:bench", as_of=20)["records"][0]["mobility"], "movable")
        self.assertEqual(self.memory.read_memory({"participant": "entity:bench"}, as_of=20)["count"], 1)
        self.assertEqual(self.memory.read_memory(mode="delta", budget={"max_bytes": 0})["omitted"], 1)

    def test_candidate_and_revision_require_linked_evidence(self):
        self.memory.write_state(self._state("state:before", 10))
        invalid = self._change("episode:future", 20, source_ids=["source:before", "source:future"])
        with self.assertRaises(ValueError):
            self.memory.write_candidate(invalid)
        replaced = self._state("state:other", 20, previous_id="state:before", source_ids=["source:after"],
                               position_m=[4, 0, 2])
        candidate = self._change("episode:candidate", 20, event_type="vlm_change_proposal",
                                 transition={"reason": "review required"}, proposal={"operation": "REMOVE"})
        with self.assertRaises(ValueError):
            self.memory.write_candidate(candidate, replaced)
        with self.assertRaises(ValueError):
            self.memory.write_execution(candidate)
        saved = self.memory.write_candidate(candidate)
        self.assertEqual(saved["status"], "candidate")
        resolution = dict(candidate, id="episode:later", previous_episode_id=saved["id"], available=30)
        trail = self.memory.manage_conflict("await_observation", resolution)
        self.assertEqual(trail["conflict_resolution"]["decision"], "await_observation")
        with self.assertRaises(ValueError):
            self.memory.manage_conflict("await_observation", dict(resolution, id="episode:stale-writer"))
        visible = self.memory.read_memory(mode="delta", as_of=25)
        self.assertEqual([r["id"] for r in visible["records"]], ["episode:candidate"])
        with self.assertRaises(ValueError):
            self.memory.write_state(self._state("state:human", 20, previous_id="state:before",
                                                source_ids=["source:after"], class_name="person"))

    def test_retained_assets_are_checked_and_effective_retention_is_versioned(self):
        (self.root / "frame-evidence.jpg").write_bytes(b"rgb")
        (self.root / "depth.npy").write_bytes(b"depth")
        source = self._source("source:rgbd", 20, "-evidence", retention_tier="degraded",
                              availability_status="retained", assets=[{"path": "depth.npy", "role": "depth"}])
        self.assertEqual(len(source["assets"]), 2)
        self.assertEqual(self.memory.read_evidence(source["id"], as_of=10)["availability_status"], "not_available")
        self.assertEqual(self.memory.read_evidence(source["id"], 7)["availability_status"], "budget_exceeded")
        checked = self.memory.read_evidence(source["id"], 8, include_content=True)
        self.assertEqual(checked["assets"][0]["content_base64"], "cmdi")
        self.assertEqual(checked["assets"][1]["content_base64"], "ZGVwdGg=")

        with tempfile.TemporaryDirectory() as outside:
            external = Path(outside) / "external.jpg"
            external.write_bytes(b"outside")
            (self.root / "frame-external.jpg").symlink_to(external)
            with self.assertRaises(ValueError):
                self._source("source:escape", 20, "-external", availability_status="retained")

        (self.root / "crop.jpg").write_bytes(b"new")
        metrics = dict(task_relevance=1, distinctiveness=.5, conflict_value=0, review_value=.5,
                       storage_cost=.2, access_cost=.1)
        self.assertEqual(select_retention_tier(retention_utility(**metrics)), "crop")
        audit = self.memory.manage_retention(source["id"], reason="routine review crop", metrics=metrics,
                                             rule_version="v1", available=25, archive={"locator": "crop.jpg"})
        self.assertTrue(audit["applied"])
        self.assertEqual(self.memory.read_evidence(source["id"], as_of=24)["locator"], "frame-evidence.jpg")
        self.assertEqual(self.memory.read_evidence(source["id"], as_of=25)["locator"], "crop.jpg")
        (self.root / "depth.npy").write_bytes(b"tampered")
        self.assertEqual(self.memory.read_evidence(source["id"], original=True)["availability_status"], "hash_mismatch")
        self.assertEqual(self.memory.read_evidence(source["id"])["availability_status"], "retained")
        self.memory.manage_retention(source["id"], "summary_only", "end of review", "v1", available=25)
        self.assertEqual(self.memory.read_evidence(source["id"], as_of=25)["availability_status"], "summary_only")
        self.assertEqual(self.memory.read_evidence(source["id"], retention_id=audit["id"])["locator"], "crop.jpg")

    def test_safety_retention_pin_and_persistent_feedback(self):
        hold = {
            "id": "episode:hold", "subject": "event:hold", "kind": "episode", "previous_episode_id": None,
            "episode_kind": "alignment_hold", "event_type": "alignment_hold", "available": 20,
            "status": "unknown", "lifecycle": "open", "source_ids": ["source:after"], "valid_interval": [20, 20],
        }
        self.memory.commit_standalone_episode(hold)
        decision = self.memory.manage_retention("source:after", "summary_only", "test", "v1", available=20)
        self.assertTrue(decision["protected"])
        self.assertEqual(decision["target_tier"], "full_rgbd")
        self.assertFalse(decision["applied"])
        with self.assertRaises(ValueError):
            self.memory.report_feedback(hold["id"], "gate adjusted", ["source:future"], "reviewer", available=25)
        feedback = self.memory.report_feedback(hold["id"], "gate adjusted", ["source:future"], "reviewer", available=30)
        self.assertEqual(
            self.memory.report_feedback(hold["id"], "gate adjusted", ["source:future"], "reviewer", available=30),
            feedback,
        )
        with EventMemoryService(self.database, read_only=True) as reader:
            self.assertEqual(reader.layers.records("feedback", as_of=29), [])
            self.assertEqual(reader.layers.records("feedback", as_of=30), [feedback])
            with self.assertRaises(sqlite3.OperationalError):
                reader.write_state(self._state("state:before", 10))

    def test_replacement_and_nested_savepoint(self):
        db = self.memory.layers.db
        with self.assertRaises(sqlite3.IntegrityError):
            db.execute("INSERT OR REPLACE INTO memory_records SELECT * FROM memory_records WHERE id='source:before'")
        db.rollback()
        with self.memory.transaction():
            self.memory.write_state(self._state("state:before", 10))
            with self.assertRaises(KeyError):
                self.memory.layers.append_many((
                    self._state("state:after", 20, previous_id="state:before", source_ids=["source:after"]),
                    self._meta("meta:after", 20, source_ids=["missing"]),
                ))
            self.memory.write_meta(self._meta("meta:before", 10))
        self.assertEqual(len(self.memory.layers.records("state")), 1)
        self.assertEqual(len(self.memory.layers.records("meta")), 1)

    def test_existing_memory_layers_database_can_be_opened_and_extended(self):
        # A legacy source has locator metadata without a verifiable file.
        legacy_path = self.root / "legacy.sqlite3"
        legacy = MemoryLayers(legacy_path)
        raw = {"id": "old:source", "kind": "source", "subject": "session:old", "available": 10,
               "capture_start": 10, "capture_end": 10, "locator": "raw:stream"}
        legacy.append(raw)
        legacy.close()
        with EventMemoryService(legacy_path, evidence_root=self.root) as memory:
            self.assertEqual(memory.read_evidence("old:source")["availability_status"], "unverified")
            state = self._state("state:legacy", 10, source_ids=["old:source"])
            state.pop("spatial")
            memory.write_state(state)
            self.assertEqual(memory.layers.get("state:legacy")["source_ids"], ["old:source"])


if __name__ == "__main__":
    unittest.main()
