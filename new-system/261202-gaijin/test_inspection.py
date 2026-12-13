"""Rule-level tests. Fixtures are isolated from recorded-campus results."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from event_memory import EventMemoryService
from inspection import run_inspection


def source(key, t, path="evidence.txt"):
    return {"id": key, "kind": "source", "subject": "fixture", "locator": path,
            "capture_start": t, "capture_end": t, "available": t, "availability_status": "retained"}


class InspectionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "evidence.txt").write_text("explicit synthetic fixture", encoding="utf-8")
        self.memory = EventMemoryService(self.root / "memory.sqlite3", evidence_root=self.root)
        self.addCleanup(self.memory.close)
        self.anchors = {f"anchor:{i}": [float(i), 0.0, 4.0] for i in range(3)}
        self.memory.write_observation(source("s0", 1))
        self.memory.layers.append({"id": "map:phase1", "kind": "map", "subject": "map", "available": 1,
                                   "coordinate_frame": "world", "version": "base", "source_ids": ["s0"],
                                   "structural_anchors": [{"anchor_id": key, "position_m": value}
                                                          for key, value in self.anchors.items()],
                                   "zones": [{"zone_id": "zone:entrance"}, {"zone_id": "zone:ordinary"}]})
        self.memory.layers.append({"id": "zone:entrance", "kind": "map", "subject": "zone:entrance",
                                   "map_id": "map:phase1", "coordinate_frame": "world", "version": "base",
                                   "source_ids": ["s0"], "available": 1})
        self.memory.layers.append({"id": "zone:ordinary", "kind": "map", "subject": "zone:ordinary",
                                   "map_id": "map:phase1", "coordinate_frame": "world", "version": "base",
                                   "source_ids": ["s0"], "available": 1, "critical": False})
        self.memory.write_state({
            "id": "state:bench", "kind": "state", "subject": "entity:bench", "field": "location_and_condition",
            "previous_id": None, "available": 1, "valid_interval": [1, 1], "source_ids": ["s0"],
            "status": "observed", "class_name": "bench", "description": "固定长椅", "mobility": "immovable",
            "mobility_initial": "immovable", "mobility_changed": False, "mobility_reason": "fixture",
            "position_m": [0, 0, 4], "uncertainty_m": 0.05, "presence": "observed",
            "spatial": {"map_id": "map:phase1", "coordinate_frame": "world"}, "key_facility": True,
        }, meta={
            "id": "meta:bench", "kind": "meta", "subject": "entity:bench", "previous_id": None,
            "available": 1, "source_ids": ["s0"], "volatility_vt": 0.05,
        })

    def segment(self, key, *, drift=0, **updates):
        time = 10 * key
        return {"id": f"segment:{key}", "map_id": "map:phase1", "available": time + 2,
                "source_records": [source(f"s{key}", time)],
                "anchors": [{"anchor_id": anchor_id, "position_m": [xyz[0] + drift, xyz[1], xyz[2]],
                             "source_ids": [f"s{key}"]} for anchor_id, xyz in self.anchors.items()], **updates}

    def events(self):
        return self.memory.read_memory(mode="delta", budget=100)["records"]

    def test_hold_is_one_idempotent_episode(self):
        segment = self.segment(1, drift=0.6, observations=[
            {"id": "o-person", "class_name": "person", "source_ids": ["s1"]},
            {"id": "o-bench", "class_name": "bench", "position_m": [2, 0, 4], "source_ids": ["s1"]},
        ])
        result = run_inspection(self.memory, segment)
        self.assertTrue(result["session_hold"])
        self.assertEqual(result, run_inspection(self.memory, segment))
        self.assertEqual(["alignment_hold"], [event["event_type"] for event in self.events()])
        self.assertEqual([], result["state_ids"])

    def test_static_revisit_reduces_volatility_and_remains_causal(self):
        old_live = self.memory.read_memory(mode="live", as_of=1)
        old_meta = self.memory.read_memory(mode="meta", as_of=1)
        run_inspection(self.memory, self.segment(1, observations=[
            {"id": "stable", "class_name": "bench", "position_m": [0.10, 0, 4], "source_ids": ["s1"],
             "description": "步道旁金属凳", "uncertainty_m": 0.05},
        ]))
        self.assertEqual([], self.events())
        self.assertLess(self.memory.read_memory(mode="meta")["records"][0]["volatility_vt"], .05)
        self.assertEqual(old_live, self.memory.read_memory(mode="live", as_of=1))
        self.assertEqual(old_meta, self.memory.read_memory(mode="meta", as_of=1))

    def test_weak_move_preserves_live_then_promotes_with_second_segment(self):
        for key in (1, 2):
            def review():
                return {"decision": "accepted", "reviewer_id": "fixture-reviewer", "source_ids": [f"s{key}"]}
            observation = {"id": f"move-{key}", "class_name": "bench", "entity_id": "entity:bench",
                           "position_m": [1.5, 0, 4], "uncertainty_m": 0.04, "source_ids": [f"s{key}"],
                           "reid_review": review()}
            run_inspection(self.memory, self.segment(key, observations=[observation]))
            current = self.memory.read_memory(mode="live")["records"][0]
            if key == 1:
                self.assertEqual([0, 0, 4], current["position_m"])
                self.assertEqual("MULTI-HYPOTHESIS", current["update_action"])
        self.assertEqual([1.5, 0, 4], current["position_m"])
        self.assertTrue(current["mobility_changed"])
        self.assertEqual("immovable", current["mobility_initial"])
        self.assertEqual("movable", current["mobility"])
        self.assertEqual(["facility_change_candidate", "immovable_object_moved"],
                         [event["event_type"] for event in self.events()])

    def test_depth_visibility_distinguishes_absence_from_occlusion(self):
        def replay(key, level):
            frames = []
            new_sources = [source(f"s{key}", 10 * key)]
            for i in (0, 1):
                capture = 10 * key + i
                source_id = f"s:{key}:{i}"
                path = f"depth-{key}-{i}.npy"
                np.save(self.root / path, np.full((9, 9), level))
                new_sources += [source(source_id, capture), source(source_id + "d", capture, path)]
                transform = np.eye(4)
                transform[0, 3] = i * 0.4
                frames.append({"frame_id": i, "source_id": source_id, "depth_source_id": source_id + "d",
                               "timestamp": capture, "camera_to_world": transform.tolist(),
                               "intrinsics": {"fx": 4, "fy": 4, "cx": 4, "cy": 4}})
            check = {"entity_id": "entity:bench", "views": [
                {"frame_id": i, "detector_opportunity": True, "negative_evidence": True} for i in (0, 1)
            ]}
            run_inspection(self.memory, self.segment(key, source_records=new_sources, frames=frames, absence_checks=[check]))
        replay(1, 1.5)
        self.assertEqual("coverage_gap", self.events()[-1]["event_type"])
        self.assertEqual("observed", self.memory.read_memory(mode="live")["records"][0]["presence"])
        replay(2, 8.0)
        self.assertEqual("facility_absent_at_prior", self.events()[-1]["event_type"])
        self.assertEqual("absent_at_prior", self.memory.read_memory(mode="live")["records"][0]["presence"])

    def test_passage_continuation_and_recovery_share_subject(self):
        for key, status in enumerate(("blocked", "blocked", "clear"), start=1):
            check = {"zone_id": "zone:entrance", "status": status, "source_ids": [f"s{key}"],
                     "review": {"decision": "accepted", "reviewer_id": "fixture-reviewer", "source_ids": [f"s{key}"]}}
            run_inspection(self.memory, self.segment(key, passages=[check]))
        events = self.events()
        self.assertEqual(len({event["subject"] for event in events}), 1)
        self.assertEqual(events[0]["id"], events[1]["previous_episode_id"])
        self.assertEqual(events[1]["id"], events[2]["previous_episode_id"])
        self.assertEqual("resolved", events[2]["lifecycle"])
        self.assertEqual({"blocked_episodes": 1, "blocked_visits": 2, "recovery_visits": 1},
                         self.memory.read_memory(mode="meta", subject="zone:entrance")["records"][0]["passage_counts"])

    def test_noncritical_zone_does_not_publish_safety_event(self):
        segment = self.segment(1, passages=[{"zone_id": "zone:ordinary", "status": "blocked", "source_ids": ["s1"],
                                            "review": {"decision": "accepted", "reviewer_id": "fixture",
                                                       "source_ids": ["s1"]}}])
        result = run_inspection(self.memory, segment)
        self.assertEqual([], self.events())
        self.assertEqual("IGNORED_NONCRITICAL_PASSAGE", result["decisions"][0]["decision"])

    def test_human_motion_vlm_and_transaction_rollback(self):
        segment = self.segment(1, source_records=[source("s1", 10), source("s1-t", 11)], observations=[
            {"id": "cart", "class_name": "cart", "position_m": [2, 0, 4], "mobility": "movable",
             "mobility_reason": "VLM fixture", "source_ids": ["s1", "s1-t"], "trajectory": [
                 {"position_m": [0, 0, 4], "timestamp": 10, "source_ids": ["s1"], "uncertainty_m": 0.04},
                 {"position_m": [2, 0, 4], "timestamp": 11, "source_ids": ["s1-t"], "uncertainty_m": 0.04},
             ]},
            {"id": "person", "class_name": "person", "action": "拉小推车", "source_ids": ["s1"],
             "involved_objects": [{"observation_id": "cart"}]},
            {"id": "vest", "class_name": "reflective vest", "source_ids": ["s1"]},
        ], proposals=[{"id": "bad", "operation": "DELETE", "source_ids": ["s1"]}])
        with self.assertRaises(ValueError):
            run_inspection(self.memory, segment)
        self.assertEqual([], self.events())
        self.assertEqual(1, self.memory.read_memory(mode="live")["count"])
        with self.assertRaises(KeyError):
            self.memory.layers.get("s1")
        segment["proposals"] = [{"id": "ok", "operation": "REMOVE", "entity_id": "entity:bench", "source_ids": ["s1"]}]
        run_inspection(self.memory, segment)
        events = self.events()
        self.assertEqual(["dynamic_object_motion", "human_object_interaction", "vlm_change_proposal"],
                         [event["event_type"] for event in events])
        self.assertEqual(events[0]["participants"], events[1]["participants"])
        self.assertEqual("candidate", events[2]["status"])
        self.assertEqual(2, self.memory.read_memory(mode="live")["count"])


if __name__ == "__main__":
    unittest.main()
