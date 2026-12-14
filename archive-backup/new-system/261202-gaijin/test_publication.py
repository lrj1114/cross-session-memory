"""Integration checks for release inputs, reproducibility and Policy RSI."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from inspection import InspectionPolicy, run_inspection
from policy_replay import evaluate, propose
from publication import publish, verify_release
from recording import RGBDRecording, prepare_segment, write_json


class PublicationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "evidence.txt").write_text("synthetic archive evidence", encoding="utf-8")
        self.parent = self.root / "phase1"
        self.policy = InspectionPolicy()
        self.manifest = publish(self.parent, self.baseline, recording_id="one", evidence_root=self.root,
                                rule={"version": self.policy.version}, input_sha256="fixture")

    def source(self, key, t):
        return {"id": key, "kind": "source", "subject": "fixture", "locator": "evidence.txt",
                "capture_start": t, "capture_end": t, "available": t, "availability_status": "retained"}

    def baseline(self, memory, _parent):
        memory.write_observation(self.source("before", 1))
        memory.layers.append({
            "id": "map:phase1", "kind": "map", "subject": "map", "available": 1, "coordinate_frame": "world",
            "version": "baseline", "source_ids": ["before"], "structural_anchors": [
                {"anchor_id": f"a{index}", "position_m": [index, 0, 4]} for index in range(3)
            ],
        })
        return {"as_of": 1, "map_id": "map:phase1", "coordinate_frame": "world"}

    def segment(self, offset=.6):
        return {
            "id": "hold", "recording_id": "held-out", "map_id": "map:phase1", "available": 11,
            "source_records": [self.source("after", 10)],
            "anchors": [{"anchor_id": f"a{index}", "source_ids": ["after"],
                         "position_m": [index + offset, 0, 4]} for index in range(3)],
            "observations": [{"id": "person", "kind": "human", "source_ids": ["after"]}],
        }

    def publish_inspection(self, output, segment=None):
        def writer(memory, parent):
            audit = run_inspection(memory, segment or self.segment(), self.policy)
            return {**audit, "as_of": audit["available"], "coordinate_frame": parent["coordinate_frame"]}

        return publish(output, writer, parent=self.parent, recording_id="two", evidence_root=self.root,
                       rule={"version": self.policy.version}, input_sha256="fixture-phase2")

    def test_repeated_publication_and_failed_retry_leave_same_files(self):
        output = self.root / "phase2"
        first = self.publish_inspection(output)
        self.assertEqual(first, self.publish_inspection(output))
        self.assertEqual(first, self.publish_inspection(self.root / "phase2-repeat"))
        with self.assertRaises(FileExistsError):
            self.publish_inspection(output, self.segment(offset=.0))
        self.assertEqual(first, verify_release(output, evidence_root=self.root))
        self.assertEqual(self.manifest, verify_release(self.parent))

    def test_backdated_revision_cannot_publish(self):
        output = self.root / "invalid"

        def writer(memory, parent):
            memory.write_observation(self.source("backdated", 1))
            return {"as_of": 11, "map_id": parent["map_id"], "coordinate_frame": parent["coordinate_frame"]}

        with self.assertRaisesRegex(ValueError, "parent's as-of"):
            publish(output, writer, parent=self.parent, recording_id="two", evidence_root=self.root,
                    rule={"version": self.policy.version}, input_sha256="fixture")
        self.assertFalse(output.exists())
        self.assertEqual(self.manifest, verify_release(self.parent))

    def test_tampered_evidence_fails_release_verification(self):
        (self.root / "evidence.txt").write_text("tampered archive evidence", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "verification"):
            verify_release(self.parent, evidence_root=self.root)

    def test_independent_policy_replay_can_accept_and_reject(self):
        segment_file = self.root / "held-out.json"
        write_json(segment_file, self.segment(offset=.33))
        suite_definition = {
            "training_cutoff": 2,
            "budget": {"max_linked_evidence_bytes": 4096, "max_database_delta_bytes": 1024 * 1024},
            "cases": [{
                "parent": "phase1", "segments": "held-out.json", "reviewer_id": "fixture-reviewer",
                "expected": [[{"event_type": "human_activity"}]],
            }],
        }
        suite = self.root / "suite.json"
        write_json(suite, suite_definition)
        accepted = evaluate(suite, self.policy, InspectionPolicy(version="test-dot-35", tau_align_m=.35),
                            self.root / "accepted.json", evidence_root=self.root)
        self.assertEqual("policy_release", accepted["kind"])
        self.assertEqual(0, accepted["metrics"]["candidate"]["unsupported"])
        self.assertEqual(1, accepted["metrics"]["candidate"]["matched"])
        self.assertEqual(1, accepted["metrics"]["current"]["missed"])
        rejected = evaluate(suite, self.policy, InspectionPolicy(version="test-dot-25", tau_align_m=.25),
                            self.root / "rejected.json", evidence_root=self.root)
        self.assertEqual("policy_rejection", rejected["kind"])

    def test_feedback_proposal_is_bounded_and_time_aware(self):
        from event_memory import EventMemoryService

        with EventMemoryService(self.root / "trial.sqlite3", evidence_root=self.root) as memory:
            self.baseline(memory, None)
            audit = run_inspection(memory, self.segment(), self.policy)
            memory.report_feedback(audit["event_ids"][0], "false_alignment_hold", ["after"], "fixture",
                                   available=12)
            with self.assertRaisesRegex(ValueError, "feedback"):
                propose(memory, self.policy, as_of=11, version="test")
            result = propose(memory, self.policy, as_of=12, version="test")
            self.assertEqual(.35, result["policy"]["tau_align_m"])
            self.assertEqual("tau_align_m", result["adjustment"]["field"])

    def test_adapter_keeps_unlocalized_absence_evidence_out_of_geometry(self):
        for folder in ("rgb", "depth"):
            (self.root / folder).mkdir()
        write_json(self.root / "timestamps.json", [10, 11])
        write_json(self.root / "camera_info.json", {"intrinsics": np.eye(3).tolist()})
        for idx in range(2):
            Image.new("RGB", (4, 4)).save(self.root / "rgb" / f"{idx:06d}.png")
            np.save(self.root / "depth" / f"{idx:06d}.npy", np.ones((4, 4), dtype=np.float32))
        annotations = self.root / "absences.json"
        write_json(annotations, {"absence_checks": [{"entity_id": "entity:bench", "views": [
            {"frame_id": 0, "detector_opportunity": True, "negative_evidence": True},
            {"frame_id": 1, "detector_opportunity": True, "negative_evidence": True},
        ]}]})
        localization = self.root / "localization.json"
        write_json(localization, {"recording_id": "two", "coordinate_frame": "world", "query_pose_used": False,
                    "algorithm": "fixture", "frames": [
                        {"timestamp": 10, "frame_id": 0, "status": "localized", "world_T_camera": np.eye(4).tolist()},
                        {"timestamp": 11, "frame_id": 1, "status": "unlocalized"},
                    ]})
        segment = prepare_segment(RGBDRecording(self.root, "two"), map_id="map:phase1", coordinate_frame="world",
                                  evidence_root=self.root, annotations_path=annotations, localization_path=localization)
        check, = segment["absence_checks"]
        self.assertEqual([0], [view["frame_id"] for view in check["views"]])
        self.assertEqual([1], check["unlocalized_frame_ids"])
        self.assertIn("source:two:frame-000001:rgb", check["source_ids"])


if __name__ == "__main__":
    unittest.main()
