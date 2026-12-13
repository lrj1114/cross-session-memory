"""Tests for depth-filtered SceneLM proposals without a model service."""

from copy import deepcopy
import unittest

import numpy as np
from PIL import Image

from event_memory import EventMemoryService
from inspection import run_inspection
from scene_proposals import propose_scenes
import test_inspection as fixtures


class SceneProposalTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.InspectionTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        evidence = self.fixture.root
        depth = np.full((9, 9), 8.0)
        Image.new("RGB", (9, 9), color="white").save(evidence / "rgb.png")
        np.save(evidence / "depth.npy", depth)
        self.segment = self.fixture.segment(1, source_records=[
            fixtures.source("s1", 10), fixtures.source("rgb", 10, "rgb.png"),
            fixtures.source("depth", 10, "depth.npy"),
        ], frames=[{
            "frame_id": 0, "timestamp": 10, "source_id": "rgb", "depth_source_id": "depth",
            "camera_to_world": np.eye(4).tolist(), "intrinsics": {"fx": 4, "fy": 4, "cx": 4, "cy": 4},
        }])

    def test_visible_prior_and_rgb_are_exposed_without_writing_to_readonly_parent(self):
        inputs = deepcopy(self.segment)
        calls = []

        def provider(image, visible):
            self.assertEqual("RGB", image.mode)
            self.assertEqual(["entity:bench"], [row["entity_id"] for row in visible])
            self.assertEqual("clear_behind_prior", visible[0]["visibility"])
            calls.append(visible)
            return [
                {"operation": "REMOVE", "entity_id": "entity:bench", "description": "原位置可能缺席"},
                {"operation": "EDIT", "entity_id": "invented", "description": "未知对象"},
                {"operation": "ADD", "entity_id": None, "class_name": "person", "description": "一位行人"},
                {"operation": "ADD", "entity_id": None, "class_name": "traffic_cone", "description": "疑似有路锥"},
            ]

        parent_path = self.fixture.root / "memory.sqlite3"
        with EventMemoryService(parent_path, evidence_root=self.fixture.root, read_only=True) as parent:
            output = propose_scenes(parent, self.segment, provider=provider)
            self.assertEqual(inputs, self.segment)
            self.assertEqual(["REMOVE", "ADD"], [row["operation"] for row in output["proposals"]])
            self.assertEqual(2, output["scene_proposal_generation"]["generated_count"])
            self.assertEqual(1, len(calls))
            with self.assertRaises(KeyError):
                parent.layers.get("rgb")

        service = self.fixture.memory
        result = run_inspection(service, output)
        self.assertEqual(2, len(result["event_ids"]))
        self.assertEqual(1, service.read_memory(mode="live")["count"])
        for row in service.read_memory(mode="delta")["records"]:
            self.assertEqual("candidate", row["status"])
            self.assertEqual("pending_verification", row["proposal"]["disposition"])
            self.assertEqual({"rgb", "depth"}, set(row["source_ids"]))

    def test_alignment_hold_skips_model_entirely(self):
        def unexpected(*_):
            self.fail("provider must remain unused on SESSION_HOLD")
        self.segment["anchors"][0]["position_m"][0] += 1.5
        output = propose_scenes(self.fixture.memory, self.segment, provider=unexpected)
        self.assertFalse(output["scene_proposal_generation"]["alignment"]["passed"])
        self.assertEqual([], output["proposals"])

    def test_occluded_prior_is_filtered_before_model(self):
        np.save(self.fixture.root / "depth.npy", np.full((9, 9), 2.0))
        def provider(_image, visible):
            self.assertEqual([], visible)
            return [{"operation": "REMOVE", "entity_id": "entity:bench", "description": "被遮挡"}]
        output = propose_scenes(self.fixture.memory, self.segment, provider=provider)
        self.assertEqual([], output["proposals"])
        self.assertEqual([0], output["scene_proposal_generation"]["processed_frames"])


if __name__ == "__main__":
    unittest.main()
