"""Ground-part review runs on local RGB-D measurements only."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from fragment_fusion import fuse_fragments
from ground_fusion import fuse_ground_parts, ground_part_evidence


def row(tid, box, name="drain_grate"):
    obs = [
        {
            "frame_idx": f,
            "box": list(box),
            "source_track_id": tid,
            "position_m": [0.0, 0.0, 0.0],
            "quality": 0.8,
            "conf": 0.8,
            "source": "test",
            "class_name": name,
            "depth_m": 2.0,
        }
        for f in range(6)
    ]
    return {
        "track_id": tid,
        "class_name": name,
        "observations": obs,
        "num_obs": len(obs),
        "frames": list(range(6)),
        "position_m": [0.0, 0.0, 0.0],
        "best_box": list(box),
        "best_frame": 0,
        "best_score": 0.8,
    }


class GroundPartTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "rgb").mkdir()
        (self.root / "depth").mkdir()
        # Downward camera with one centimetre per pixel on the ground.
        k = np.array([[200.0, 0.0, 120.0], [0.0, 200.0, 120.0], [0.0, 0.0, 1.0]])
        poses = {i: np.diag([1.0, -1.0, -1.0, 1.0]) for i in range(6)}
        self.kw = {"dataset": self.root, "camera_k": k, "poses": poses}
        self.whole = row(17, [95, 60, 145, 180])
        self.part = row(5, [95, 124, 145, 180])
        self.image = np.full((240, 240, 3), 135, dtype=np.uint8)
        self.image[60:180:4, 95:145] = 15
        self.depth = np.full((240, 240), 2.0, dtype=np.float32)
        self.write()

    def write(self):
        for f in range(6):
            cv2.imwrite(str(self.root / "rgb" / f"{f:06d}.png"), self.image)
            np.save(self.root / "depth" / f"{f:06d}.npy", self.depth)

    def test_whole_enclosure_resolves_conflict_without_changing_primary(self):
        # Primary and child boxes are disjoint. Earlier same-frame alternates
        # supply the full enclosure that neither half could provide alone.
        a = row(17, [95, 60, 145, 116])
        a["duplicate_observations"] = row(19, [95, 60, 145, 180])["observations"]
        a["instance_views"] = [{"box": self.whole["best_box"], "frame_idx": 0}]
        a["best_box"] = self.whole["best_box"]
        pair = [a, self.part]
        original = deepcopy(pair)
        out, audit = fuse_fragments(pair, **self.kw)
        self.assertEqual(pair, original)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["track_id"], 17)
        self.assertEqual(out[0]["parts"], [self.part])
        self.assertEqual(out[0]["part_track_ids"], [5])
        self.assertEqual(out[0]["fragment_track_ids"], [5, 17])
        for key, value in a.items():
            self.assertEqual(out[0][key], value)
        self.assertEqual(audit["summary"]["ground_parts"], 1)
        self.assertEqual(audit["merges"][0]["evidence"][0]["visual_frames"], list(range(6)))
        self.assertEqual(out, fuse_fragments(pair[::-1], **self.kw)[0])
        self.assertEqual(out, fuse_ground_parts(out, **self.kw)[0])
        json.dumps([out, audit], allow_nan=False)

    def test_disjoint_objects_with_no_whole_witness_remain_separate(self):
        a = row(1, [95, 60, 145, 116])
        self.assertIsNone(ground_part_evidence(a, self.part, **self.kw))
        a["duplicate_observations"] = self.whole["observations"][:-1]
        self.assertIsNone(ground_part_evidence(a, self.part, **self.kw))

    def test_strip_must_contain_slats_on_both_sides_with_no_pavement_gap(self):
        self.assertIsNotNone(ground_part_evidence(self.whole, self.part, **self.kw))
        for region in (slice(110, 130), slice(60, 120), slice(None)):
            self.image[region] = 135
            self.write()
            self.assertIsNone(ground_part_evidence(self.whole, self.part, **self.kw))

    def test_missing_depth_or_two_levels_abstain(self):
        for p in (self.root / "depth").glob("*.npy"):
            p.unlink()
        self.assertIsNone(ground_part_evidence(self.whole, self.part, **self.kw))
        self.depth[124:] = 1.5
        self.write()
        self.assertIsNone(ground_part_evidence(self.whole, self.part, **self.kw))

    def test_round_cover_needs_rectified_disk_and_compatible_semantics(self):
        whole = row(7, [75, 75, 165, 165], "manhole_cover")
        piece = row(9, [88, 92, 152, 148], "manhole")
        self.assertIsNone(ground_part_evidence(whole, piece, **self.kw))
        self.image[:] = 145
        cv2.circle(self.image, (120, 120), 40, (60, 60, 60), -1)
        self.write()
        proof = ground_part_evidence(whole, piece, **self.kw)
        self.assertEqual(proof["shape"], "cover")
        self.assertIsNone(ground_part_evidence(whole, self.part, **self.kw))
        whole.update(class_name="drain_grate", category_review={"shape": "cover"})
        self.assertIsNone(ground_part_evidence(whole, self.part, **self.kw))

    def test_two_possible_parents_cannot_absorb_a_part(self):
        second = row(20, [93, 60, 147, 180])
        inputs = [second, self.part, self.whole]
        out, audit = fuse_ground_parts(inputs, **self.kw)
        self.assertEqual(inputs, out)
        self.assertEqual(audit["conflicts"][0]["targets"], [17, 20])

    def test_single_frame_or_marked_moving_is_not_enough(self):
        self.part["motion_state"] = "moving"
        out, _ = fuse_ground_parts([self.whole, self.part], **self.kw)
        self.assertEqual(len(out), 2)
        self.part["observations"] = self.part["observations"][:1]
        self.assertIsNone(ground_part_evidence(self.whole, self.part, **self.kw))


if __name__ == "__main__":
    unittest.main()
