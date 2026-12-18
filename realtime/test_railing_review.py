"""CPU-only checks for railing review, physical gaps and source conservation."""

import json
import unittest
from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np
import railing_review as review

# The camera looks along +Y with image-down opposite to map-up.
K = np.array([[500.0, 0.0, 250.0], [0.0, 500.0, 150.0], [0.0, 0.0, 1.0]])
POSE = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
POSES = {f: POSE for f in range(12)}


def track(i, box, *, frames=range(8), depth=5.0, label="railing", quality=0.7):
    x, y, r, b = box
    position = [(x + r - 500) * depth / 1000, depth, 1 - (y + b - 300) * depth / 1000]
    obs = [
        {
            "frame_idx": f,
            "box": list(box),
            "quality": quality,
            "position_m": position,
            "source_track_id": i,
            "class_name": label,
            "conf": 0.8,
            "source": "sample",
            "depth_m": depth,
        }
        for f in frames
    ]
    return {
        "track_id": i,
        "class_name": label,
        "num_obs": len(obs),
        "observations": obs,
        "frames": list(frames),
        "best_frame": frames[0],
        "best_box": list(box),
        "position_m": position,
        "merged_track_ids": [i],
    }


def provenance(rows):
    counts = Counter()
    for t in rows:
        for o in t["observations"] + t.get("duplicate_observations", []):
            counts[json.dumps(o, sort_keys=True)] += 1
        counts.update(provenance(t.get("parts", [])))
    return counts


def evidence(t, label):
    scores = dict.fromkeys(review._PROMPTS, 0.1)
    scores[label] = 0.31
    return [
        {"frame_idx": o["frame_idx"], "box": o["box"], "crop": scores, "context": scores}
        for o in t["observations"][:4]
    ]


def run(rows, labels=None):
    labels = labels or {}
    views = {t["track_id"]: evidence(t, labels.get(t["track_id"], "rail")) for t in rows}
    with patch.object(review, "_classify", return_value=views):
        return review.review_railings(rows, dataset=None, poses=POSES, camera_k=K)


class RailingTests(unittest.TestCase):
    def test_shared_facility_preserves_end_posts_and_independent_bin(self):
        left = track(2, [25, 180, 195, 250])
        right = track(5, [245, 180, 355, 250])
        left["duplicate_observations"] = [dict(left["observations"][0], source_track_id=7)]
        left["merged_track_ids"].append(7)
        left["parts"] = [track(11, [33, 200, 42, 243])]
        left["part_track_ids"] = [11]
        duplicate = track(13, [28, 181, 192, 248])
        part = track(17, [31, 183, 121, 249], frames=range(2))
        bin_row = track(21, [187, 191, 251, 250])
        held = track(23, [16, 120, 38, 150])
        rows = [left, right, duplicate, part, bin_row, held]
        old = deepcopy(rows)
        labels = {21: "bin", 23: "light"}
        out, audit = run(rows, labels)
        self.assertEqual(old, rows)
        self.assertEqual(out, run(rows[::-1], labels)[0])
        self.assertEqual(provenance(rows), provenance(out + audit["held"]))
        self.assertEqual(audit["held"], [held])
        self.assertEqual([t["class_name"] for t in out], ["railing", "trash_can"])
        row = out[0]
        self.assertEqual(row["railing_track_ids"], [2, 5, 13, 17])
        self.assertEqual(row["part_track_ids"], [11, 17])
        self.assertEqual(row["merged_track_ids"], [2, 5, 7, 13])
        self.assertEqual(row["best_box"], [25, 180, 355, 250])
        self.assertEqual(row["num_obs"], 8)
        self.assertEqual(len(row["railing_sections"]), 2)
        self.assertEqual(row["railing_geometry"]["blocker_id"], 21)
        self.assertAlmostEqual(row["railing_geometry"]["length_m"], 3.3)
        self.assertAlmostEqual(row["railing_geometry"]["gap_m"], 0.5)
        for v in row["instance_views"]:
            self.assertCountEqual(v["component_boxes"], [left["best_box"], right["best_box"]])
        json.dumps([out, audit], allow_nan=False)

    def test_access_gaps_far_depth_and_single_witness_are_not_facilities(self):
        left = track(1, [25, 180, 195, 250])
        right = track(2, [245, 180, 355, 250])
        for neighbor, blockers in (
            (right, []),
            (right, [track(3, [180, 180, 255, 250], frames=[1], label="trash_can")]),
            (right, [track(3, [180, 180, 255, 250], depth=2.0, label="trash_can")]),
            (track(2, [305, 180, 435, 250]), [track(3, [192, 180, 312, 250], label="trash_can")]),
            (track(2, [195, 180, 335, 250], depth=9.0), []),
            (track(2, [195, 180, 335, 250], frames=range(4)), []),
        ):
            out, audit = run([left, neighbor, *blockers])
            self.assertFalse(audit["merges"])
            self.assertEqual(len(out), 2 + len(blockers))

    def test_side_by_side_panels_do_not_chain_across_a_third(self):
        rows = [track(i, [30 + 120 * i, 180, 150 + 120 * i, 250]) for i in range(3)]
        out, audit = run(rows)
        self.assertEqual(len(out), 2)
        self.assertEqual(len(audit["merges"]), 1)
        self.assertEqual(len(audit["merges"][0]["member_ids"]), 2)

    def test_temporal_alternation_and_same_frame_veto(self):
        a = track(1, [30, 180, 185, 250], frames=[0, 2, 4, 6])
        b = track(2, [35, 180, 188, 250], frames=[1, 3, 5, 7])
        out, audit = run([a, b])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["frames"], list(range(8)))
        self.assertEqual(len(audit["links"][0]["projected"]), 4)
        b["observations"].append(track(2, [240, 180, 395, 250], frames=[4])["observations"][0])
        self.assertEqual(len(run([a, b])[0]), 2)

    def test_context_votes_on_oversized_roof_cannot_make_a_bin(self):
        mixed = track(1, [40, 176, 104, 248])
        for o in mixed["observations"][:4]:
            o["box"] = [10, 0, 510, 270]
            o["truncated"] = True
        out, audit = run([mixed], {1: "bin"})
        self.assertFalse(out)
        self.assertEqual(audit["held"], [mixed])

    def test_narrow_crop_and_vehicle_remain_reviewable(self):
        rows = [track(5, [45, 182, 67, 249]), track(7, [90, 100, 230, 250])]
        out, audit = run(rows, {5: "wall", 7: "wheel"})
        self.assertFalse(out)
        self.assertEqual(audit["held"], rows)
        self.assertEqual(audit["rows"][1]["reason"], "vehicle_or_mixed_track")

    def test_pillar_needs_two_observations_and_an_unclipped_shaft(self):
        t = track(8, [90, 20, 150, 250])
        t["observations"][1]["truncated"] = True
        with patch.object(review, "_beam_support", side_effect=lambda o, d: o["frame_idx"] < 2):
            out, _ = run([t], {8: "post"})
            self.assertEqual(out[0]["class_name"], "pillar")
            self.assertEqual(out[0]["frames"], [0, 1])
            self.assertEqual(provenance([t]), provenance(out))
            t["observations"][0]["truncated"] = True
            self.assertFalse(run([t], {8: "post"})[0])

    def test_pickets_require_repeated_stripes(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            (root / "rgb").mkdir()
            o = track(1, [1, 1, 33, 22])["observations"][0]
            image = np.full((25, 36), 70, dtype=np.uint8)
            path = str(root / "rgb" / "000000.png")
            cv2.imwrite(path, image)
            self.assertFalse(review._pickets(o, root))
            image[:, ::4] = 170
            cv2.imwrite(path, image)
            self.assertTrue(review._pickets(o, root))


if __name__ == "__main__":
    unittest.main()
