"""Instance identity and part attribution. CPU only, no sensor or model needed."""

import copy
import gzip
import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from instance_fusion import fuse_instances
from verify_instance_fusion import verify


def sample(tid, *, cls="sign", frames=(1, 2, 3, 4), box=(10, 10, 80, 80), x=0, depth=5, quality=0.8):
    obs = [
        {
            "frame_idx": f,
            "source": "detector",
            "class_name": cls,
            "conf": quality,
            "quality": quality,
            "position_m": [x, 0, depth],
            "box": list(box),
            "depth_m": depth,
            "truncated": False,
        }
        for f in frames
    ]
    return {
        "track_id": tid,
        "class_name": cls,
        "frames": list(frames),
        "num_obs": len(obs),
        "best_box": list(box),
        "best_frame": frames[0],
        "best_score": quality,
        "observations": obs,
        "position_m": [x, 0, depth],
        "dimensions_m": [1, 1, 1],
    }


def provenance(rows):
    """Every source frame must appear exactly once, including secondary crops."""
    counts = Counter()
    for t in rows:
        for o in t["observations"] + t.get("duplicate_observations", []):
            counts[o.get("source_track_id", t["track_id"]), o["frame_idx"]] += 1
        counts.update(provenance(t.get("parts", [])))
    return counts


class TestFusion(unittest.TestCase):
    def test_same_frame_same_sign_one_vote_per_frame(self):
        raw = [sample(7), sample(8, box=(15, 15, 75, 75), quality=0.9)]
        raw[0]["observations"][0]["parts"] = [{"class_name": "glyph"}]
        before = copy.deepcopy(raw)
        merged, audit = fuse_instances(raw)
        self.assertEqual(raw, before)
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["merged_track_ids"], [7, 8])
        self.assertEqual(merged[0]["num_obs"], 4)
        self.assertEqual(merged[0]["best_box"], [15, 15, 75, 75])
        self.assertEqual(merged[0]["class_votes"], {"sign": 3.6})
        self.assertEqual(provenance(raw), provenance(merged))
        self.assertEqual(audit["summary"]["embedded_part_observations"], 1)
        self.assertEqual(fuse_instances(raw[::-1])[0], merged)
        json.dumps(audit, allow_nan=False)

    def test_semantic_review_survives_new_best_frame(self):
        a, b = sample(5), sample(8, quality=0.95)
        a["semantic_review"] = {"views": [{"frame": 3, "box": a["best_box"], "action": "accept"}]}
        b["semantic_review"] = {"views": [{"frame": 3, "box": b["best_box"], "action": "hold"}]}
        merged, _ = fuse_instances([a, b])
        self.assertEqual(merged[0]["best_frame"], 3)
        self.assertEqual(merged[0]["observations"][2]["source_track_id"], 5)

    def test_disjoint_box_or_depth_is_a_veto(self):
        for patch in [{"box": [90, 90, 150, 150]}, {"depth_m": 7.2}]:
            a, b = sample(1), sample(2)
            b["observations"][2].update(patch)
            merged, audit = fuse_instances([a, b])
            self.assertEqual(len(merged), 2)
            self.assertEqual(audit["conflicts"][0]["separate_frames"], [3])

    def test_clipped_nested_crops_abstain_but_disjoint_crops_still_veto(self):
        a, b = [sample(tid, frames=range(10)) for tid in (1, 2)]
        # A drifted track median must be corroborated with same-view map estimates.
        b["position_m"][0] = 0.8
        a["observations"][0].update(box=[0, 10, 30, 130], truncated=True)
        b["observations"][0].update(box=[0, 25, 30, 120], truncated=True, depth_m=5.9)
        merged, log = fuse_instances([a, b])
        self.assertEqual(len(merged), 1)
        self.assertNotIn(0, log["merges"][0]["evidence"][0]["supported_frames"])
        b["observations"][0].update(box=[0, 200, 30, 300])
        self.assertEqual(len(fuse_instances([a, b])[0]), 2)

    def test_split_respects_conflict_even_with_one_erroneous_depth_estimate(self):
        a, b = [sample(tid, frames=range(12)) for tid in (1, 2)]
        for o in b["observations"][6:]:
            o["box"] = [95, 10, 165, 80]
            o["position_m"] = [1.6, 0, 5]
        b["observations"][8]["position_m"] = [0, 0, 5]
        result, log = fuse_instances([a, b])
        self.assertEqual(len(log["merges"]), 1)
        self.assertEqual(len(log["splits"]), 1)
        self.assertIn(8, result[1]["frames"])
        self.assertEqual(provenance([a, b]), provenance(result))

    def test_compatible_bridge_cannot_join_incompatible_endpoints(self):
        a, b, c = sample(1, x=-0.4), sample(2), sample(3, x=0.4)
        merged, _ = fuse_instances([a, b, c])
        self.assertEqual([t["merged_track_ids"] for t in merged], [[1, 2], [3]])

    def test_part_does_not_vote_on_parent_geometry(self):
        car = sample(1, cls="car")
        plate = sample(2, cls="car", x=0.3, box=(20, 20, 34, 25), quality=1.0)
        merged, audit = fuse_instances([car, plate])
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["best_box"], car["best_box"])
        self.assertEqual(merged[0]["position_m"], car["position_m"])
        self.assertEqual(provenance(merged), provenance([car, plate]))
        self.assertEqual(audit["parts"][0]["parent_id"], 1)
        self.assertEqual(merged[0]["part_track_ids"], [2])

    def test_semantic_hint_needs_unambiguous_geometry(self):
        part = dict(sample(1, cls="trash_can", box=(30, 20, 40, 30)), part_of_class="sign", part_label="字")
        wrong_depth = sample(2, depth=6)
        other = sample(3, cls="door")
        target = sample(4)
        ambiguous = sample(5, box=(20, 10, 90, 80))
        for candidates in ([], [wrong_depth], [other], [target, ambiguous]):
            merged, audit = fuse_instances([part, *candidates])
            self.assertEqual(audit["unresolved_parts"][0]["track_id"], 1)
            self.assertNotIn(1, [t["track_id"] for t in merged])
        merged, audit = fuse_instances([part, target])
        self.assertEqual(merged[0]["part_track_ids"], [1])
        self.assertFalse(audit["unresolved_parts"])

    def test_moving_car_not_a_static_parent(self):
        car = dict(sample(1, cls="car"), motion_state="moving")
        child = dict(sample(2, box=(20, 20, 40, 40)), part_of_class="car")
        merged, audit = fuse_instances([car, child])
        self.assertFalse(merged)
        self.assertEqual(len(audit["held_motion"]), 1)
        self.assertEqual(len(audit["unresolved_parts"]), 1)

    def test_disjoint_fragments_require_reciprocal_projection_and_baseline(self):
        raw = [sample(1), sample(2, frames=[10, 12, 15], x=0.15)]
        k = np.array([[80, 0, 45], [0, 80, 45], [0, 0, 1]])
        poses = {f: np.eye(4) for row in raw for f in row["frames"]}
        self.assertEqual(len(fuse_instances(raw)[0]), 2)
        self.assertEqual(len(fuse_instances(raw, poses=poses, camera_k=k)[0]), 2)
        for f in raw[1]["frames"]:
            poses[f][0, 3] = 0.6
        merged, audit = fuse_instances(raw, poses=poses, camera_k=k)
        self.assertEqual(len(merged), 1)
        self.assertEqual(audit["merges"][0]["evidence"][0]["reason"], "reciprocal_reprojection")
        for o in raw[1]["observations"]:
            o["box"] = [80, 0, 100, 30]
        self.assertEqual(len(fuse_instances(raw, poses=poses, camera_k=k)[0]), 2)

    def test_fail_on_bad_support(self):
        with self.assertRaises(ValueError):
            fuse_instances([sample(2), sample(2)])
        with self.assertRaises(ValueError):
            fuse_instances([sample(2, frames=(1, 1, 2, 3))])

    def test_run_audit_finds_edited_secondary_boxes(self):
        raw = [sample(1), sample(2)]
        result, log = fuse_instances(raw)
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            reviewed = folder / "reviewed"
            reviewed.mkdir()
            (folder / "tracks.json").write_text(json.dumps(raw))
            (folder / "tentative_tracks.json").write_text("[]")
            (reviewed / "semantic_audit.json").write_text(
                json.dumps({"rows": [{"track_id": i, "action": "keep"} for i in (1, 2)]})
            )
            (reviewed / "instance_fusion.json").write_text(json.dumps(log))
            (reviewed / "tracks.json").write_text(json.dumps(result))
            self.assertEqual(verify(folder, reviewed)["alternate"], 4)
            result[0]["duplicate_observations"][0]["box"][0] += 3
            (reviewed / "tracks.json").write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "Modified source observation"):
                verify(folder, reviewed)

    def test_furniture_partition_conserves_raw_parts_and_uses_refined_geometry(self):
        raw = [sample(7, cls="furniture"), sample(8, cls="furniture"), sample(9, cls="shelf", x=2)]

        def views(x):
            return [{"frame_idx": f, "box": [30, 30, 90, 90], "position_m": [x, 0, 5],
                     "dimensions_m": [0.8, 0.5, 0.9], "depth_m": 5, "conf": .9,
                     "quality": .8 + f / 100, "source": "refined"}
                    for f in (2, 4, 9)]

        decision = {
            "consumed_track_ids": [7],
            "instances": [
                {"template_track_id": 7, "instance_type": "chair", "main_keys": [[7, 1], [8, 1], [7, 2]],
                 "part_keys": [[8, 2]], "evidence": views(.2)},
                {"template_track_id": 7, "instance_type": "table", "main_keys": [[7, 3], [8, 4]],
                 "part_keys": [], "evidence": views(1.0)},
            ],
            "held": [{"key": [8, 3], "reason": "mixed"}, {"key": [7, 4], "reason": "background"}],
        }

        def resolve(merged):
            self.assertEqual([t["track_id"] for t in merged], [7, 9])
            self.assertEqual(len(merged[0]["duplicate_observations"]), 4)
            return decision

        before = copy.deepcopy(raw)
        result, log = fuse_instances(raw, furniture_resolver=resolve)
        self.assertEqual(raw, before)
        self.assertEqual([t["track_id"] for t in result], [7, 9, 10])
        # IDs of withheld raw tracks and retired split segments stay reserved.
        from itertools import count
        ids = count(14)
        reserved, _ = fuse_instances(raw, furniture_resolver=resolve, track_ids=ids)
        self.assertEqual([t["track_id"] for t in reserved], [7, 9, 14])
        self.assertEqual(next(ids), 15)
        chair, shelf, table = result
        self.assertEqual((chair["instance_type"], shelf["class_name"], table["instance_type"]), ("chair", "shelf", "table"))
        self.assertEqual(chair["best_frame"], 9)
        self.assertEqual(chair["best_box"], [30, 30, 90, 90])
        self.assertEqual(chair["position_m"], [.2, 0, 5])
        self.assertEqual(chair["frames"], [1, 2])
        self.assertEqual(chair["part_track_ids"], [8])
        self.assertEqual(provenance(raw), provenance([*result, *log["held_furniture"]]))
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            reviewed = folder / "reviewed"
            reviewed.mkdir()
            (folder / "tracks.json").write_text(json.dumps(raw))
            (folder / "tentative_tracks.json").write_text("[]")
            (reviewed / "semantic_audit.json").write_text(
                json.dumps({"rows": [{"track_id": i, "action": "keep"} for i in (7, 8, 9)]})
            )
            (reviewed / "instance_fusion.json").write_text(json.dumps(log))
            (reviewed / "tracks.json").write_text(json.dumps(result))
            audit = verify(folder, reviewed)
            self.assertEqual((audit["source_observations"], audit["held_furniture"], audit["refined_furniture_views"]),
                             (12, 2, 6))
            result[0]["best_box"] = [40, 40, 80, 80]
            (reviewed / "tracks.json").write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "Invalid final instance"):
                verify(folder, reviewed)
        hold = decision["held"].pop()
        with self.assertRaisesRegex(ValueError, "missing source observations"):
            fuse_instances(raw, furniture_resolver=resolve)
        decision["held"].extend([hold, hold])
        with self.assertRaisesRegex(ValueError, "repeated furniture observation"):
            fuse_instances(raw, furniture_resolver=resolve)

    def test_mixed_track_split_requires_persistent_spatial_jump(self):
        left, switch = [sample(tid, frames=range(8)) for tid in (1, 2)]
        for o in switch["observations"][4:]:
            o["box"] = [95, 10, 165, 80]
        untouched, log = fuse_instances([left, switch])
        self.assertEqual(len(untouched), 2)
        self.assertFalse(log["splits"])
        for o in switch["observations"][4:]:
            o["position_m"] = [1.4, 0, 5]
        result, log = fuse_instances([left, switch])
        self.assertEqual(len(log["splits"]), 1)
        self.assertEqual([t["num_obs"] for t in result], [8, 4])
        self.assertEqual(provenance([left, switch]), provenance(result))

    def test_v4_reconstructed_boxes(self):
        path = Path(__file__).parent / "testdata/v4_shared_boxes.json.gz"
        raw = json.loads(gzip.decompress(path.read_bytes()))
        merged, audit = fuse_instances(raw)
        self.assertEqual(provenance(raw), provenance(merged))
        self.assertEqual((len(raw), len(merged)), (15, 10))
        by_id = {t["track_id"]: t for t in merged}
        self.assertEqual(by_id[258]["part_track_ids"], [345, 358])
        self.assertEqual(by_id[886]["part_track_ids"], [876, 930])
        pairs = {
            t["track_id"]: (len(t["overlapping_frames"]), len(t["separate_frames"])) for t in audit["splits"]
        }
        self.assertEqual(pairs, {86: (24, 7), 90: (6, 5)})
        self.assertEqual(by_id[1516]["merged_track_ids"], [86, 1516])
        self.assertEqual(by_id[1520]["merged_track_ids"], [86, 1520])
        self.assertEqual(by_id[57]["merged_track_ids"], [57, 90])
        self.assertEqual([t["best_frame"] for t in merged if t["merged_track_ids"] == [90]], [305])
        for left, right, frame in [(1023, 1043, 3504), (1038, 1087, 3769)]:
            self.assertTrue({left, right}.issubset(by_id))
            evt = next(x for x in audit["conflicts"] if x["pair"] == [left, right])
            self.assertIn(frame, evt["separate_frames"])


if __name__ == "__main__":
    unittest.main()
