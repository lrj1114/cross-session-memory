"""Focused regression fixtures for the frozen import and whole-object branch."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from baseline import import_baseline, nearest_frame
from event_memory import EventMemoryService
from object_quality import (
    classify_caption, detect_instances, merge_objects, preserve_native_object_candidates, rgbd_position,
)


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _node(identifier, *, layer=2, partition=0, position=None, description="", trajectory=False):
    position = position or [0.0, 0.0, 2.0]
    attrs = {
        "position": position, "semantic_label": identifier,
        "metadata": {"description": description, "temporal_history": {
            "frame_ids": [99, 100], "timestamps": [100., 102.],
        }},
    }
    if trajectory:
        attrs["trajectory_positions"] = [position, [position[0] + .8, position[1], position[2]]]
        attrs["trajectory_timestamps"] = [100_000_000_000, 102_000_000_000]
    return {"id": identifier, "layer": layer, "partition": partition, "attributes": attrs}


class FrozenImportTests(unittest.TestCase):
    def test_nearest_lookup_ignores_native_frame_number_and_rejects_outliers(self):
        self.assertEqual(nearest_frame([100., 101., 102.], 101.000009), 1)
        self.assertIsNone(nearest_frame([100., 101., 102.], 101.000011))
        self.assertEqual(nearest_frame([100., 102.], 101., tolerance_s=1.), 0)

    def test_archive_provenance_human_split_zone_and_idempotence(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = root / "dataset"
            _write_json(dataset / "timestamps.json", [100., 101., 102.])
            _write_json(dataset / "camera_info.json", {"intrinsics": [[10, 0, 5], [0, 10, 5], [0, 0, 1]]})
            for directory in ("pose", "rgb", "depth"):
                (dataset / directory).mkdir()
            np.savetxt(dataset / "pose/poses.txt", np.repeat(np.eye(4).reshape(1, 16), 3, axis=0))
            for frame in (0, 2):
                Image.fromarray(np.zeros((10, 10, 3), dtype=np.uint8)).save(dataset / "rgb" / f"{frame:06d}.png")
                np.save(dataset / "depth" / f"{frame:06d}.npy", np.full((10, 10), 2.0))
            graph = root / "artifact" / "map"
            bench, person = 5692549928996307060, 5692549928996307061
            vehicle, fragment = 5692549928996307062, 5692549928996307063
            place, region = 8358680908399640576, 5908722711110090752
            _write_json(graph / "dsg.json", {
                "nodes": [
                    _node(bench, description="A wooden bench with a person in the background."),
                    _node(person, description="A person sitting on a bench."),
                    _node(vehicle, position=[3.0, 0.0, 2.0], description="A bus with its wheels visible.",
                          trajectory=True),
                    _node(fragment, description="A wheel with a reflective rim."),
                    _node(place, layer=3, partition=2),
                    _node(region, layer=4),
                ],
                "edges": [{"source": region, "target": place}],
            })
            options = dict(map_root=root / "artifact", dataset_root=dataset, recording_id="fixture",
                           zones=[{"zone_id": "zone:walkway", "traversability_node_ids": [place]}],
                           anchors=[{"anchor_id": "anchor:corner", "frame_index": 0, "uv": [5, 5]}])
            with EventMemoryService(":memory:", evidence_root=root) as memory:
                first = import_baseline(memory, **options)
                self.assertEqual(first, import_baseline(memory, **options))
                self.assertEqual(first["counts"]["state"], 2)
                self.assertEqual(first["counts"]["human_object_interaction"], 1)
                self.assertEqual(first["counts"]["dynamic_object_motion"], 1)
                self.assertEqual(first["counts"]["filtered_vehicle_fragment"], 1)
                self.assertEqual(first["counts"]["reviewed_depth_anchors"], 1)
                self.assertEqual(first["anchors"][0]["position_m"], [0., 0., 2.])
                self.assertEqual(memory.layers.records("state", as_of=101.), [])
                states = memory.layers.records("state")
                self.assertEqual({state["class_name"] for state in states}, {"bench", "bus"})
                bench_state = next(row for row in states if row["class_name"] == "bench")
                self.assertEqual(bench_state["mobility"], "immovable")
                history = bench_state["native_objects"][0]["history_matches"]
                self.assertEqual([(r["native_frame_id"], r["frame_index"]) for r in history], [(99, 0), (100, 2)])
                map_row = memory.layers.get(first["map_id"])
                self.assertIn(str(place), map_row["traversability"])
                self.assertEqual(memory.layers.get("zone:walkway")["map_id"], first["map_id"])
                raw = memory.layers.get("source:fixture:frame-000000")
                self.assertEqual(raw["capture_ns_str"], "100000000000")
                self.assertEqual({a["role"] for a in raw["assets"]}, {"rgb", "depth"})
                self.assertEqual(memory.layers.db.execute("PRAGMA foreign_key_check").fetchall(), [])


class ObjectQualityTests(unittest.TestCase):
    def test_fragment_screening_and_bilingual_review(self):
        rgb = np.zeros((20, 30, 3), dtype=np.uint8)

        def detector(image, vocabulary):
            self.assertIn("fire hydrant box", vocabulary)
            return [
                {"label": "person", "bbox_xyxy": [2, 2, 8, 12], "confidence": .8},
                {"label": "rider", "bbox_xyxy": [2, 2, 8, 12], "confidence": .7},
                {"label": "car wheel", "bbox_xyxy": [8, 2, 14, 10], "confidence": .9},
                {"label": "electrical junction box", "bbox_xyxy": [15, 1, 25, 15], "confidence": .8},
            ]

        def segmenter(image, boxes):
            self.assertEqual(boxes, [[15, 1, 25, 15]])
            return [np.ones(rgb.shape[:2], dtype=bool)]

        def review(crop, description, class_name):
            self.assertEqual(crop.shape, (14, 10, 3))
            self.assertEqual(class_name, "electrical_box")
            return {"class_name": "消防柜", "mobility": "immovable", "reason": "墙面固定消防柜"}

        result = detect_instances(rgb, detector, segmenter, reviewer=review)
        self.assertEqual(len(result["humans"]), 1)
        [cabinet] = result["objects"]
        self.assertEqual(cabinet["class_name"], "fire_cabinet")
        self.assertEqual(cabinet["mobility_method"], "vlm")
        self.assertEqual(cabinet["mask"].sum(), 140)
        self.assertEqual(classify_caption("A sign showing a photograph of a person."), "sign")
        self.assertIsNotNone(rgbd_position(cabinet["mask"], np.full(rgb.shape[:2], 3.), np.eye(3), np.eye(4)))

    def test_same_class_and_mobility_with_complete_link(self):
        def row(identifier, position, class_name="bench", mobility="immovable", *, feature=(1., 0.)):
            return {"node_id": identifier, "position_m": [position, 0, 0], "class_name": class_name,
                    "mobility": mobility, "features": {"image": feature}}

        rows = [
            row("a", 0), row("b", 1.5), row("c", 3),
            row("cone", .2, "traffic_cone", "immovable"), row("mobile", .3, mobility="movable"),
            row("different_features", .4, feature=(0., 1.)),
        ]
        groups, audit = merge_objects(rows)
        self.assertEqual([[r["node_id"] for r in group] for group in groups],
                         [["a", "b"], ["c"], ["cone"], ["different_features"], ["mobile"]])
        self.assertEqual(audit[0]["from_node_id"], "b")
        self.assertEqual(audit[0]["to_node_id"], "a")

    def test_native_hydra_overlay_preserves_candidates_and_original(self):
        config = {"backend": {"enable_node_merging": True, "update_functors": {
            "objects": {"daaam_object_embedding_merge_threshold": .5},
            "metadata_sync": {"merge_threshold": .5},
        }}}
        copied = preserve_native_object_candidates(config)
        self.assertEqual(copied["backend"]["update_functors"]["objects"]["daaam_object_embedding_merge_threshold"], 1.1)
        self.assertEqual(copied["backend"]["update_functors"]["metadata_sync"]["merge_threshold"], 1.1)
        self.assertEqual(config["backend"]["update_functors"]["objects"]["daaam_object_embedding_merge_threshold"], .5)

    def test_contained_sign_box_suppressed_and_fixed_facility_dedup(self):
        from baseline import deduplicate_fixed_facility_groups
        from object_quality import suppress_contained_label_boxes

        objs = [
            {"class_name": "fire_cabinet", "bbox_xyxy": [100, 100, 260, 380], "confidence": 0.72},
            {"class_name": "sign", "bbox_xyxy": [140, 170, 220, 290], "confidence": 0.68},
            {"class_name": "sign", "bbox_xyxy": [400, 120, 480, 240], "confidence": 0.65},
        ]
        kept = suppress_contained_label_boxes(objs)
        self.assertEqual([(o["class_name"], o["bbox_xyxy"][0]) for o in kept],
                         [("fire_cabinet", 100), ("sign", 400)])

        groups = [
            [{"node_id": "a", "class_name": "fire_cabinet", "position_m": [10.0, 20.0, 0.0]}],
            [{"node_id": "b", "class_name": "fire_cabinet", "position_m": [10.8, 20.4, 0.0]}],
            [{"node_id": "c", "class_name": "fire_cabinet", "position_m": [30.0, 20.0, 0.0]}],
            [{"node_id": "d", "class_name": "sign", "position_m": [10.2, 20.1, 0.0]}],
            [{"node_id": "t1", "class_name": "traffic_cone", "position_m": [15.8, -26.5, 0.0]}],
            [{"node_id": "t2", "class_name": "traffic_cone", "position_m": [16.2, -26.8, 0.0]}],
            [{"node_id": "t3", "class_name": "traffic_cone", "position_m": [17.8, -27.5, 0.0]}],
        ]
        deduped = deduplicate_fixed_facility_groups(groups, radius_m=1.5)
        self.assertEqual([[r["node_id"] for r in g] for g in deduped],
                         [["a", "b"], ["c"], ["d"], ["t1", "t2"], ["t3"]])


if __name__ == "__main__":
    unittest.main()
