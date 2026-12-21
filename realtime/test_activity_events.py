"""Regression tests for activity evidence with trimmed or unlocalized frames."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from activity import human_events as humans
from activity_masks import event_frames
from PIL import Image
from run_activity_events import (
    read_inputs,
    run_activity_events,
    write_localized_humans,
)
from workspace_paths import PROJECT
from v4_review_payload import activity_events, person_reviews


class TestActivityEvents(unittest.TestCase):
    def test_cart_is_checked_against_local_views_of_the_same_person(self):
        person = {"bbox_xyxy": [70, 15, 115, 155], "confidence": .9}
        passerby = {"bbox_xyxy": [200, 50, 245, 155], "confidence": .7}
        records = [(i, t, None, [p]) for i, (t, p) in enumerate(
            [(0, person), (.1, person), (.3, passerby), (.5, person), (2, person)])]
        full = {"has_person": True, "object_class": "cart", "summary_zh": "正在推车"}

        def check(record, _dataset):
            vote = {"has_person": True, "object_class": "bag", "interacts_with_object": True}
            if record[0]:
                vote["summary_zh"] = "一人提袋。"
            return {"frame": record[0], "vlm": vote}

        with (TemporaryDirectory() as tmp, patch.object(humans, "blind_verdict", return_value=full),
              patch.object(humans, "strict_review_view", side_effect=check)):
            folder = Path(tmp)
            (folder / "rgb").mkdir()
            Image.new("RGB", (300, 200)).save(folder / "rgb/000000.png")
            candidate = humans.review_cluster(records, folder, None, None, 60000, frame_size=(300, 200))
        self.assertEqual(candidate["full_frame_vlm"], full)
        self.assertEqual(candidate["vlm"]["interaction_evidence_frames"], [0, 3])
        self.assertEqual(candidate["vlm"]["object_class"], "bag")
        self.assertEqual(candidate["vlm"]["summary_zh"], "一人提袋。")

    def test_complete_view_must_be_nearby_and_overlap_the_peak_person(self):
        def person(frame, x1, x2, score):
            return frame, frame / 10, None, [{"bbox_xyxy": [x1, 25, x2, 175], "confidence": score}]

        records = [person(0, 225, 295, 0.94), person(12, 20, 90, 0.93),
                   person(19, 212, 284, 0.88), person(20, 232, 300, 0.95)]
        self.assertEqual(humans.representative_record(records, 300, 200)[0], 19)
        self.assertEqual(humans.representative_record(records[-1:], 300, 200)[0], 20)

    def test_published_activity_uses_one_frame_for_person_crop_and_full_image(self):
        with TemporaryDirectory() as tmp:
            project = Path(tmp)
            rgb = project / "data/rgb"
            rgb.mkdir(parents=True)
            root = project / "activity"
            masks = root / "activity-masks"
            masks.mkdir(parents=True)
            (project / "poses.ndjson").write_bytes(b"test")
            for i in (0, 1, 2):
                Image.new("RGB", (320, 180), (0, i * 75, 0)).save(rgb / f"{i:06d}.png")
            event_id = "event:session:ep:000000-000002"
            (masks / "index.json").write_text(json.dumps({"by_event": {event_id: [
                {"frame": 0, "preview": "bad.png"}]}}))
            (masks / "bad.png").write_bytes(b"wrong person")
            meta = {"frame_start": 0, "frame_end": 2, "frame_count": 2, "frame": 1,
                    "boxes": [{"bbox_xyxy": [100, 30, 160, 140]}]}
            event = {"event_id": event_id, "metadata": meta, "event_type": "human_activity",
                     "summary_zh": "行走", "position_m": [0, 0, 0], "event_time_s": 1,
                     "evidence_paths": ["data/rgb/000000.png", "data/rgb/000002.png"]}

            def build():
                (root / "events.json").write_text(json.dumps(
                    {"session_id": "session", "dataset": "data", "events": [event]}))
                assets = {}
                rows, _ = activity_events(project, project, assets)
                self.assertNotIn(masks / "bad.png", assets.values())
                return rows[0]["evidence"], assets

            proof, assets = build()
            self.assertEqual([(a["kind"], a["frame"]) for a in proof[:3]],
                             [("person_crop", 1), ("person_full", 1), ("original", 1)])
            with Image.open(assets[Path(proof[0]["url"]).name]) as crop:
                self.assertLess(crop.width, 320)
            with Image.open(assets[Path(proof[1]["url"]).name]) as full:
                self.assertEqual(full.size, (320, 180))
                self.assertGreater(full.getpixel((96, 80))[0], 180)
                self.assertLess(full.getpixel((130, 80))[0], 10)
                self.assertAlmostEqual(full.getpixel((130, 80))[1], 75, delta=3)
            meta.update(vlm={"evidence_frame": 0},
                        strict_views=[{"frame": 0, "focus_bbox_xyxy": [10, 30, 50, 80]}])
            proof, _ = build()
            self.assertEqual([a["frame"] for a in proof[:3]], [0, 0, 0])
            meta["strict_views"][0].pop("focus_bbox_xyxy")
            proof, _ = build()
            self.assertEqual(proof[0]["kind"], "original")
            self.assertFalse(any(v.get("kind") == "person_crop" for v in proof))

    def test_original_frame_corrections_are_scoped_to_the_run(self):
        self.assertFalse(person_reviews("20260827_151638", "other-run"))
        self.assertFalse(person_reviews("other-session", "59e96ec073a7b794"))
        rows = person_reviews("20260827_151638", "59e96ec073a7b794")
        for key, frame in (("ep:004514-004672", 4660), ("ep:004829-004975", 4968)):
            self.assertEqual(rows[key]["frame"], frame)
            self.assertEqual(len(rows[key]["boxes"]), 1)
            self.assertIn("黑袋", rows[key]["summary_zh"])

    def test_event_masks_use_frame_metadata_when_evidence_is_a_renamed_link(self):
        event_id = "event:session:ep:000031-000178"
        events = {
            "session_id": "session",
            "events": [
                {
                    "event_id": event_id,
                    "metadata": {"evidence_frames": [31, 178]},
                    "evidence_paths": ["/archive/000196.png", "/archive/005335.png"],
                }
            ],
        }
        human = {
            "session_id": "session",
            "candidates": [
                {
                    "id": "ep:000031-000178",
                    "frame": 108,
                    "evidence_frames": [31, 178],
                }
            ],
        }
        vehicle = {"session_id": "session", "candidates": []}
        groups, _ = event_frames(events, human, vehicle)
        self.assertEqual(groups[event_id], {31, 108, 178})

    def test_trim_scope_uses_original_ids_in_activity_and_motion(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "timestamps.json").write_text(json.dumps(list(range(8))))
            (root / "camera_info.json").write_text(
                json.dumps(
                    {
                        "intrinsics": [[50, 0, 10], [0, 50, 10], [0, 0, 1]],
                        "width": 20,
                        "height": 20,
                    }
                )
            )
            pose_rows = [
                {
                    "frame_idx": frame,
                    "status": "unlocalized" if frame != 3 else "localized",
                    "pose": None if frame != 3 else np.eye(4).tolist(),
                }
                for frame in range(2, 5)
            ]
            poses = root / "poses.ndjson"
            poses.write_text("".join(json.dumps(row) + "\n" for row in pose_rows))
            (times, positions, _, _, _), localized, coverage = read_inputs(root, root)
            self.assertEqual(len(times), len(positions))
            self.assertEqual(len(times), 8)
            self.assertEqual(coverage["processed_frame_start"], 2)
            self.assertEqual(coverage["processed_frame_end_exclusive"], 5)
            self.assertEqual(coverage["processed_frames"], 3)

            people = root / "humans.jsonl"
            raw = "".join(
                json.dumps({"frame_index": frame}) + "\n" for frame in range(8)
            )
            people.write_text(raw)
            localized_log = root / "humans-localized.jsonl"
            scoped_log = root / "humans-in-scope.jsonl"
            counts = write_localized_humans(
                people,
                localized_log,
                localized,
                frame_range=range(2, 5),
                scoped_target=scoped_log,
            )
            self.assertEqual(people.read_text(), raw)
            self.assertEqual(
                [
                    json.loads(row)["frame_index"]
                    for row in scoped_log.read_text().splitlines()
                ],
                [2, 3, 4],
            )
            self.assertEqual(json.loads(localized_log.read_text())["frame_index"], 3)
            self.assertEqual(counts["person_observation_frames_without_pose"], 2)
            self.assertEqual(counts["person_observation_frames_outside_range"], 5)

            masks = root / "masks"
            subprocess.run(
                [
                    sys.executable,
                    str(PROJECT / "mapping/scripts/prepare_fullres_motion.py"),
                    "--dataset",
                    str(root),
                    "--output",
                    str(masks),
                    "--v4-poses",
                    str(poses),
                    "--workers",
                    "1",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            report = json.loads((masks / "report.json").read_text())
            self.assertEqual(report["frames"], 8)
            self.assertEqual(report["processed_frames"], 3)
            self.assertEqual(
                sorted(p.name for p in masks.glob("*.bin")),
                ["2000000000.bin", "3000000000.bin", "4000000000.bin"],
            )

    def test_vehicle_scan_reads_only_retained_original_frames(self):
        from activity import build_vehicle_motion_events as scanner

        class ModelInput(dict):
            input_ids = ()

            def to(self, _device):
                return self

        class Processor:
            def __call__(self, **_kwargs):
                return ModelInput()

            def post_process_grounded_object_detection(self, *_args, **_kwargs):
                return [{"boxes": [], "scores": [], "labels": []}]

        with TemporaryDirectory() as folder:
            dataset = Path(folder)
            rgb = dataset / "rgb"
            rgb.mkdir()
            for frame in range(10):
                Image.new("RGB", (20, 20)).save(rgb / f"{frame:06d}.png")
            with patch.object(Image, "open", wraps=Image.open) as opened:
                result = scanner.scan_session(
                    "new",
                    "new",
                    dataset,
                    np.tile(np.eye(4), (10, 1, 1)),
                    list(range(10)),
                    np.eye(3),
                    20,
                    20,
                    Processor(),
                    lambda **_inputs: None,
                    "cpu",
                    step=2,
                    frame_start=3,
                    frame_end_exclusive=8,
                )
            self.assertEqual(result, [])
            self.assertEqual(
                [call.args[0].stem for call in opened.call_args_list],
                ["000004", "000006"],
            )

    def test_visual_activity_without_pose_is_retained_without_entity_link(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            dataset = root / "recording"
            run = root / "run"
            activity = run / "activity"
            images = dataset / "rgb"
            images.mkdir(parents=True)
            activity.mkdir(parents=True)
            session = "new-recording"
            pose = np.eye(4).tolist()
            timestamps = [i / 10 for i in range(20)] + [6 + i / 10 for i in range(20)]
            (dataset / "timestamps.json").write_text(json.dumps(timestamps))
            (dataset / "camera_info.json").write_text(
                json.dumps(
                    {
                        "intrinsics": [[50, 0, 50], [0, 50, 50], [0, 0, 1]],
                        "width": 100,
                        "height": 100,
                    }
                )
            )
            for frame in (0, 19, 20, 39):
                Image.new("RGB", (100, 100)).save(images / f"{frame:06d}.png")
            with (
                (run / "poses.ndjson").open("w") as poses,
                (activity / "humans-detected.jsonl").open("w") as people,
            ):
                for frame in range(len(timestamps)):
                    poses.write(
                        json.dumps(
                            {
                                "frame_idx": frame,
                                "status": "unlocalized" if frame < 20 else "localized",
                                "pose": None if frame < 20 else pose,
                            }
                        )
                        + "\n"
                    )
                    people.write(
                        json.dumps(
                            {
                                "frame_index": frame,
                                "humans": [
                                    {"bbox_xyxy": [20, 5, 60, 95], "confidence": 0.9}
                                ],
                            }
                        )
                        + "\n"
                    )
            with closing(sqlite3.connect(run / "memory.sqlite3")) as db, db:
                db.executescript(
                    """
                    CREATE TABLE sessions (session_id, seq_no, map_version, T_master_from_session);
                    CREATE TABLE entity_observations (entity_id, session_id, valid_interval, native_dsg_id);
                    CREATE TABLE entities (entity_id, class_name, mobility, position_m, status, entity_kind);
                    INSERT INTO entities VALUES ('bench-1', 'bench', 'immovable', '[1,2,3]', 'live', 'object');
                    """
                )
                db.execute(
                    "INSERT INTO sessions VALUES (?, 2, 'map_v1', ?)",
                    (session, json.dumps(pose)),
                )

            with (
                patch.object(
                    humans,
                    "blind_verdict",
                    return_value={
                        "has_person": True,
                        "interacts_with_object": True,
                        "object_class": "bench",
                    },
                ),
                patch.object(
                    humans.legacy, "project_box_to_world", return_value=[1, 2, 3]
                ) as project,
            ):
                run_activity_events(run, dataset, session_id=session, branch="humans")

            result = json.loads((activity / "human-events.json").read_text())
            self.assertEqual(
                result["counts"]["person_observation_frames_without_pose"], 20
            )
            self.assertEqual(result["counts"]["visual_passed"], 2)
            unlocalized, localized = result["events"]
            self.assertIsNone(unlocalized["position_m"])
            self.assertEqual(unlocalized["metadata"]["position_source"], "unlocalized")
            self.assertEqual(unlocalized["related_entity_ids"], [])
            self.assertTrue(unlocalized["evidence_paths"])
            self.assertEqual(localized["position_m"], [1, 2, 3])
            self.assertEqual(localized["related_entity_ids"], ["bench-1"])
            self.assertTrue(all(call.args[0] >= 20 for call in project.call_args_list))

    def test_strict_review_uses_only_a_reviewed_positive_view_for_location(self):
        people = [{"bbox_xyxy": [20, 5, 60, 95], "confidence": 0.9}]
        poses = np.full((9, 4, 4), np.nan)
        poses[3] = np.eye(4)
        records = [
            (i, i / 5, poses[3, :3, 3] if i == 3 else None, people) for i in range(9)
        ]

        def review_view(record, _dataset):
            return {
                "frame": record[0],
                "vlm": {"has_person": True, "interacts_with_object": False},
            }

        with (
            TemporaryDirectory() as folder,
            patch.object(humans, "strict_review_view", side_effect=review_view),
            patch.object(
                humans.legacy, "project_box_to_world", return_value=[1, 2, 3]
            ) as project,
        ):
            result = humans.review_cluster(
                records, Path(folder), poses, np.eye(3), 10000, strict=True
            )

        self.assertEqual(result["vlm"]["evidence_frame"], 0)
        self.assertEqual(result["position_frame"], 3)
        self.assertEqual(result["position_source"], "depth_backprojection")
        self.assertEqual(result["position"], [1, 2, 3])
        self.assertEqual([call.args[0] for call in project.call_args_list], [3])
