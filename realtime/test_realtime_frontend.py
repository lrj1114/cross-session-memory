"""CPU-only regression tests. No model, map, network or ledger required."""

from __future__ import annotations

import json
import sqlite3
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import run_realtime
import torch
from evaluate_realtime import evaluate_stream
from online_updater import LEDGER_SCHEMA
from perception_tracker import HybridPerceptionTracker, OnlineTrack, consolidate_tracks
from relocalizer import OnlineRelocalizer
from track_quality import select_tracks


def pose(x: float, yaw_deg: float = 0):
    a = np.deg2rad(yaw_deg)
    transform = np.eye(4)
    transform[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    transform[0, 3] = x
    return transform


def relocalizer(*values):
    obj = OnlineRelocalizer.__new__(OnlineRelocalizer)
    obj.reset()
    obj.lost_window = [
        {"frame_idx": i + 1, "rel_pose": rel} for i, rel in enumerate(values)
    ]
    return obj


class TestRelocalization(unittest.TestCase):
    def test_review_health_keeps_negative_and_failed_windows_separate(self):
        stats = {"zone_review": {"scanned": 10, "outcomes": {"negative": 7, "nearby_weaker": 2}},
                 "landmark_diff": {"unverified_departures": 1}, "online_activity": {"rejected": 1}}
        self.assertEqual(run_realtime.review_issues(stats, True), [])
        self.assertEqual(run_realtime.review_issues(stats, False), ["vlm_disabled"])
        stats["zone_review"]["outcomes"]["sequence_failed"] = 1
        stats.update(cart_review_failures=[{"track_id": 2}], online_activity={"dropped": 2},
                     landmark_diff={"facility_check_errors": 1})
        self.assertEqual(run_realtime.review_issues(stats, True),
                         ["scene_inference", "cart_tracks", "landmarks", "online_activity"])
        stats["zone_review"]["failed_categories"] = ["gardening_maintenance"]
        self.assertEqual(run_realtime.review_issues(stats, True)[0], "gardening_maintenance")

    def test_query_camera_controls_native_depth_sampling(self):
        reference = {
            "width": 1280,
            "height": 720,
            "intrinsics": [[640, 0, 640], [0, 640, 360], [0, 0, 1]],
        }
        query = {
            "width": 640,
            "height": 360,
            "intrinsics": [[320, 0, 320], [0, 320, 180], [0, 0, 1]],
        }
        with (
            TemporaryDirectory() as tmp,
            patch.object(OnlineRelocalizer, "_load_models"),
        ):
            index = Path(tmp)
            (index / "manifest.json").write_text(
                json.dumps(
                    {
                        "camera_info": reference,
                        "sp_size": [640, 360],
                        "keyframe_indices": [0],
                        "keyframe_poses": [pose(0).tolist()],
                    }
                )
            )
            np.save(index / "clip_descs.npy", np.empty((0, 0)))
            np.savez(
                index / "superpoint_kfs.npz",
                keypoints=[],
                descriptors=[],
                scores=[],
                pts3d_map=[],
                offsets=[0, 0],
            )
            relocator = OnlineRelocalizer(index, device_str="cpu", query_camera=query)
        self.assertEqual(relocator.reprojection_scale, 0.5)
        points = torch.tensor([[[400.0, 200.0]] * 20])
        features = {
            "keypoints": points,
            "descriptors": torch.zeros((1, 20, 256)),
            "keypoint_scores": torch.ones((1, 20)),
            "image_size": torch.tensor([[640, 360]]),
        }
        depth = np.zeros((360, 640), dtype=np.float32)
        depth[200, 400] = 4
        _, positions = relocator._lift_query_points(features, depth, pose(0))
        np.testing.assert_allclose(positions, np.tile([1, 0.25, 4], (20, 1)))
        with self.assertRaisesRegex(ValueError, "differs from query camera"):
            relocator.localize_frame(0, np.zeros((360, 640, 3)), np.zeros((720, 1280)))

    def test_relock_reprojects_only_verified_vo(self):
        obj = relocalizer(pose(0), None, pose(2), pose(3))
        out = obj._backfill_lost_window(4, pose(13))
        self.assertEqual([r["frame_idx"] for r in out], [1, 3])
        self.assertEqual([r["pose"][0][3] for r in out], [10, 12])
        self.assertTrue(all(r["recovered_at_frame"] == 4 for r in out))
        self.assertFalse(obj.lost_window)

    def test_rotation_does_not_create_artificial_drift_at_map_edge(self):
        for origin in (0, 100):
            obj = relocalizer(pose(0), pose(1))
            obj.lost_anchor_pose, obj.lost_anchor_frame = pose(origin), 0
            out = obj._backfill_lost_window(2, pose(origin + 1, 10))
            self.assertEqual(len(out), 1)
            self.assertAlmostEqual(out[0]["pose"][0][3] - origin, 0.007596, places=5)
            self.assertEqual(out[0]["method"], "lost_window_backfill")

    def test_rejects_invalid_or_excessive_drift(self):
        for end_pose in (pose(20), pose(1, 60)):
            obj = relocalizer(pose(0), pose(1))
            obj.lost_anchor_pose, obj.lost_anchor_frame = pose(0), 0
            self.assertFalse(obj._backfill_lost_window(2, end_pose))
        self.assertFalse(relocalizer(pose(0), None)._backfill_lost_window(2, pose(1)))
        self.assertFalse(
            relocalizer(*[pose(0)] * 202)._backfill_lost_window(202, pose(1))
        )

    def test_impossible_global_jump(self):
        obj = relocalizer()
        obj.last_frame_idx, obj.last_pose = 0, pose(0)
        self.assertFalse(obj._is_smooth(pose(50), 20))
        self.assertTrue(obj._is_smooth(pose(4), 20))


class TestTracker(unittest.TestCase):
    def setUp(self):
        with patch.object(HybridPerceptionTracker, "_load_models"):
            k = np.array([[200.0, 0, 64], [0, 200.0, 64], [0, 0, 1.0]])
            self.tracker = HybridPerceptionTracker(k, 128, 128, device_str="cpu")
        self.tracker._detect_yolo = lambda _: []
        self.image = np.zeros((128, 128, 3), dtype=np.uint8)
        self.depth = np.full((128, 128), 4.0)

    def process(self, idx, detections):
        self.tracker._detect_yolo_park = lambda _: detections
        return self.tracker.process_frame(
            idx, self.image, self.image, self.depth, pose(0)
        )

    def test_close_instances_do_not_share_observations(self):
        left = {"cls": "sign", "box": [16, 16, 56, 72], "source": "yolo", "conf": 0.85}
        right = {**left, "box": [72, 16, 112, 72]}
        self.assertEqual(self.process(0, [left, right])["updated_track_ids"], [1, 2])
        self.assertEqual(self.process(1, [right, left])["updated_track_ids"], [2, 1])
        self.assertEqual(self.process(2, [left, left])["updated_track_ids"], [1])
        self.assertEqual(self.tracker.tracks[1].frames, [0, 1, 2])
        self.assertEqual(self.tracker.tracks[2].frames, [0, 1])

    def test_class_vote_grid_and_stability(self):
        item = {"cls": "sign", "box": [20, 20, 64, 64], "source": "yolo", "conf": 0.3}
        self.process(0, [item])
        for i in range(1, 4):
            self.process(i, [{**item, "cls": "temporary_sign", "conf": 0.8}])
        tr = self.tracker.tracks[1]
        self.assertEqual(tr.cls, "temporary_sign")
        self.assertEqual(tr.mobility, "movable")
        self.assertEqual(self.tracker.ready_tracks(3, 4), [tr])
        tr.committed = True
        self.assertFalse(self.tracker.ready_tracks(3, 4))
        self.assertEqual(self.tracker._cell(np.array([-0.1, -5.1])), (-1, -2))
        self.assertIsNone(
            self.tracker._match("sign", tr.center + [0, 0, 3], 4, item["box"])
        )

    def test_preparing_lost_frame_keeps_ledger_inputs_empty(self):
        item = {"cls": "sign", "box": [20, 20, 64, 64], "source": "yolo", "conf": 0.9}
        self.tracker._detect_yolo_park = lambda _: [dict(item)]
        prepared = self.tracker.prepare_detections(self.image, self.image, self.depth)
        self.assertFalse(self.tracker.tracks)
        self.assertEqual(self.tracker.localized_count, 0)
        out = self.tracker.track_prepared(0, pose(0), prepared)
        again = self.process(1, [dict(item)])
        np.testing.assert_allclose(out["obs"][0]["pos"], again["obs"][0]["pos"])

    def test_people_are_retained_for_activity_without_becoming_object_tracks(self):
        sign = {"cls": "sign", "box": [20, 20, 64, 65], "source": "yolo", "conf": 0.85}
        person = {
            "cls": "person",
            "box": [20, 20, 64, 65],
            "source": "yolo11n",
            "conf": 0.9,
        }
        self.tracker._detect_yolo = lambda _: [dict(person)]
        result = self.process(0, [dict(sign)])
        # The sign and person occupy exactly the same pixels at the same
        # depth. Keep an occlusion record and wait for a clean view.
        self.assertEqual(result["obs"], [])
        self.assertEqual(result["rejected"][0]["reason"], "human_occlusion")
        self.assertEqual(
            result["people"],
            [
                {
                    "class_name": "person",
                    "bbox_xyxy": [20, 20, 64, 65],
                    "confidence": 0.9,
                    "description": "person",
                }
            ],
        )
        self.assertEqual(len(self.tracker.tracks), 0)
        self.tracker._detect_yolo = lambda _: []
        clear = self.process(1, [dict(sign)])
        self.assertEqual([row["cls"] for row in clear["obs"]], ["sign"])
        self.assertEqual(self.tracker.tracks[1].frames, [1])

    def test_fragment_merge_does_not_chain_or_collapse_neighbors(self):
        def track(tid, x, first):
            return dict(
                track_id=tid,
                position_m=[x, 0, 0],
                dimensions_m=[1, 1, 1],
                frames=[first, first + 1],
                best_frame=first,
                first_frame=first,
                last_frame=first + 1,
                best_score=tid,
                class_name="sign",
                num_obs=2,
                max_conf=0.8,
                mean_conf=0.7,
                class_votes={"sign": 1.4},
                sources=["yolo"],
            )

        a, b, c = track(1, 0, 1), track(2, 1.5, 3), track(3, 3, 5)
        merged = consolidate_tracks([c, b, a])
        self.assertEqual([r["merged_track_ids"] for r in merged], [[1, 2], [3]])
        self.assertEqual(merged[0]["frames"], [1, 2, 3, 4])
        self.assertEqual(merged[0]["best_frame"], b["best_frame"])
        self.assertEqual(len(consolidate_tracks([a, track(4, 0.3, 2)])), 2)
        self.assertEqual(a["frames"], [1, 2])
        self.assertEqual(consolidate_tracks([{}]), [{}])

    def test_no_detection_when_depth_invalid(self):
        self.depth.fill(np.nan)
        item = {"cls": "sign", "box": [20, 20, 64, 64], "source": "yolo", "conf": 0.9}
        self.assertFalse(self.process(0, [item])["obs"])

    def test_weak_support_and_no_duplicate_frames(self):
        tr = OnlineTrack(1, "sign", "immovable", 0, 0)
        for i in range(12):
            tr.add_obs(
                i, np.array([i, 0, 0]), np.ones(3), [1, 2, 5, 6], 0.25, 3, False, "park"
            )
            self.assertEqual(tr.stable(4), i >= 11)
            self.assertEqual(tr.center[0], i / 2)
        with self.assertRaises(ValueError):
            tr.add_obs(11, np.zeros(3), np.ones(3), [], 0.25, 3, False, "park")


class TestShortlist(unittest.TestCase):
    @staticmethod
    def row(tid, x=0.0):
        return {
            "track_id": tid,
            "position_m": [x, 0, 0],
            "num_obs": 20,
            "best_frame": 1,
            "class_name": "car",
            "best_truncated": False,
            "max_conf": 0.9,
            "mean_conf": 0.6,
            "best_score": 0.9,
            "sources": ["park"],
        }

    def test_prior_associations_are_preserved_without_deleting_nearby_evidence(self):
        a, b, c = self.row(1), self.row(2, 0.2), self.row(3, 0.3)
        b.update(best_truncated=True, matched_entity_id="entity-2")
        c.update(association={"action": "suspected_replaced"})
        selected, deferred = select_tracks([a, b, c], {1: pose(4)})
        self.assertEqual({r["track_id"] for r in selected}, {2, 3})
        self.assertEqual(deferred[0]["track_id"], 1)
        self.assertIn(deferred[0]["nearby_track_id"], {2, 3})
        self.assertNotIn("quality_status", a)

    def test_weak_unassigned_detections_are_deferred(self):
        items = [self.row(i, i * 2) for i in range(4)]
        items[0]["num_obs"] = 4
        items[1]["max_conf"] = 0.3
        items[2]["best_truncated"] = True
        selected, deferred = select_tracks(items, {1: pose(3)})
        self.assertEqual([r["track_id"] for r in selected], [3])
        self.assertEqual(len(deferred), 3)
        self.assertTrue(all(r["quality_reason"] for r in selected + deferred))


class TestRun(unittest.TestCase):
    def test_stream_evaluation_excludes_pending_group_and_models_fifo_delay(self):
        gt = [{"class_name": "car", "pos": np.zeros(3)}]
        pending = {"track_id": 8, "class_name": "car", "position_m": [0, 0, 0]}
        snapshot = {
            "frame_loop_s": .28, "frames": 3, "tier1_alerts": [], "tier2_confirmed": [],
            "rejected_or_pending": [], "submitted_candidates": 0, "pending_group_ids": [8],
            "tracks": [pending, dict(pending, track_id=9, position_m=[10, 0, 0]),
                       dict(pending, track_id=10), dict(pending, track_id=11, group_observation={"id":1})],
            "tracking_ids": [10],
        }
        timings = [{"frame_idx": i, "wall_ms": ms} for i, ms in enumerate([230, 30, 20], 1)]
        score = evaluate_stream(snapshot, timings, [0, 1, 1.1, 1.5], gt, [])
        self.assertEqual(score["matched_objects"], 0)
        self.assertEqual(score["pending_group_tracks"], 1)
        self.assertEqual(score["tracking_tracks"], 1)
        self.assertEqual(score["non_pending_tracks"], 1)
        self.assertEqual(score["estimated_no_drop_delay_s"]["median"], .16)
        self.assertEqual(score["estimated_no_drop_delay_s"]["last"], .02)
        with self.assertRaises(ValueError):
            evaluate_stream(snapshot, timings[:1], [0, 1], gt, [])

    @staticmethod
    def mock_recording(folder, stack):
        (folder / "timestamps.json").write_text("[1, 2, 3]")
        (folder / "camera_info.json").write_text(
            json.dumps({"intrinsics": np.eye(3).tolist(), "width": 10, "height": 10})
        )
        stack.enter_context(patch("run_realtime.load_frame", return_value=(None, None, None)))
        stack.enter_context(patch("online_vehicles.VehicleWorker._detect", return_value=[]))
        zones = stack.enter_context(patch("scene_zone_events.AsyncSceneZoneWorker")).return_value
        zones.scanned_keyframes = 0
        zones.review_report.return_value = {"stats": {}, "reviews": []}
        zones.flush.return_value = []
        zones.snapshot.return_value = []
        init = stack.enter_context(patch("run_realtime.init_memory_db"))
        reloc = stack.enter_context(patch("run_realtime.OnlineRelocalizer"))
        reloc.return_value.surface = None
        tracker = stack.enter_context(patch("run_realtime.HybridPerceptionTracker"))
        updater = stack.enter_context(patch("run_realtime.OnlineMemoryUpdater"))
        updater.return_value.corrected_posts = {}
        updater.return_value.query_poses = {}
        updater.return_value.query_dataset = folder
        updater.return_value.session_id = folder.name
        updater.return_value.groups = {}
        updater.return_value.held_group_tracks = {}
        updater.return_value.contested_departures = []
        updater.return_value.finalize_departures.return_value = 0
        con = sqlite3.connect(":memory:")
        con.executescript(LEDGER_SCHEMA.read_text())
        con.execute("INSERT INTO sessions VALUES (?,1,'2026','map_v1','[]',0,'{}')", (folder.name,))
        stack.callback(con.close)
        updater.return_value.con = con
        updater.return_value.tier1_alerts = []
        updater.return_value.record_groups.return_value = []
        slow = stack.enter_context(patch("run_realtime.AsyncSlowWorker"))
        slow.return_value.confirmed_alerts = []
        slow.return_value.rejected_candidates = []
        slow.return_value.vlm_calls = 0
        return init, reloc, tracker, updater, slow

    def test_stream_snapshot_keeps_people_without_activity_or_instance_replay(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            folder = Path(tmp)
            output = folder / "output"
            init, reloc, tracker, updater, _ = self.mock_recording(folder, stack)
            init.return_value = updater.return_value.con
            reloc.return_value.localize_frame.side_effect = [
                dict(frame_idx=0, status="unlocalized", elapsed_ms=1, pose=None),
                dict(frame_idx=1, status="localized", elapsed_ms=1, pose=pose(1).tolist()),
                dict(frame_idx=2, status="localized", elapsed_ms=1, pose=pose(2).tolist()),
            ]
            people = [{"bbox_xyxy": [1, 1, 5, 9], "class_name": "person", "confidence": 0.9,
                       "description": "person"}]
            person = dict(cls="person", box=[1, 1, 5, 9], conf=.9)
            tracker.return_value.detect_foreground.side_effect = [[person], [], [person]]
            tracker.return_value.track_prepared.side_effect = [{"people": []}, {"people": people}]
            argv = [
                "run_realtime.py", "--dataset", str(folder), "--out", str(output),
                "--device", "cpu", "--stream-snapshot", "--skip-activity", "--no-finalize-instances",
            ]
            with (
                patch.object(run_realtime.sys, "argv", argv),
                patch("semantic_gate.SemanticGate"),
                patch.object(run_realtime, "replay_activity", return_value={}) as activity,
                patch.object(run_realtime, "finalize_instances") as finalize,
            ):
                run_realtime.main()
            activity.assert_not_called()
            finalize.assert_not_called()
            self.assertEqual(json.loads((output / "stream_snapshot.json").read_text())["frames"], 3)
            log = output / "activity/humans-detected.jsonl"
            self.assertEqual(
                [json.loads(row) for row in log.read_text().splitlines()],
                [{"frame_index": i, "humans": people} for i in (0, 2)],
            )

    def test_follow_publishes_before_eof_without_recording_metadata_or_replay(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            folder = Path(tmp)
            output = folder / "output"
            init, reloc, tracker, updater, _ = self.mock_recording(folder, stack)
            init.return_value = updater.return_value.con
            (folder / "timestamps.json").unlink()
            reloc.return_value.localize_frame.side_effect = [
                dict(frame_idx=i, status="localized", elapsed_ms=1, pose=pose(i).tolist())
                for i in range(3)
            ]
            tracker.return_value.detect_foreground.return_value = []
            tracker.return_value.track_prepared.return_value = {"people": []}

            def incoming():
                yield '{"frame_idx":0,"timestamp":1.0}\n'
                # Upstream hasn't even made the next image available yet.
                snapshot = json.loads((output / "live_map.json").read_text())
                self.assertEqual(snapshot["stage"], "running")
                self.assertEqual(snapshot["frame"], 0)
                self.assertIsNone(snapshot["total_frames"])
                self.assertEqual(tracker.return_value.track_prepared.call_count, 1)
                yield '{"frame_idx":1,"timestamp":1.1}\n'
                yield '{"frame_idx":2,"timestamp":1.2}\n'

            argv = ["run_realtime.py", "--dataset", str(folder), "--out", str(output),
                    "--device", "cpu", "--follow", "--no-semantic-gate"]
            with (
                patch.object(run_realtime.sys, "argv", argv),
                patch.object(run_realtime.sys, "stdin", incoming()),
                patch("online_activity.OnlineActivityWorker") as actor,
                patch.object(run_realtime, "replay_activity") as replay,
                patch.object(run_realtime, "finalize_instances") as finalize,
            ):
                actor.return_value.stats = {}
                run_realtime.main()
            self.assertEqual(actor.call_args.kwargs["interval_s"], 2.5)
            self.assertEqual(actor.return_value.submit.call_count, 3)
            actor.return_value.flush.assert_called_once()
            replay.assert_not_called()
            finalize.assert_not_called()
            self.assertEqual(json.loads((output / "timestamps.json").read_text()), [1., 1.1, 1.2])
            final = json.loads((output / "live_map.json").read_text())
            self.assertEqual((final["total_frames"], final["stage"]), (3, "finished"))
            self.assertTrue(final["stats"]["consistency_checked"])

    def test_follow_refuses_out_of_order_input(self):
        for bad in ({"frame_idx": 2, "timestamp": 1.1}, {"frame_idx": 1, "timestamp": .9},
                    {"frame_idx": 1, "timestamp": float("nan")}):
            with self.assertRaises(ValueError):
                list(run_realtime.frame_notifications(['{"frame_idx":0,"timestamp":1}', json.dumps(bad)]))

    def test_stream_snapshot_precedes_group_departure_and_worker_finalization(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            folder = Path(tmp)
            _, reloc, tracker, updater, slow = self.mock_recording(folder, stack)
            reloc.return_value.localize_frame.side_effect = [
                dict(frame_idx=i, status="localized", elapsed_ms=1, pose=pose(i).tolist())
                for i in range(3)
            ]
            held = OnlineTrack(7, "sign", "immovable", 0, 0, committed=True)
            tentative = OnlineTrack(8, "sign", "immovable", 0, 0)
            for track in (held, tentative):
                for i in range(3):
                    track.add_obs(i, np.ones(3), np.ones(3), [1, 1, 4, 5], 0.8, 3, False, "park")
            tracker.return_value.tracks = {7: held, 8: tentative}
            memory, worker = updater.return_value, slow.return_value
            memory.held_group_tracks = {7: held}
            memory.group_metadata.return_value = {}
            live = {"seq": 1, "change_type": "replaced"}
            departed = {"seq": 2, "change_type": "departed"}
            worker.all_candidates = []

            def process_frame(index, *images_and_pose):
                if index == 2:
                    worker.all_candidates.append(live)
                    worker.confirmed_alerts.append(live)
                return {"people": []}

            def resolve_group():
                memory.held_group_tracks.clear()
                held.matched_entity_id = "resolved"

            tracker.return_value.process_frame.side_effect = process_frame
            memory.finalize_group_matching.side_effect = resolve_group
            memory.finalize_departures.side_effect = lambda: worker.all_candidates.append(departed)
            worker.stop_and_drain.side_effect = lambda **kw: worker.confirmed_alerts.append(departed)
            dynamic = stack.enter_context(patch("dynamic_tracker.DynamicObjectTracker")).return_value
            dynamic.flush_all.return_value = [{"track_id": 5}]
            local = stack.enter_context(patch("local_window_settler.LocalWindowSettler")).return_value
            local.summary.side_effect = lambda: {"batches": int(local.flush.called)}
            local.flush.return_value = []
            run_realtime.run_pipeline(
                folder, folder, folder, folder, folder, device_str="cpu",
                semantic_gate=False, stream_snapshot=True, incremental=False,
            )
            snapshot = json.loads((folder / "stream_snapshot.json").read_text())
            self.assertEqual(snapshot["pending_group_ids"], [7])
            self.assertEqual(snapshot["submitted_candidates"], 1)
            self.assertEqual(snapshot["tier2_confirmed"], [live])
            self.assertEqual(snapshot["settled_dynamic_tracks"], 0)
            self.assertEqual(snapshot["local_window_settle"], {"batches": 0})
            self.assertEqual(
                snapshot["tracks"],
                [{"track_id": 7, "class_name": "sign", "position_m": [1, 1, 1], "matched_entity_id": None}],
            )
            self.assertEqual(worker.all_candidates, [live, departed])
            alerts = json.loads((folder / "alerts.json").read_text())
            tracks = json.loads((folder / "tracks.json").read_text())
            runtime = json.loads((folder / "runtime.json").read_text())
            self.assertEqual(alerts["tier2_confirmed"], [live, departed])
            self.assertEqual(tracks[0]["matched_entity_id"], "resolved")
            self.assertEqual(runtime["dynamic_tracks_count"], 1)
            self.assertEqual(runtime["local_window_settle"], {"batches": 1})

    def test_automatic_end_trim_keeps_activity_enabled_and_original_frame_numbers(self):
        with TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "new-recording"
            dataset.mkdir()
            (dataset / "timestamps.json").write_text(json.dumps(list(range(10))))
            output = Path(tmp) / "output"
            (output / "activity").mkdir(parents=True)
            argv = ["run_realtime.py", "--no-incremental", "--auto-trim-indoor",
                    "--dataset", str(dataset), "--out", str(output)]
            with (
                patch.object(run_realtime.sys, "argv", argv),
                patch(
                    "indoor_trim.detect_outdoor_range",
                    return_value={
                        "start_frame": 2,
                        "end_frame_exclusive": 8,
                    },
                ) as detect,
                patch.object(run_realtime, "run_pipeline") as pipeline,
                patch.object(run_realtime, "finalize_instances") as finalize,
                patch.object(
                    run_realtime, "replay_activity", return_value={}
                ) as activity,
            ):
                run_realtime.main()
            finalize.assert_called_once()
            self.assertEqual(detect.call_args.args[:2], (dataset, list(range(10))))
            self.assertEqual(pipeline.call_args.kwargs["start"], 2)
            self.assertEqual(pipeline.call_args.kwargs["limit"], 6)
            self.assertTrue(pipeline.call_args.kwargs["collect_activity"])
            activity.assert_called_once_with(dataset, output, dataset.name, "cuda:0")
            summary = json.loads((output / "trim.json").read_text())
            self.assertEqual(summary["removed_head_frames"], 2)
            self.assertEqual(summary["removed_tail_frames"], 2)
            self.assertEqual(summary["processed_frames"], 6)

    def test_exploration_backfill_updates_path_without_replaying_old_observations(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            folder = Path(tmp)
            (folder / "manifest.json").write_text('{"map_version": "map_v1"}')
            init, reloc, tracker, updater, _ = self.mock_recording(folder, stack)
            init.return_value = updater.return_value.con
            tracker.return_value.detect_foreground.return_value = [
                dict(cls="person", box=[1, 1, 5, 9], conf=.9)
            ]
            tracker.return_value.track_prepared.return_value = {"people": []}
            loc = dict(status="localized", pose=np.eye(4).tolist(), elapsed_ms=1, method="map_local_anchor")
            reloc.return_value.localize_frame.side_effect = [
                dict(loc, frame_idx=0),
                dict(status="unlocalized", pose=None, elapsed_ms=4, frame_idx=1, method="unlocalized"),
                dict(loc, frame_idx=2),
            ]
            explorer = stack.enter_context(patch("exploration.ExplorationTracker")).return_value
            explorer.events = []
            explorer.finish.return_value = {}

            def observe(record, *args, **kwargs):
                if record["frame_idx"] == 2:
                    record["backfilled"] = [dict(loc, frame_idx=1, recovered_at_frame=2,
                                                  method="exploration_backfill")]

            explorer.observe.side_effect = observe
            run_realtime.run_pipeline(folder, folder, folder, folder, folder, enable_vlm=False,
                                      semantic_gate=False, exploration=True, dynamic_filter=True)
            self.assertEqual(explorer.observe.call_count, 3)
            self.assertEqual(tracker.return_value.detect_foreground.call_count, 3)
            tracker.return_value.process_frame.assert_not_called()
            self.assertEqual([c.args[0] for c in tracker.return_value.track_prepared.call_args_list], [0, 2])
            self.assertEqual(sorted(updater.return_value.query_poses), [0, 1, 2])
            self.assertEqual(reloc.return_value.localize_frame.call_args.kwargs["dynamic_boxes"], [(1, 1, 5, 9)])
            stats = json.loads((folder / "runtime.json").read_text())
            self.assertEqual(stats["exploration_backfilled_frames"], 1)
            self.assertEqual(stats["live_localized_frames"], 2)
            self.assertEqual(stats["localized_frames"], 3)

    def test_live_and_final_logs_disagree_only_on_verified_backfill(self):
        identity = np.eye(4).tolist()
        pending = {"status": "unlocalized", "elapsed_ms": 11.0, "pose": None}
        localized = {"status": "localized", "elapsed_ms": 20.0, "pose": identity}
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            folder = Path(tmp)
            init, reloc, tracker, _, _ = self.mock_recording(folder, stack)
            people = [
                {"bbox_xyxy": [1, 1, 5, 9], "class_name": "person", "confidence": 0.9}
            ]
            tracker.return_value.detect_people.return_value = people
            tracker.return_value.prepare_detections.return_value = {"people": people}
            tracker.return_value.process_frame.return_value = {"people": people}
            reloc.return_value.localize_frame.side_effect = [
                dict(pending, frame_idx=0),
                dict(pending, frame_idx=1),
                dict(
                    localized,
                    frame_idx=2,
                    backfilled=[dict(localized, frame_idx=0, recovered_at_frame=2)],
                ),
            ]
            run_realtime.run_pipeline(
                folder,
                folder,
                folder,
                folder,
                folder,
                enable_vlm=False,
                semantic_gate=False,
                collect_activity=True,
            )
            self.assertEqual(init.call_args.kwargs["session_id"], folder.name)
            self.assertEqual(init.call_args.kwargs["prior_seq"], 1)
            self.assertEqual(reloc.call_args.kwargs["query_camera"]["width"], 10)
            self.assertEqual(
                init.call_args.kwargs["captured_at"], "1970-01-01T00:00:01+00:00"
            )
            self.assertEqual(
                [c.args[0] for c in tracker.return_value.process_frame.call_args_list],
                [0, 2],
            )
            live = list(
                map(json.loads, (folder / "poses_live.ndjson").read_text().splitlines())
            )
            final = list(
                map(json.loads, (folder / "poses.ndjson").read_text().splitlines())
            )
            self.assertEqual(live[0]["status"], "unlocalized")
            self.assertEqual(final[0]["status"], "localized")
            self.assertEqual(final[0]["elapsed_ms"], 11.0)
            self.assertEqual(live[1:], final[1:])
            metrics = json.loads((folder / "runtime.json").read_text())
            self.assertEqual(metrics["live_localized_frames"], 1)
            self.assertEqual(metrics["backfilled_frames"], 1)
            self.assertEqual(metrics["lost_frames"], 1)
            self.assertEqual(tracker.return_value.detect_people.call_count, 2)
            observed = (
                (folder / "activity/humans-detected.jsonl").read_text().splitlines()
            )
            self.assertEqual(
                [json.loads(row)["frame_index"] for row in observed], [0, 1, 2]
            )
            # Reused logs must preserve the real relock time even if a replay
            # stops before that frame. No cached detections should be committed.
            tracker.return_value.reset_mock()
            out = folder / "short"
            run_realtime.run_pipeline(
                folder,
                folder,
                folder,
                folder,
                out,
                reuse_poses=folder / "poses.ndjson",
                limit=2,
                cache_lost_detections=True,
                enable_vlm=False,
                semantic_gate=False,
                collect_activity=True,
            )
            self.assertEqual(tracker.return_value.prepare_detections.call_count, 2)
            tracker.return_value.detect_people.assert_not_called()
            tracker.return_value.track_prepared.assert_not_called()
            tracker.return_value.process_frame.assert_not_called()
            observed = (out / "activity/humans-detected.jsonl").read_text().splitlines()
            self.assertEqual(
                [json.loads(row)["frame_index"] for row in observed], [0, 1]
            )


if __name__ == "__main__":
    unittest.main()
