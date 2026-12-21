"""Projection tests with a tiny synthetic patrol and no installed viewer or model."""

import json
import shutil
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

import incremental_showcase as showcase

SID = "20260814_094002"
PRIOR = "20260813_152548"
LATER = "20260814_152853"


class IncrementalShowcaseTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        project = patch.object(showcase, "PROJECT", self.root)
        project.start()
        self.addCleanup(project.stop)
        run = self.run_dir = self.root / "live"
        dataset = self.root / SID
        for parent in (run / "activity", run / "alert_images", dataset / "rgb", self.root / PRIOR / "rgb"):
            parent.mkdir(parents=True)
        for i in range(3):
            image = np.full((64, 96, 3), 30 + i * 50, dtype=np.uint8)
            cv2.imwrite(str(dataset / "rgb" / f"{i:06d}.png"), image)
        old = self.root / PRIOR / "rgb/000001.png"
        cv2.imwrite(str(old), 255 - image)
        comparison = run / "alert_images/pair.jpg"
        cv2.imwrite(str(comparison), image)
        left, right = [6, 8, 24, 44], [56, 7, 74, 45]
        boxes = [{"bbox_xyxy": left}]
        tracks = [
            dict(track_id=i, class_name="car", group_entity_id="group:parking", matched_entity_id=f"car{i}",
                 first_frame=0, last_frame=1, best_frame=1, best_box=box, frames=[0, 1], num_obs=2,
                 observations=[dict(frame_idx=f, box=box) for f in range(2)], position_m=[i, 0, 0],
                 dimensions_m=[2, 1, 1], mobility="movable")
            for i, box in enumerate((left, right), 1)
        ]
        verdict = {"desc_zh": "车辆外观不同。"}
        change = dict(seq=7, change_type="replaced", class_name="car", entity_id="old", new_entity_id="car2",
                      track_id=2, position_m=[2, 0, 0], detected_frame=2, best_box=right, best_frame=1,
                      comparison_image=str(comparison), verdict=verdict, review_stage="local")
        group = dict(group_entity_id="group:parking", name="车组", member_track_ids=[1, 2], overview_track_ids=[],
                     class_name="car", position_m=[1.5, 0, 0], overview_frame=1, overview_box=[6, 7, 74, 45],
                     member_reference_frame=1, member_reference_boxes=[{"bbox": left}, {"bbox": right}])
        event = dict(event_id="activity", event_type="human_activity", summary_zh="步行", position_m=[1, 0, 0],
                     human_review="pending", metadata=dict(frame=1, boxes=boxes, frame_start=0, frame_end=1,
                         frame_count=2, person_track_id=1, max_conf=.9,
                         evidence_views=[dict(frame=0, boxes=boxes), dict(frame=1, boxes=boxes)]))
        zone = dict(id="zone", event_type="construction_zone", summary_zh="围挡", position=[1, 2, 0],
                    frame=2, frame_start=2, frame_end=2, sightings=1, best_bbox_xyxy=right,
                    footprint_xy=[[0, 0], [0, 1], [2, 1]], evidence_frames=[2], area_m2=1, status="observed")
        state = dict(session_id=SID, stage="finished", frame=2, tracks=tracks, groups=[group],
                     events=[event], zones=[zone], changes=[change])
        (run / "live_map.json").write_text(json.dumps(state))
        (run / "tracks.json").write_text(json.dumps(tracks))
        (run / "timestamps.json").write_text(json.dumps([10, 11, 12]))
        (run / "activity/events.json").write_text(json.dumps(
            dict(session_id=SID, source="online", dataset=str(dataset), events=[event])))
        (run / "activity/humans-detected.jsonl").write_text(
            "".join(json.dumps(dict(frame_index=i, humans=boxes)) + "\n" for i in range(2)))
        (run / "poses.ndjson").write_text("".join(json.dumps(
            dict(status="localized", pose=np.eye(4).tolist())) + "\n" for _ in range(3)))
        (self.root / "performance.json").write_text(json.dumps(dict(frames=3, processed_fps=3)))
        db = sqlite3.connect(run / "memory.sqlite3")
        self.addCleanup(db.close)
        db.executescript("""
            CREATE TABLE sessions(session_id,seq_no);
            CREATE TABLE entities(entity_id,first_seen_seq);
            CREATE TABLE entity_observations(session_id,source_frame_path,observation_kind);
            CREATE TABLE events(event_id,session_id,event_type,details_json);
            INSERT INTO entities VALUES ('car1', 1),('car2', 2);
        """)
        db.executemany("INSERT INTO sessions VALUES (?,?)", [(PRIOR, 1), (SID, 2)])
        db.execute("INSERT INTO entity_observations VALUES (?,?,'seen')", (PRIOR, str(old)))
        self.details = dict(verdict=verdict, best_frame=1, history_views=[dict(rgb_path=str(old), box=left)])
        db.execute("INSERT INTO events VALUES (?,?,?,?)", (
            f"event:rt:{SID}:replaced:old", SID, "object_change", json.dumps(self.details)))
        db.commit()

    def test_review_removes_only_the_matching_change_and_exact_prior_track(self):
        review = dict(session_id=SID, history_session_id=PRIOR, event_id=f"event:rt:{SID}:replaced:old",
                      detected_frame=2, class_name="car", change_type="replaced", entity_id="old",
                      frame=1, box=[6, 8, 24, 44], history_track_id=1, exclude_history_track=True,
                      reason="历史框与实物不符。")
        path = self.root / "reviews.json"
        path.write_text(json.dumps([review]))
        output = self.root / "stage"
        output.mkdir()
        with patch.object(showcase, "EXCLUSIONS", path):
            payload, images = showcase.build_incremental_payload(self.run_dir, output_dir=output)
            self.assertFalse(any(e.get("is_model_change") for e in payload["events"]))
            self.assertEqual(payload["review_exclusions"], [dict(review, kind="change", index="C7")])
            self.assertEqual(len(payload["objects"]), 2)  # same track number on a later day
            self.assertFalse((self.run_dir / "showcase-assets").exists())
            self.assertTrue(any(output in p.parents for p in images.values()))
            path.write_text(json.dumps([dict(review, frame=0)]))
            with self.assertRaisesRegex(ValueError, "Stale change"):
                showcase.build_incremental_payload(self.run_dir, inline_crops=True)
        obj = dict(id="prior:1", track_id=1, matched_entity_id="old", index=1,
                   frame=1, box=review["box"], class_name="car")
        objects = [obj]
        with self.assertRaisesRegex(ValueError, "Stale object"):
            showcase._apply_exclusions(PRIOR, objects, [], [], [dict(review, box=[1, 1, 2, 2])])
        self.assertFalse(showcase._apply_exclusions(PRIOR, objects, [], [], [dict(review, exclude_history_track=False)]))
        self.assertEqual(objects, [obj])
        removed = showcase._apply_exclusions(PRIOR, objects, [], [], [review])
        self.assertEqual(objects, [])
        self.assertEqual(removed[0]["kind"], "object")

    def test_projection_uses_verified_route_breaks_and_separate_exploration_evidence(self):
        from publish_latest_showcase import attach_incremental_session

        ledger = sqlite3.connect(":memory:")
        self.addCleanup(ledger.close)
        ledger.executescript("""
            CREATE TABLE sessions(session_id,seq_no,metadata_json);
            CREATE TABLE session_poses(session_id,frame_idx,timestamp_s,status,pose);
            CREATE TABLE events(event_id,session_id,event_type,position_m,summary_zh,human_review,event_time_s,details_json);
        """)
        route = dict(frames=3, localized=2, dataset=str(self.root/SID), map_revision="map_v1+extra")
        ledger.executemany("INSERT INTO sessions VALUES (?,?,?)", [
            (PRIOR, 1, "{}"), (SID, 2, json.dumps(dict(localization_replay=route)))])
        pose = np.eye(4)
        pose[0, 3] = 6
        ledger.executemany("INSERT INTO session_poses VALUES (?,?,?,?,?)", [
            (SID, 0, 10, "localized", json.dumps(pose.tolist())),
            (SID, 1, 11, "lost", None), (SID, 2, 12, "localized", json.dumps(np.eye(4).tolist()))])
        for i, status in [(0, "confirmed"), (2, "revisit")]:
            info = dict(status=status, frame_start=i, frame_idx=i, frame_end=i, confirmed_at_frame=i,
                        area_id="park", map_revision="map_v1+extra", timestamp_end=10+i)
            ledger.execute("INSERT INTO events VALUES (?,?,?,?,?,?,?,?)",
                           (f"new_area:{SID}:{i:06d}", SID, "new_area", "[6,0,0]", "扩图",
                            "pending", 10+i, json.dumps(info)))
        payload, assets = showcase.build_incremental_payload(self.run_dir, exploration_db=ledger, inline_crops=True)
        self.assertEqual(payload["camera"], [[6, 0, 0], [0, 0, 0]])
        self.assertEqual(payload["objects"][0]["position"], [1, 0, 0])
        areas = [e for e in payload["events"] if e["event_type"] == "new_area"]
        self.assertEqual([e["area_status"] for e in areas], ["confirmed", "revisit"])
        for e in areas:
            url = e["evidence_views"][0]["original_url"]
            self.assertEqual(assets[Path(url).name], self.root / SID / "rgb" / f"{e['frame']:06d}.png")
        history = {"session_views": {}, "objects": [], "events": []}
        attach_incremental_session(history, [], payload)
        self.assertEqual(history["session_views"][SID]["camera_breaks"], [1])
        self.assertIn(areas[0]["id"], history["session_views"][SID]["event_ids"])
        ledger.execute("UPDATE session_poses SET timestamp_s=12.1 WHERE frame_idx=2")
        with self.assertRaisesRegex(ValueError, "timeline mismatch"):
            showcase.build_incremental_payload(self.run_dir, exploration_db=ledger, inline_crops=True)

    def _third_session(self, sid=LATER):
        """Reuse track IDs and frame numbers on two different patrols."""
        external = TemporaryDirectory()
        self.addCleanup(external.cleanup)
        second_dataset = Path(external.name) / SID
        shutil.copytree(self.root / SID, second_dataset)
        run = self.root / "later/live"
        shutil.copytree(self.run_dir, run)
        shutil.copytree(self.root / SID, self.root / sid)
        for filename in ("live_map.json", "activity/events.json"):
            path = run / filename
            data = json.loads(path.read_text().replace(SID, sid))
            data["events"][0]["metadata"]["source_event_ids"] = ["activity", "fragment"]
            if filename == "live_map.json":
                data["changes"][0]["comparison_image"] = str(run / "alert_images/pair.jpg")
            path.write_text(json.dumps(data))
        old = second_dataset / "rgb/000001.png"
        db = sqlite3.connect(run / "memory.sqlite3")
        self.addCleanup(db.close)
        db.execute("INSERT INTO sessions VALUES (?,3)", (sid,))
        db.execute("INSERT INTO entity_observations VALUES (?,?,'seen')", (SID, str(old)))
        details = {**self.details, "history_views": [{"rgb_path": str(old), "box": [6, 8, 24, 44]}]}
        db.execute("INSERT INTO events VALUES (?,?,?,?)", (
            f"event:rt:{sid}:replaced:old", sid, "object_change", json.dumps(details)))
        db.commit()
        return run, old

    def test_republish_uses_the_explicit_list_and_never_picks_up_an_unfinished_run(self):
        import publish_latest_showcase as publisher

        manifest = self.root / "showcase-incremental.json"
        (self.root / "unfinished").mkdir()
        with patch.object(publisher, "INCREMENTAL_MANIFEST", manifest), patch.object(
            publisher, "INCREMENTAL_RUN", self.run_dir
        ):
            self.assertEqual(publisher.default_incremental_runs(), [self.run_dir])
            later, _ = self._third_session()
            manifest.write_text(json.dumps(["live", str(later.relative_to(self.root))]))
            self.assertEqual(publisher.default_incremental_runs(), [self.run_dir, later])
            manifest.write_text('["live", "missing"]')
            with self.assertRaises(FileNotFoundError):
                publisher.default_incremental_runs()
            manifest.write_text('[]')
            with self.assertRaises(ValueError):
                publisher.default_incremental_runs()

    def test_online_replay_has_separate_frame_links_from_the_historical_map(self):
        sid = "20260827_151638"
        later, _ = self._third_session(sid)
        data, assets = showcase.build_incremental_payload(later)
        self.assertEqual(data["session_id"], sid)
        self.assertEqual(data["view_id"], sid + "-inc")
        self.assertEqual(data["objects"][0]["frame_url"], f"/guide/history-frame-{sid}-inc-000001.png")
        self.assertNotIn(f"history-frame-{sid}-000001.png", assets)
        self.assertEqual(assets[f"history-frame-{sid}-inc-000001.png"], self.root / sid / "rgb/000001.png")
        self.assertTrue(all(e["session_id"] == sid for e in data["events"]))

    def test_multiple_patrols_export_disjoint_assets_and_exact_historical_source(self):
        from publish_latest_showcase import (
            attach_incremental_session,
            load_incremental_sessions,
        )

        later, source = self._third_session()
        for run in (self.run_dir, later):
            for name in ("gpu.csv", "frame_metrics.csv"):
                (run.parent / name).write_text(str(run))
        (early, late), assets = load_incremental_sessions([later, self.root])
        self.assertEqual(early["prefix"], "inc0814")
        self.assertEqual((late["phase"], late["day"], late["time"]), (3, "08-14", "15:28"))
        self.assertEqual(late["baseline_session_id"], PRIOR)
        self.assertEqual(late["previous_session_id"], SID)
        self.assertTrue(late["objects"][1]["linked_prior"])
        self.assertEqual(len(late["events"]), 3)
        for key in ("objects", "groups", "events"):
            self.assertFalse({r["id"] for r in early[key]} & {r["id"] for r in late[key]})
        for period, run in ((early, self.run_dir), (late, later)):
            self.assertEqual(len(period["downloads"]), 2)
            for name, _ in period["downloads"]:
                self.assertEqual(assets[name].read_text(), str(run))
        change = late["events"][1]
        self.assertEqual(change["comparison_label"], "08-14 09:40→08-14 15:28")
        self.assertEqual(change["history_session_ids"], [SID])
        _, current, previous = change["evidence_views"]
        self.assertEqual(assets[Path(previous["original_url"]).name], source)
        self.assertEqual(assets[Path(current["original_url"]).name], self.root / LATER / "rgb/000001.png")
        history = {"session_views": {}, "objects": [], "events": []}
        place = {"place_id": "A", "map_version": "test", "position_m": [0, 0, 0],
                 "polygon_xy": [[-4, -4], [4, -4], [4, 4], [-4, 4]]}
        memory = [{"place": place, "history": []}]
        for payload in (early, late):
            attach_incremental_session(history, memory, payload)
        self.assertEqual([item["session_id"] for item in history["incrementals"]], [SID, LATER])
        self.assertEqual(history["event_aliases"][late["prefix"] + ":fragment"], late["events"][0]["id"])
        self.assertEqual([row["coverage"]["frames"] for row in memory[0]["history"]], [3, 3])
        for row in memory[0]["history"]:
            self.assertEqual(history["session_views"][row["session_id"]]["event_ids"],
                             [e["incremental_id"] for e in row["episodes"]])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load_incremental_sessions([later, later])

    def test_current_frame_cannot_be_published_as_a_historical_view(self):
        self.details["history_views"][0]["rgb_path"] = str(self.root / SID / "rgb/000001.png")
        db = sqlite3.connect(self.run_dir / "memory.sqlite3")
        self.addCleanup(db.close)
        db.execute("UPDATE events SET details_json=?", (json.dumps(self.details),))
        db.commit()
        with self.assertRaisesRegex(ValueError, "Unexpected prior frame"):
            showcase.build_incremental_payload(self.run_dir)

    def test_rejects_recording_mixups_in_measurements_and_activity(self):
        report = self.root / "performance.json"
        report.write_text(json.dumps({"frames": 3, "session_id": LATER}))
        with self.assertRaisesRegex(ValueError, "Mismatched performance"):
            showcase.build_incremental_payload(self.run_dir)
        report.unlink()
        foreign = json.loads((self.run_dir / "live_map.json").read_text())["events"][0]
        self._set_events([{**foreign, "session_id": LATER}])
        with self.assertRaisesRegex(ValueError, "Foreign activity"):
            showcase.build_incremental_payload(self.run_dir)

    def test_rejects_a_later_session_in_the_ledger(self):
        db = sqlite3.connect(self.run_dir / "memory.sqlite3")
        self.addCleanup(db.close)
        db.execute("INSERT INTO sessions VALUES (?,3)", (LATER,))
        db.commit()
        with self.assertRaisesRegex(ValueError, "chronological ledger"):
            showcase.build_incremental_payload(self.run_dir)

    def test_full_export_uses_actual_frame_and_stable_group_links(self):
        data, assets = showcase.build_incremental_payload(self.root)
        first, second = data["objects"]
        group, = data["groups"]
        self.assertEqual(group["group_members"], [first["id"], second["id"]])
        self.assertEqual(first["sign_group_view_id"], group["id"])
        self.assertTrue(first["linked_prior"])
        self.assertFalse(second["linked_prior"])
        self.assertEqual((first["first"], first["last"]), (10, 11))
        self.assertEqual(len(first["box_segments"]), 36)
        self.assertEqual(data["performance"]["frames"], 3)
        person, change, zone = data["events"]
        self.assertEqual([v["frame"] for v in person["evidence_views"]], [1, 1, 0])
        self.assertTrue(zone["is_zone_event"])
        self.assertEqual((change["frame"], change["detected_frame"]), (1, 2))
        comparison, current, prior = change["evidence_views"]
        self.assertEqual(assets[Path(comparison["image"]).name], self.run_dir / "alert_images/pair.jpg")
        self.assertEqual(assets[Path(current["original_url"]).name], self.root / SID / "rgb/000001.png")
        self.assertEqual(assets[Path(prior["original_url"]).name], self.root / PRIOR / "rgb/000001.png")
        self.assertTrue(all(Path(k).name == k and path.is_file() for k, path in assets.items()))
        output = json.dumps(data, allow_nan=False)
        for excluded in (str(self.root), "/frame?", "matched_gt", "20260827"):
            self.assertNotIn(excluded, output)
        self.assertEqual((data, assets), showcase.build_incremental_payload(self.run_dir))

    def test_inline_preview_does_not_create_crop_files(self):
        data, _ = showcase.build_incremental_payload(self.run_dir, inline_crops=True)
        self.assertTrue(data["objects"][0]["crop"].startswith("data:image/jpeg;base64,"))
        self.assertFalse((self.run_dir / "showcase-assets").exists())

    def test_local_departure_keeps_both_empty_slot_observations(self):
        path = self.run_dir / "live_map.json"
        state = json.loads(path.read_text())
        change, = state["changes"]
        change.update(change_type="departed", track_id=None, new_entity_id=None, detected_frame=1,
                      submitted_frame=2, best_frame=None, best_box=None, verdict={"object_gone": True})
        path.write_text(json.dumps(state))
        self.details.update(best_frame=None, verdict=change["verdict"], query_views=[
            {"frame_idx": 0, "proj_uv": [12, 28]}, {"frame_idx": 1, "proj_uv": [14, 27]},
        ])
        db = sqlite3.connect(self.run_dir / "memory.sqlite3")
        self.addCleanup(db.close)
        db.execute("UPDATE events SET event_id=?,details_json=?",
                   (f"event:rt:{SID}:departed:old", json.dumps(self.details)))
        db.commit()
        data, _ = showcase.build_incremental_payload(self.run_dir)
        _, departure, _ = data["events"]
        views = departure["evidence_views"]
        self.assertEqual((departure["frame"], departure["submitted_frame"]), (1, 2))
        self.assertEqual([(v["frame"], v["anchor_uv"]) for v in views if "anchor_uv" in v],
                         [(1, [14, 27]), (0, [12, 28])])
        self.assertEqual(departure["review_stage"], "local")

    def test_rejects_stale_export_after_another_run(self):
        path = self.run_dir / "tracks.json"
        rows = json.loads(path.read_text())
        rows[0]["position_m"][0] += 2
        path.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, "Stale track"):
            showcase.build_incremental_payload(self.run_dir)

    def test_rejects_mismatched_person_frame(self):
        (self.run_dir / "activity/humans-detected.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "person box"):
            showcase.build_incremental_payload(self.run_dir)

    def _set_events(self, events):
        for filename in ("live_map.json", "activity/events.json"):
            path = self.run_dir / filename
            data = json.loads(path.read_text())
            data.update(events=events, event_replay=True)
            path.write_text(json.dumps(data))

    def test_group_evidence_validates_every_box_and_keeps_original_numbers(self):
        boxes = [dict(bbox_xyxy=b) for b in ([6, 8, 24, 44], [56, 7, 74, 45])]
        person = json.loads((self.run_dir / "live_map.json").read_text())["events"][0]
        person["metadata"].update(boxes=boxes, evidence_views=[dict(frame=1, boxes=boxes)],
                                  source_event_indices=[9, 5], episode_kind="walking")
        self._set_events([person])
        with self.assertRaisesRegex(ValueError, "person box"):
            showcase.build_incremental_payload(self.run_dir)
        (self.run_dir / "activity/humans-detected.jsonl").write_text(json.dumps(dict(frame_index=1, humans=boxes)))
        data, _ = showcase.build_incremental_payload(self.run_dir)
        event = data["events"][0]
        self.assertEqual(event["index"], "A5")
        self.assertEqual(event["evidence_views"][1]["boxes"], [b["bbox_xyxy"] for b in boxes])
        self.assertGreater(event["crop_region"][2], 74)
        self.assertIn("A9", event["nearby_summary"])
        self.assertEqual(event["activity_source"], "replay")

    def test_vehicle_movement_time_is_separate_from_camera_sighting(self):
        boxes = [dict(bbox_xyxy=b, class_name="bus") for b in ([6, 8, 24, 44], [56, 7, 74, 45])]
        evidence = self.run_dir / "activity/vehicles-detected.jsonl"
        evidence.write_text(json.dumps(dict(frame_index=1, vehicles=boxes)))
        meta = dict(vehicle_type="bus", frame=1, frame_start=0, frame_end=2, frame_count=3,
                    max_conf=.9, position_source="camera_observer", boxes=boxes, max_visible=2,
                    evidence_views=[dict(frame=1, timestamp=11, boxes=boxes)])
        bus = dict(event_id="bus", event_type="vehicle_sighting", metadata=meta, summary_zh="大巴出现",
                   human_review="pending", position_m=[0, 0, 0])
        moving = dict(bus, event_id="move", event_type="dynamic_object_motion",
                      metadata=dict(meta, motion_start_s=11, motion_end_s=11.5))
        self._set_events([bus, moving])
        data, _ = showcase.build_incremental_payload(self.run_dir)
        sighting, motion = data["events"][:2]
        self.assertEqual(sighting["index"], "V1")
        self.assertEqual(sighting["max_visible"], 2)
        self.assertIn("相机观测点", sighting["position_label"])
        self.assertNotIn("motion_label", sighting)
        self.assertEqual(motion["motion_label"], "08:00:11.000 – 08:00:11.500")
        self.assertEqual(motion["time_label"], "08:00:10.000 – 08:00:12.000")
        evidence.write_text(json.dumps(dict(frame_index=0, vehicles=boxes)))
        with self.assertRaisesRegex(ValueError, "vehicle box"):
            showcase.build_incremental_payload(self.run_dir)

    def test_rejects_intermediate_state(self):
        path = self.run_dir / "live_map.json"
        state = json.loads(path.read_text())
        state["stage"] = "finalizing"
        path.write_text(json.dumps(state))
        with self.assertRaisesRegex(ValueError, "completed online"):
            showcase.build_incremental_payload(self.run_dir)


if __name__ == "__main__":
    unittest.main()
