import json
import sqlite3
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from landmark_diff import save_zone_events_to_ledger
from PIL import Image
from scene_zone_events import (
    AsyncSceneZoneWorker,
    SceneZoneEventDetector,
    confirm_unloading_sequence,
    normalize_anomaly_verdict,
    verify_scene_windows,
)


class SceneZoneSnapshots(unittest.TestCase):
    camera = np.array([[8, 0, 8], [0, 8, 4], [0, 0, 1]])
    rgb = np.zeros((8, 16, 3), dtype=np.uint8)

    def submit(self, worker, frame, x):
        pose = np.array([[0, 0, 1, x], [-1, 0, 0, 0], [0, -1, 0, 1.35], [0, 0, 0, 1]])
        self.assertTrue(worker.submit(frame, 1000 + frame / 10, self.rgb, pose))

    @patch.object(SceneZoneEventDetector, "score_frame_all", return_value=(0.5, [4, 2, 12, 5], {}))
    @patch("scene_zone_events.confirm_construction_vlm")
    def test_snapshot_while_next_inference_is_pending(self, confirm, score):
        started, release = threading.Event(), threading.Event()

        def verdict(image):
            if confirm.call_count == 2:
                started.set()
                release.wait(5)
            return {"has_construction": True, "action_kind": "barrier", "bbox_xyxy": None, "summary_zh": "施工围挡"}

        confirm.side_effect = verdict
        worker = AsyncSceneZoneWorker("s", self.camera, device="cpu")
        try:
            self.assertEqual(worker.snapshot(), [])
            self.submit(worker, 10, 0)
            self.submit(worker, 50, 4)
            self.assertTrue(started.wait(3))
            zones = worker.snapshot()
            self.assertEqual([z["evidence_frames"] for z in zones], [[10]])
            zones[0]["best_bbox_xyxy"][0] = -1
            zones[0]["footprint_xy"].clear()
            current = worker.snapshot()
            self.assertEqual(current[0]["best_bbox_xyxy"][0], 4)
            self.assertGreaterEqual(len(current[0]["footprint_xy"]), 3)
        finally:
            release.set()
            final = worker.flush()
        self.assertEqual(worker.snapshot(), final)
        self.assertEqual(final[0]["evidence_frames"], [10, 50])
        self.assertIs(final[0]["confirmed"], True)
        self.assertEqual(final[0]["action_kind"], "barrier")
        self.assertEqual(final[0]["sightings"], 2)
        self.assertEqual(current[0]["sightings"], 1)
        self.assertEqual((score.call_count, confirm.call_count), (2, 2))

    @patch.object(SceneZoneEventDetector, "score_frame_all")
    def test_negative_keyframe_keeps_prior_zones(self, score):
        score.side_effect = [(margin, [4, 2, 12, 5], {}) for margin in (0.5, 0.4, -0.3)]
        worker = AsyncSceneZoneWorker("s", self.camera, device="cpu", use_vlm=False)
        try:
            self.submit(worker, 0, 0)
            self.submit(worker, 100, 50)
            self.submit(worker, 110, 54)
        finally:
            final = worker.flush()
        self.assertEqual(worker.snapshot(), final)
        self.assertEqual([z["frame"] for z in final], [0, 100])
        for z in final:
            self.assertIs(z["confirmed"], False)
            self.assertEqual(z["status"], "candidate")
            self.assertIsNone(z["action_kind"])
        self.assertEqual(worker.scanned_keyframes, 3)

    @patch.object(SceneZoneEventDetector, "score_frame_all", return_value=(0.5, [4, 2, 12, 5], {}))
    @patch("scene_zone_events.confirm_construction_vlm")
    def test_adjacent_clip_candidate_barrier_and_active_site_stay_separate(self, confirm, score):
        self.rgb = self.rgb.copy()
        self.rgb[2:5, 4:12] = [255, 95, 0]
        confirm.side_effect = [
            TimeoutError(),
            {"has_construction": True, "action_kind": "barrier", "summary_zh": "橙色施工围挡，后方似乎正在施工。"},
            {"has_construction": True, "action_kind": "construction", "summary_zh": "工人正在开挖沟槽。"},
            {"has_construction": "false", "action_kind": "construction", "summary_zh": "工人正在挖沟。"},
            {"has_construction": True, "action_kind": "construction", "summary_zh": "疑似施工。"},
            {"has_construction": True, "action_kind": "construction", "summary_zh": "一辆卡车和几个工人。"},
        ]
        worker = AsyncSceneZoneWorker("s", self.camera, device="cpu")
        try:
            for i in range(6):
                self.submit(worker, i, 4 * i)
        finally:
            final = worker.flush()
        self.assertEqual([(z["confirmed"], z["action_kind"], z["evidence_frames"]) for z in final],
                         [(False, None, [0]), (True, "barrier", [1]), (True, "construction", [2])])
        self.assertEqual(final[1]["summary_zh"], "橙色施工围挡")

    @patch.object(SceneZoneEventDetector, "score_frame_all", return_value=(0.5, [4, 2, 12, 5], {}))
    @patch("urllib.request.urlopen")
    def test_excavator_boxes_in_thumbnail_coordinates_are_not_an_activity_or_count(self, http, score):
        reply = {
            "has_construction": True, "action_kind": "excavator", "summary_zh": "背景中有几台挖掘机。",
            "bbox_norm": [[560, 210, 630, 280], [570, 210, 630, 280]],
        }
        answer = {"choices": [{"message": {"content": json.dumps(reply)}}]}
        http.return_value.__enter__.return_value.read.return_value = json.dumps(answer).encode()
        detector = SceneZoneEventDetector("s", device="cpu")
        pose = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 1.35], [0, 0, 0, 1]])
        camera = np.array([[640, 0, 640], [0, 640, 360], [0, 0, 1]])
        detector.process_keyframe(0, 0, Image.new("RGB", (1280, 720)), camera, pose)
        zone, = detector.build_zone_events()
        self.assertEqual(zone["action_kind"], "excavator")
        self.assertEqual(zone["summary_zh"], "背景中有挖掘机。")
        self.assertEqual(zone["best_bbox_xyxy"], [800, 300, 900, 400])


class SceneActions(unittest.TestCase):
    def test_multiframe_transfer_survives_while_motorcycle_and_single_barrier_do_not(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(3):
                Image.new("RGB", (32, 32)).save(root / f"{i:06d}.png")
            events = [{"confirmed": True, "action_kind": kind, "sightings": 1, "frame": 1}
                      for kind in ("barrier", "cargo_cart", "cargo_transfer", "cargo_cart")]
            reviewer = Mock(side_effect=[{"handcart": False}, {"handcart": True, "load": "extinguishers"}])
            logs = []
            verify_scene_windows(events, root, [0, .5, 1], logs, review=reviewer)
            self.assertEqual([e["confirmed"] for e in events], [False, False, True, True])
            self.assertEqual(events[-1]["evidence_frames"], [0, 1, 2])
            self.assertEqual([r["outcome"] for r in logs], ["single_view_only", "no_cart"])

    def test_failed_transfer_is_reviewable_and_does_not_inflate_unloading(self):
        view = {"person_id": 1, "timestamp": 2, "frame": 1, "position": [1, 2, 3],
                "position_source": "camera_pose"}
        with TemporaryDirectory() as tmp, patch("scene_zone_events.confirm_unloading_sequence",
                                                side_effect=TimeoutError("offline")):
            root = Path(tmp)
            (root / "rgb").mkdir()
            Image.new("RGB", (128, 128)).save(root / "rgb" / "000001.png")
            worker = AsyncSceneZoneWorker("s", np.eye(3), device="cpu", rgb_dir=root / "rgb", timestamps=[1, 2, 3])
            pending, = worker.flush([view])
            self.assertEqual(worker.review_report()["stats"]["outcomes"]["sequence_failed"], 1)
            self.assertEqual(pending["review_subject"], "unloading_check")
            self.assertFalse(pending["transfer_confirmed"])
            con = sqlite3.connect(":memory:")
            self.addCleanup(con.close)
            con.execute("""CREATE TABLE events(event_id PRIMARY KEY, session_id, event_type, change_type,
                            position_m, summary_zh, evidence_paths, confidence, human_review, event_time_s, details_json)""")
            forged = {**pending, "id": "bad", "event_type": "unloading_activity", "action_kind": "unloading",
                      "status": "observed", "confirmed": True, "transfer_confirmed": True,
                      "transfer_from": "truck", "transfer_to": "ground"}
            self.assertEqual(save_zone_events_to_ledger(con, "s", root, [pending, forged]), 1)
            review, raw = con.execute("SELECT human_review,details_json FROM events").fetchone()
            self.assertEqual(review, "pending")
            self.assertEqual(json.loads(raw)["sub_event_type"], "scene_review")

    def test_anomaly_actions_reach_snapshot_with_distinct_tags(self):
        cases = [
            ("unloading_or_cargo", "cargo_cart", "一人拉着装有灭火器的蓝色推车。", "载货推车"),
            ("gardening_maintenance", "gardening", "园丁正在修剪绿篱。", "园艺养护"),
            ("gardening_maintenance", "watering", "园丁向花坛浇水，水流落在花丛中。", "园丁浇水"),
        ]
        for category, kind, summary, tag in cases:
            with self.subTest(kind=kind):
                events = self.detect(category, {"confirmed": True, "action_kind": kind, "summary_zh": summary})
                self.assertEqual(len(events), 1)
                event = events[0]
                self.assertIs(event["confirmed"], True)
                self.assertEqual(event["action_kind"], kind)
                self.assertEqual((event["activity_tag"], event["label"]), (tag, tag))
                self.assertEqual(event["summary_zh"], summary)
                self.assertEqual(event["evidence_frames"], [17])

    def detect(self, category, reply, use_vlm=True):
        detector = SceneZoneEventDetector("s", device="cpu")
        box = [4, 2, 12, 5]
        scores = (-0.3, box, {category: (0.5, box)})
        result = {"choices": [{"message": {"content": json.dumps(reply)}}]}
        with patch.object(detector, "score_frame_all", return_value=scores), patch("urllib.request.urlopen") as http, \
                patch("landmark_diff._vlm_dual_json", return_value={"action": reply.get("summary_zh")}):
            http.return_value.__enter__.return_value.read.return_value = json.dumps(result).encode()
            detector.process_keyframe(17, 123.0, Image.new("RGB", (16, 8)), np.eye(3), np.eye(4), use_vlm=use_vlm)
            if not use_vlm:
                http.assert_not_called()
        return detector.build_zone_events()

    def test_single_frame_and_passing_cart_do_not_prove_unloading(self):
        reply = {"confirmed": True, "action_kind": "unloading", "summary_zh": "工人从货车上搬下纸箱。"}
        self.assertEqual(self.detect("unloading_or_cargo", reply), [])
        with TemporaryDirectory() as root:
            for i in range(3):
                Image.new("RGB", (128, 128)).save(Path(root)/f"{i:06d}.png")
            def check(motion="拿起货物并转移", **kwargs):
                raw = dict(reply, transfer_from="truck", transfer_to="ground", source_frame=1, target_frame=3)
                review = Mock(side_effect=[{**raw, **kwargs}, {"action": motion}])
                return confirm_unloading_sequence(Path(root), 1, [0, 1.5, 3], review=review)
            self.assertEqual(check()["action_kind"], "unloading")
            self.assertEqual(check(summary_zh="工人从车厢卸下的纸箱堵住了通道。")["action_kind"],
                             "unloading_blockage")
            self.assertFalse(check(motion="推车移动")["confirmed"])
            self.assertFalse(check(source_frame=3, target_frame=1)["confirmed"])
            transfer = check(transfer_from="handcart", transfer_to="bus", summary_zh="人把箱子从推车搬进大巴。")
            self.assertEqual(transfer["action_kind"], "cargo_transfer")
            self.assertTrue(transfer["transfer_confirmed"])
            self.assertEqual(transfer["evidence_frames"], [0, 1, 2])
            lost = confirm_unloading_sequence(Path(root), 0, [0, 1.5, 3], crop=[1, 1, 100, 100])
            self.assertEqual(lost["reason"], "lost_crop")

    def test_early_failures_do_not_exhaust_a_session_quota(self):
        detector = SceneZoneEventDetector("s", device="cpu")
        final = {"confirmed": True, "summary_zh": "玻璃门前的独立灭火器"}
        with patch("scene_zone_events.confirm_anomaly_vlm", side_effect=[TimeoutError()] * 5 + [final]):
            for i in range(6):
                detector._review_extra(i, 10 * i, None, np.eye(4), "fire_extinguisher_pile", 0.1, [], True)
        self.assertEqual([e["frame"] for e in detector.build_zone_events()], [5])
        self.assertEqual(sum(r["outcome"] == "vlm_failed" for r in detector.review_log), 5)

    def test_stationary_camera_uses_time_gate_and_reloads_backlog(self):
        started, release = threading.Event(), threading.Event()
        with TemporaryDirectory() as tmp:
            def score(image):
                started.set()
                release.wait(5)
                return -1, [], {}
            with patch.object(SceneZoneEventDetector, "score_frame_all", side_effect=score):
                worker = AsyncSceneZoneWorker("s", np.eye(3), device="cpu", use_vlm=False,
                                              rgb_dir=tmp, max_interval_s=1.5)
                try:
                    for i in range(24):
                        rgb = np.zeros((8, 16, 3), dtype=np.uint8)
                        Image.fromarray(rgb).save(Path(tmp)/f"{i:06d}.png")
                        self.assertTrue(worker.submit(i, 1.5*i, rgb, np.eye(4)))
                    self.assertTrue(started.wait(2))
                finally:
                    release.set()
                    worker.flush()
            stats = worker.review_report()["stats"]
            self.assertEqual((stats["scanned"], stats["failed"], stats["dropped"]), (24, 0, 0))
            self.assertGreater(stats["deferred"], 0)

    def test_unconfirmed_or_malformed_reply_is_never_promoted(self):
        raw = {"confirmed": True, "action_kind": "watering", "summary_zh": "园丁在给花浇水。"}
        self.assertEqual(self.detect("gardening_maintenance", raw, use_vlm=False), [])
        for update in ({"confirmed": False}, {"confirmed": "false"}, {"confirmed": 1},
                       {"action_kind": "unloading"}, {"action_kind": None}, {"summary_zh": " "}):
            with self.subTest(update=update):
                self.assertEqual(self.detect("gardening_maintenance", {**raw, **update}), [])

    def test_nearby_objects_do_not_prove_actions(self):
        for kind, summary in [
            ("unloading", "有人推着纸箱从货车旁经过。"),
            ("unloading_blockage", "工人从货车上搬下物资，通道畅通。"),
            ("unloading_blockage", "货车堵住了道路。"),
            ("cargo_cart", "一人推着垃圾推车。"),
            ("cargo_cart", "停在一旁的载货推车。"),
            ("watering", "工人在花坛旁拿着水管。"),
            ("watering", "工人在花坛旁拿着浇水壶。"),
            ("watering", "园丁修剪花木，未见浇水。"),
            ("watering", "工人在绿化带旁的路面喷水降尘。"),
        ]:
            with self.subTest(summary=summary):
                category = "gardening_maintenance" if kind == "watering" else "unloading_or_cargo"
                reply = {"confirmed": True, "action_kind": kind, "summary_zh": summary}
                self.assertIs(normalize_anomaly_verdict(category, reply)["confirmed"], False)

    def test_other_anomalies_keep_count_and_change_type(self):
        pile = self.detect("fire_extinguisher_pile", {"confirmed": True, "summary_zh": "成排灭火器", "count_estimate": 6})
        self.assertEqual(pile[0]["count_estimate"], 6)
        blocked = self.detect("facility_blocked_or_open",
                              {"confirmed": True, "summary_zh": "消防柜被围堵", "change_type": "occluded"})
        self.assertEqual(blocked[0]["change_type"], "occluded")


if __name__ == "__main__":
    unittest.main()
