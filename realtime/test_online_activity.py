"""CPU-only online activity tests. The injected reviewer never contacts a model."""

import json
import threading
import unittest
from unittest.mock import Mock

import numpy as np
from online_activity import OnlineActivityWorker


def person(x=80, confidence=0.84, **fields):
    return dict(class_name="person", bbox_xyxy=[x, 30, x + 50, 155], confidence=confidence, **fields)


def review(_image, _prompt):
    return {
        "has_person": True,
        "interacts_with_object": True,
        "object_class": "bag",
        "activity_tag": "提袋行走",
        "summary_zh": "一人提着黑色袋子行走。",
    }


class OnlineActivity(unittest.TestCase):
    def test_single_view_unloading_claim_goes_to_sequence_review(self):
        self.worker(review=lambda *_: {"has_person": True, "activity_tag": "卸货",
                                       "summary_zh": "人从货车搬下纸箱"})
        for i in range(10):
            self.submit(i, person())
        self.assertEqual(self.w.flush(), [])
        self.assertEqual(len(self.w.transfer_candidates), 1)
        self.assertEqual(self.w.transfer_candidates[0]["frame"], 0)
        self.assertFalse(self.events)

    def setUp(self):
        self.rgb = np.zeros((180, 320, 3), dtype=np.uint8)
        self.depth = np.full((180, 320), 2.0, dtype=float)
        self.camera = np.array([[100, 0, 160], [0, 100, 90], [0, 0, 1]], dtype=float)
        self.events = []

    def worker(self, callback=None, **options):
        options.setdefault("review", review)
        self.w = OnlineActivityWorker("session", ".", self.camera, callback or self.events.append, **options)
        self.addCleanup(self.w.flush)

    def submit(self, idx, *people, ts=None):
        self.w.submit(idx, idx / 10 if ts is None else ts, self.rgb, self.depth, np.eye(4), people)

    def test_publishes_before_flush_and_updates_the_same_id_with_exact_evidence(self):
        received = threading.Event()

        def emit(event):
            self.events.append(event)
            received.set()

        self.worker(emit)
        for i in range(25):
            self.submit(i, person(80 + i, 0.9 if i == 7 else 0.8))
        self.assertEqual(self.w.stats["submitted"], 0)
        self.submit(25, person(105))
        self.assertTrue(received.wait(3))
        for i in range(26, 42):
            self.submit(i, person(80 + i, 0.97 if i == 35 else 0.8))
        final = self.w.flush()
        self.assertEqual(self.w.flush(), final)
        self.assertEqual(len(final), 1)
        self.assertEqual(len(self.events), 2)
        earlier, updated = self.events
        self.assertEqual(earlier["event_id"], updated["event_id"])
        self.assertEqual(earlier["metadata"]["evidence_frames"], [7])
        self.assertEqual(earlier["metadata"]["frame_end"], 24)
        self.assertEqual(updated["event_type"], "human_object_interaction")
        self.assertEqual(updated["session_id"], "session")
        self.assertEqual(updated["position_m"], [-0.4, 0.05, 2.0])
        meta = updated["metadata"]
        self.assertEqual((meta["frame_start"], meta["frame_end"], meta["frame_count"]), (0, 41, 42))
        self.assertEqual(meta["frame"], 35)
        self.assertEqual(meta["boxes"], [person(115, 0.97)])
        self.assertEqual(meta["evidence_frames"], [7, 35])
        for view, path in zip(meta["evidence_views"], updated["evidence_paths"], strict=True):
            self.assertTrue(path.endswith(f"/{view['frame']:06d}.png"))
            self.assertEqual(view["boxes"][0]["bbox_xyxy"][0], 80 + view["frame"])
        json.dumps(final, allow_nan=False)

    def test_separate_simultaneous_people_and_replacements(self):
        self.worker()
        for i in range(10):
            self.submit(i, person(40, track_id=1), person(200, track_id=2))
        for i in range(10, 15):
            self.submit(i, person(40, track_id=3), person(200, track_id=2))
        for i in range(15, 30):
            self.submit(i)
        for i in range(30, 35):
            self.submit(i, person(200, track_id=2))
        events = self.w.flush()
        self.assertEqual(len({e["event_id"] for e in events}), 4)
        self.assertEqual(sorted(e["metadata"]["frame_count"] for e in events), [5, 5, 10, 15])

    def test_camera_rotation_preserves_track_but_does_not_move_evidence_boxes(self):
        self.worker(interval_s=1)
        angle = np.arctan(-55 / 100) - np.arctan(40 / 100)
        c, s = np.cos(angle), np.sin(angle)
        pose = np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]])
        for i in range(10):
            self.submit(i, person(80))
        for i in range(10, 20):
            self.w.submit(i, i / 10, self.rgb, self.depth, pose, [person(175, 0.95)])
        (event,) = self.w.flush()
        meta = event["metadata"]
        self.assertEqual(meta["frame_count"], 20)
        self.assertEqual(meta["frame"], 10)
        self.assertEqual(meta["boxes"], [person(175, 0.95)])
        self.assertEqual([v["boxes"] for v in meta["evidence_views"]], [[person(80)], [person(175, 0.95)]])

    def test_synonyms_missing_object_or_summary_retain_original_reviews(self):
        reviews = [
            {"has_person": True, "activity_tag": "手提黑色袋子", "interacts_with_object": True},
            {"has_person": True, "activity_tag": "拎袋步行"},
            {
                "has_person": True,
                "activity_tag": "步行经过",
                "interacts_with_object": True,
                "object_class": "bag",
                "summary_zh": "一人提袋步行。",
            },
            review(None, None),
        ]
        self.worker(interval_s=1, review=Mock(side_effect=reviews))
        for i in range(40):
            self.submit(i, person(confidence=0.96 if i == 34 else 0.8))
        (final,) = self.w.flush()
        self.assertEqual(self.events[0]["summary_zh"], "手提黑色袋子")
        self.assertEqual(len({e["event_id"] for e in self.events}), 1)
        self.assertEqual(final["metadata"]["evidence_frames"], [0, 10, 20, 34])
        self.assertEqual([v["vlm"] for v in final["metadata"]["evidence_views"]], reviews)
        self.assertEqual(final["event_type"], "human_object_interaction")
        self.assertEqual(final["metadata"]["vlm"]["object_class"], "bag")

    def test_same_object_different_actions_stay_separate(self):
        reviews = [
            {**review(None, None), "activity_tag": tag, "summary_zh": None}
            for tag in ("提袋行走", "放下袋子", "拾起袋子", "提袋站立")
        ]
        self.worker(interval_s=1, review=Mock(side_effect=reviews))
        for i in range(40):
            self.submit(i, person())
        self.assertEqual([e["summary_zh"] for e in self.w.flush()], [r["activity_tag"] for r in reviews])

    def test_model_echo_and_inconclusive_labels(self):
        reviews = [
            {"has_person": True, "activity_tag": "路过", "summary_zh": "仅描述可见的动作和接触证据"},
            {"has_person": True, "activity_tag": "步行经过"},
            {"has_person": True, "activity_tag": "无法判断"},
            {"has_person": True, "activity_tag": "简洁中文动作"},
            {"has_person": False, "activity_tag": "步行"},
            {"has_person": True, "activity_tag": "走路"},
        ]
        self.worker(interval_s=1, max_pending=6, review=Mock(side_effect=reviews))
        for i in range(60):
            self.submit(i, person())
        first, last = self.w.flush()
        self.assertEqual(first["summary_zh"], "路过")
        self.assertEqual(first["metadata"]["frame_count"], 20)
        self.assertEqual(last["metadata"]["frame_start"], 50)
        self.assertEqual(self.w.stats["rejected"], 3)

    def test_no_merge_across_nonoverlapping_boxes_or_change_of_action(self):
        standing = {
            "has_person": True,
            "interacts_with_object": False,
            "activity_tag": "站立",
            "summary_zh": "一人站立。",
        }
        self.worker(interval_s=1, review=Mock(side_effect=[review(None, None), standing, standing]))
        for i in range(20):
            self.submit(i, person())
        for i in range(20, 25):
            self.submit(i, person(220))
        events = self.w.flush()
        self.assertEqual(
            [e["event_type"] for e in events],
            ["human_object_interaction", "human_activity", "human_activity"],
        )

    def test_disabled_or_inconclusive_review_never_invents_actions(self):
        model = Mock(side_effect=[TimeoutError("timeout"), {}, {"has_person": False}])
        self.worker(enable_vlm=False, review=model)
        for i in range(40):
            self.submit(i, person())
        self.assertEqual(self.w.flush(), [])
        model.assert_not_called()
        self.worker(interval_s=1, review=model)
        for i in range(30):
            self.submit(i, person())
        self.assertEqual(self.w.flush(), [])
        self.assertEqual(self.w.stats["failed"], 1)
        self.assertEqual(self.w.stats["rejected"], 2)
        self.assertFalse(self.events)

    def test_slow_model_does_not_block_producer_or_see_reused_buffers(self):
        entered = threading.Event()
        resume = threading.Event()
        pixels = []

        def blocked(image, prompt):
            entered.set()
            if not resume.wait(4):
                raise TimeoutError("Producer blocked")
            pixels.append(image.getpixel((0, 0)))
            return review(image, prompt)

        self.worker(interval_s=1, max_pending=1, review=blocked)
        self.addCleanup(resume.set)
        for i in range(11):
            self.submit(i, person())
        self.assertTrue(entered.wait(3))
        self.rgb.fill(200)
        for i in range(11, 31):
            self.submit(i, person())
        self.assertEqual(self.w.stats["dropped"], 1)
        self.assertEqual(self.w.stats["pending"], 1)
        self.assertEqual(
            self.w.stats["recent_drops"],
            [{"person_track_id": 1, "frame_start": 20, "frame_end": 29, "frame_count": 10, "submit_frame": 30}],
        )
        resume.set()
        self.w.flush()
        self.assertEqual(pixels, [(0, 0, 0), (0, 0, 0)])
        self.assertEqual(self.w.stats["failed"], 0)

    def test_burst_of_closing_tracks_is_bounded_and_survives_a_busy_reviewer(self):
        entered, resume = threading.Event(), threading.Event()

        def blocked(image, prompt):
            entered.set()
            if not resume.wait(4):
                raise TimeoutError("Producer blocked")
            return review(image, prompt)

        self.worker(interval_s=1, review=blocked)
        self.addCleanup(resume.set)
        for i in range(11):
            self.submit(i, person())
        self.assertTrue(entered.wait(3))
        # Four successive windows each close three tracks at once.
        for i in range(11, 52):
            self.submit(i, person(20), person(120), person(220))
        self.submit(60)
        self.assertEqual(self.w.stats["pending"], 12)
        self.assertEqual(self.w.stats["peak_pending_sampled"], 12)
        self.assertEqual(self.w.stats["queue_capacity"], 12)
        self.assertEqual(self.w.stats["dropped"], 0)
        resume.set()
        self.w.flush()
        self.assertEqual(self.w.stats["updates"], 13)
        self.assertEqual(self.w.stats["pending"], 0)

    def test_rejects_unbounded_queue(self):
        for size in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                OnlineActivityWorker("session", ".", self.camera, max_pending=size)

    def test_bad_poses_backfill_and_false_single_detections(self):
        self.worker()
        for i in range(4):
            self.w.submit(i, i / 10, self.rgb, self.depth, None, [person()])
        self.submit(5, person())
        self.submit(4, person())
        self.submit(5, person())
        self.submit(12, person(confidence=0.1))
        self.assertEqual(self.w.flush(), [])
        self.assertEqual(self.w.stats["vlm_calls"], 0)

    def test_two_detections_or_very_short_burst_do_not_trigger_review(self):
        self.worker()
        self.submit(0, person())
        self.submit(1, person())
        for i in range(3):
            self.submit(i + 2, person(), ts=1 + 0.03 * i)
        self.assertEqual(self.w.flush(), [])
        self.assertEqual(self.w.stats["vlm_calls"], 0)

    def test_callback_error_reaches_owner(self):
        worker = OnlineActivityWorker(
            "session", ".", self.camera, Mock(side_effect=ValueError("write failed")), review=review
        )
        for i in range(3):
            worker.submit(i, i / 10, self.rgb, self.depth, np.eye(4), [person()])
        with self.assertRaises(RuntimeError) as e:
            worker.flush()
        self.assertIsInstance(e.exception.__cause__, ValueError)


if __name__ == "__main__":
    unittest.main()
