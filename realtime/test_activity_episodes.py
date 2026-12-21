"""CPU-only coverage of person episode formation on successive raw track revisions."""

import json
import unittest
from copy import deepcopy

from activity_episodes import ActivitySite, merge_activity_events


def human(left, top=100, width=40, height=120, confidence=0.8):
    return {"class_name": "person", "bbox_xyxy": [left, top, left + width, top + height], "confidence": confidence}


def event(tid, action, frames, box, xyz, *, sid="park", fallback=False, interaction=False):
    start, f, end = frames
    source = "camera_pose_fallback" if fallback else "depth_backprojection"
    path = f"/recording/{f}.png"
    view = {
        "frame": f,
        "timestamp": f / 10,
        "boxes": [box],
        "position": xyz,
        "position_source": source,
        "evidence_path": path,
    }
    meta = {
        "frame_start": start,
        "frame": f,
        "frame_end": end,
        "timestamp": start / 10,
        "timestamp_end": end / 10,
        "frame_count": end - start + 1,
        "person_track_id": tid,
        "position_source": source,
        "position": xyz,
        "activity_tag": action,
        "human_count": 1,
        "max_people_in_ep": 1,
        "max_conf": box["confidence"],
        "evidence_views": [view],
        "boxes": [box],
    }
    return {
        "event_id": f"{sid}:{start}:{tid}",
        "session_id": sid,
        "event_time_s": start / 10,
        "metadata": meta,
        "position_m": xyz,
        "summary_zh": action,
        "human_review": "pending",
        "evidence_paths": [path],
        "event_type": "human_object_interaction" if interaction else "human_activity",
    }


class ActivityEpisodes(unittest.TestCase):
    def test_walk_companions_deduplicate_evidence_and_keep_original_windows(self):
        a, b = human(140), human(205)
        windows = [event(3, "行走", (10, 20, 25), a, [0, 0, 0]), event(2, "步行", (17, 20, 28), b, [1, 0, 0])]
        before = deepcopy(windows)
        (result,) = merge_activity_events(windows)
        m = result["metadata"]
        self.assertEqual(result["event_id"], windows[0]["event_id"])
        self.assertEqual(m["episode_kind"], "walking")
        self.assertEqual(m["source_event_indices"], [1, 2])
        self.assertEqual(m["person_track_ids"], [3, 2])
        self.assertEqual(m["boxes"], [a, b])
        self.assertEqual(m["frame_count"], 19)
        self.assertEqual(len(m["evidence_views"]), 1)
        self.assertEqual((m["timestamp"], m["timestamp_end"]), (1.0, 2.8))
        self.assertEqual(m["human_count"], 2)
        self.assertEqual(result["evidence_paths"], ["/recording/20.png"])
        result["metadata"]["boxes"][0]["bbox_xyxy"][0] = 0
        self.assertEqual(windows, before)

    def test_revisions_and_neighbour_boxes_must_use_their_own_frame(self):
        first = event(1, "交谈", (10, 13, 20), human(90), [2, 1, 0])
        second = event(2, "握手", (11, 18, 24), human(190), [2, 2, 0])
        people = {13: [human(90), human(155), human(800)], 18: [human(120), human(190)]}
        (initial,) = merge_activity_events([first], people)
        self.assertEqual(initial["metadata"]["episode_kind"], "individual")
        (merged,) = merge_activity_events([first, second], people)
        self.assertEqual(merged["event_id"], initial["event_id"])
        self.assertEqual(merged["metadata"]["episode_kind"], "gathering")
        for view in merged["metadata"]["evidence_views"]:
            self.assertEqual(len(view["boxes"]), 2)
            self.assertTrue(all(p in people[view["frame"]] for p in view["boxes"]))
        self.assertEqual(merge_activity_events([first, second], people), [merged])

    def test_same_instant_or_camera_location_alone_is_not_evidence(self):
        a = event(1, "行走", (0, 3, 7), human(30), [0, 0, 0], fallback=True)
        b = event(2, "行走", (0, 4, 7), human(550), [0, 0, 0], fallback=True)
        self.assertEqual(len(merge_activity_events([a, b])), 2)
        for row in ([human(30), human(90), human(550)], [human(30), human(90), human(550), human(610)]):
            self.assertEqual(len(merge_activity_events([a, b], {i: row for i in range(8)})), 2)
        far = event(2, "行走", (0, 3, 7), human(550), [0, 0, 0], fallback=True)
        self.assertEqual(len(merge_activity_events([a, far], {3: [human(30), human(90), human(550)]})), 2)
        c = event(3, "行走", (0, 4, 7), human(30), [3, 0, 0])
        d = event(4, "行走", (0, 4, 7), human(80), [0, 0, 0])
        self.assertEqual(len(merge_activity_events([c, d])), 2)
        self.assertEqual(len(merge_activity_events([d, dict(c, session_id="elsewhere", position_m=[0, 0, 0])])), 2)

    def test_fallback_companions_must_match_the_other_window(self):
        first = event(1, "行走", (0, 3, 15), human(30), [0, 0, 0], fallback=True)
        people = {3: [human(30), human(80), human(170)]}
        for box, frame in ((human(170, height=290), 4), (human(170), 12)):
            other = event(2, "行走", (0, frame, 15), box, [0, 0, 0], fallback=True)
            self.assertEqual(len(merge_activity_events([first, other], people)), 2)
        companion = event(2, "行走", (0, 4, 15), human(165), [0, 0, 0], fallback=True)
        (merged,) = merge_activity_events([first, companion], people)
        self.assertEqual(merged["metadata"]["evidence_views"][0]["boxes"], [human(30), human(170)])

    def test_fallback_pan_requires_two_matching_pairs_in_their_own_frames(self):
        right = human(1076, 229, 50, 79)
        left = human(1016, 234, 33, 71)
        later_left = human(1142, 233, 51, 75)
        later_right = human(1225, 228, 44, 86)
        first = event(1, "行走", (0, 3, 6), right, [0, 0, 0], fallback=True)
        second = event(2, "行走", (1, 6, 8), later_left, [0, 0, 0], fallback=True)
        people = {3: [right, left], 6: [later_left, later_right]}
        (merged,) = merge_activity_events([first, second], people)
        self.assertEqual(merged["metadata"]["activity_tag"], "多人同行")
        self.assertEqual([v["boxes"] for v in merged["metadata"]["evidence_views"]], list(people.values()))
        for wrong in ([], [dict(later_right, confidence=0.42)], [human(1250, 228, 44, 86)]):
            other = {3: people[3], 6: [later_left, *wrong]}
            self.assertEqual(len(merge_activity_events([first, second], other)), 2)

    def test_fallback_track_switch_needs_an_isolated_pair(self):
        a = event(1, "站立", (0, 1, 7), human(500, 249, 27, 61), [0, 0, 0], fallback=True)
        b = event(2, "站立", (5, 5, 8), human(439, 268, 30, 64), [0, 0, 0], fallback=True)
        people = {
            1: [human(500, 249, 27, 61), human(532, 245, 23, 66)],
            5: [human(439, 268, 30, 64), human(470, 267, 26, 64)],
        }
        (merged,) = merge_activity_events([a, b], people)
        self.assertEqual(merged["metadata"]["evidence_views"][1]["boxes"], people[5])
        ambiguous = {1: people[1] + [human(565, 245, 23, 66)], 5: people[5]}
        self.assertEqual(len(merge_activity_events([a, b], ambiguous)), 2)
        # A second pair beyond the companion radius with identical spacing.
        other = [human(359, 268, 30, 64), human(390, 267, 26, 64)]
        c = event(3, "站立", (5, 5, 8), other[0], [0, 0, 0], fallback=True)
        both = people[1] + other
        self.assertEqual(len(merge_activity_events([a, c], {1: both, 5: both})), 2)

    def test_opposite_walkers_are_not_companions(self):
        a = event(1, "步行", (0, 2, 24), human(40), [0, 0, 0])
        b = event(2, "步行", (0, 2, 24), human(90), [1, 0, 0])
        for row, end in ((a, [2, 0, 0]), (b, [-1, 0, 0])):
            views = row["metadata"]["evidence_views"]
            views.append(dict(views[0], frame=23, timestamp=2.3, position=end))
        self.assertEqual(len(merge_activity_events([a, b])), 2)

    def test_same_person_different_actions_or_distant_revisit(self):
        variants = [
            event(9, "打电话", (1, 2, 6), human(0), [1, 0, 0], interaction=True),
            event(9, "看手机", (7, 9, 10), human(12), [1, 0, 0], interaction=True),
            event(9, "坐在长椅上", (11, 15, 19), human(25), [1, 0, 0]),
            event(9, "坐在长椅上", (300, 315, 330), human(25), [1, 0, 0]),
        ]
        result = merge_activity_events(variants)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]["metadata"]["activity_tag"], "使用手机")
        self.assertEqual(result[0]["event_type"], "human_object_interaction")

    def test_same_track_synonyms_preserve_boundaries_and_original_views(self):
        for labels, expected in [
            (["坐", "坐着", "坐姿"], "坐着"),
            (["骑行", "骑车", "骑三轮车"], "骑行"),
            (["推车", "推着垃圾车", "推车行走"], "推车"),
            (["行走", "玩手机", "步行"], "手持手机行走"),
        ]:
            with self.subTest(labels=labels):
                rows = [event(4, tag, (i, i + 1, i + 2), human(40), [1, 0, 0]) for i, tag in zip((1, 4, 7), labels)]
                before = deepcopy(rows)
                (merged,) = merge_activity_events(rows)
                self.assertEqual(merged["metadata"]["activity_tag"], expected)
                self.assertEqual(merged["metadata"]["evidence_frames"], [2, 5, 8])
                self.assertEqual(merged["metadata"]["source_event_ids"], [r["event_id"] for r in rows])
                self.assertEqual(rows, before)

    def test_riding_speed_gate_and_explicitly_different_vehicles(self):
        first = event(4, "骑行", (1, 2, 20), human(40), [1, 0, 0])
        later = event(4, "骑自行车", (21, 22, 24), human(110), [12, 0, 0])
        self.assertEqual(len(merge_activity_events([first, later])), 1)
        for replacement in [
            event(5, "骑行", (21, 22, 24), human(110), [12, 0, 0]),
            event(4, "骑行", (21, 22, 24), human(110), [18, 0, 0]),
            event(4, "行走", (21, 22, 24), human(110), [4, 0, 0]),
            event(4, "骑行", (40, 41, 45), human(110), [4, 0, 0]),
        ]:
            self.assertEqual(len(merge_activity_events([first, replacement])), 2)
        for tags in (("骑自行车", "骑行", "骑电动车"), ("推婴儿车", "推车", "推行李车")):
            rows = [event(4, tag, (i, i + 1, i + 2), human(40), [1, 0, 0]) for i, tag in zip((1, 4, 7), tags)]
            self.assertEqual(len(merge_activity_events(rows)), 2)
        first["metadata"]["linked_objects"] = [{"entity_id": "bike1"}]
        later["metadata"]["linked_objects"] = [{"entity_id": "bike2"}]
        self.assertEqual(len(merge_activity_events([first, later])), 2)

    def test_tentative_motion_does_not_split_or_replace_verified_evidence(self):
        left = event(9, "扫地", (1, 2, 5), human(40), [1, 0, 0], interaction=True)
        guess = event(9, "滑板", (6, 8, 12), human(40, confidence=0.97), [1, 0, 0], interaction=True)
        right = event(9, "扫地", (13, 14, 17), human(40), [1, 0, 0], interaction=True)
        (merged,) = merge_activity_events([left, guess, right])
        meta = merged["metadata"]
        self.assertEqual(meta["activity_tag"], "扫地")
        self.assertEqual(meta["evidence_frames"], [2, 8, 14])
        self.assertNotEqual(meta["frame"], 8)
        self.assertEqual(meta["unverified_source_event_ids"], [guess["event_id"]])
        self.assertEqual(meta["interaction_source_event_ids"], [left["event_id"], right["event_id"]])
        other = event(9, "挥手", (13, 14, 17), human(40), [1, 0, 0])
        self.assertEqual(len(merge_activity_events([left, guess, other])), 3)
        guess["metadata"]["linked_objects"] = [{"entity_id": "board1"}]
        self.assertEqual(len(merge_activity_events([left, guess, right])), 3)

    def test_contradictory_structured_vehicle_evidence_marks_ride_for_review(self):
        rows = [event(4, "骑行", (i, i + 1, i + 2), human(40), [1, 0, 0], interaction=True) for i in (1, 4, 7)]
        for row, target in zip(rows, ("电动工具车", "环", "bicycle")):
            row["metadata"]["evidence_views"][0]["vlm"] = {"interacts_with_object": True, "object_class": target}
        original = deepcopy(rows)
        (merged,) = merge_activity_events(rows)
        self.assertEqual(merged["event_type"], "human_activity")
        self.assertEqual(merged["metadata"]["activity_tag"], "骑行待核")
        self.assertEqual(merged["metadata"]["ride_review"]["vehicle_classes"], ["bicycle", "utility_cart"])
        self.assertEqual(merged["metadata"]["interaction_basis"], "none")
        self.assertEqual(merged["metadata"]["evidence_frames"], [2, 5, 8])
        self.assertEqual(merged["metadata"]["evidence_views"][-1]["vlm"]["object_class"], "bicycle")
        self.assertEqual(rows, original)
        rows[0]["metadata"]["evidence_views"][0]["vlm"]["interacts_with_object"] = False
        self.assertEqual(merge_activity_events(rows)[0]["metadata"]["activity_tag"], "骑行")
        rows[0]["metadata"]["vlm"] = {"interacts_with_object": True, "object_class": "自行车"}
        self.assertEqual(merge_activity_events(rows)[0]["metadata"]["activity_tag"], "骑行")

    def test_push_cart_and_walk_need_matching_interaction(self):
        walk = event(4, "行走", (1, 2, 4), human(40), [1, 0, 0])
        push = event(4, "推车", (5, 6, 8), human(40), [1, 0, 0], interaction=True)
        for target in ("book", None, "cart"):
            walk["metadata"]["vlm"] = {"interacts_with_object": True, "object_class": target}
            self.assertEqual(len(merge_activity_events([walk, push])), 1 if target == "cart" else 2)

    def test_phone_does_not_split_a_continuous_walk_on_update(self):
        rows = [
            event(8, "站立", (10, 32, 34), human(30), [1, 0, 0]),
            event(8, "行走", (35, 58, 59), human(40, confidence=0.94), [2, 1, 0]),
            event(8, "打电话", (60, 62, 66), human(50), [2.2, 1, 0], interaction=True),
        ]
        rows[-1]["metadata"]["evidence_views"][0]["vlm"] = {"activity_tag": "打电话"}
        original = deepcopy(rows)
        for length in (1, 2, 3):
            (merged,) = merge_activity_events(rows[:length])
            self.assertEqual(merged["event_id"], rows[0]["event_id"])
        m = merged["metadata"]
        self.assertEqual(m["activity_tag"], "手持手机行走")
        self.assertEqual(merged["event_type"], "human_object_interaction")
        self.assertEqual(m["source_event_indices"], [1, 2, 3])
        self.assertEqual(m["source_event_ids"], [row["event_id"] for row in rows])
        self.assertEqual(m["person_track_ids"], [8])
        self.assertEqual((m["frame_start"], m["frame"], m["frame_end"]), (10, 58, 66))
        self.assertEqual(m["evidence_frames"], [32, 58, 62])
        self.assertEqual(m["evidence_views"][-1]["vlm"]["activity_tag"], "打电话")
        self.assertEqual(rows, original)

    def test_phone_and_walking_require_continuous_track_in_either_order(self):
        photo = event(8, "自拍", (5, 7, 10), human(40), [2, 1, 0], interaction=True)
        photo["metadata"]["vlm"] = {"object_class": "手机"}
        walk = event(8, "行走", (11, 13, 14), human(50), [2.2, 1, 0])
        (merged,) = merge_activity_events([photo, walk])
        self.assertEqual(merged["metadata"]["activity_tag"], "手持手机行走")
        for other in (
            event(9, "行走", (11, 13, 14), human(50), [2.2, 1, 0]),
            event(8, "行走", (11, 13, 14), human(50), [15, 1, 0]),
            event(8, "行走", (30, 32, 34), human(50), [2.2, 1, 0]),
        ):
            self.assertEqual(len(merge_activity_events([photo, other])), 2)

    def test_phone_guess_only_joins_an_ongoing_covisible_gathering(self):
        phone = event(8, "打电话", (10, 18, 19), human(100), [1, 0, 0], interaction=True)
        peer = event(9, "交谈", (15, 23, 30), human(170), [2, 0, 0])
        same = event(8, "握手", (20, 23, 30), human(105), [1, 0, 0])
        passer = event(10, "行走", (14, 23, 25), human(35), [0.5, 0, 0])
        self.assertEqual(len(merge_activity_events([phone, same])), 2)
        self.assertEqual(len(merge_activity_events([phone, peer])), 2)
        crowd, walker = merge_activity_events([phone, peer, same, passer])
        self.assertEqual(crowd["metadata"]["source_event_indices"], [1, 2, 3])
        self.assertEqual(crowd["metadata"]["episode_kind"], "gathering")
        self.assertEqual(crowd["event_type"], "human_activity")
        self.assertEqual(walker["event_id"], passer["event_id"])
        wave = event(8, "挥手", (20, 21, 22), human(105), [1, 0, 0])
        later = event(8, "握手", (23, 23, 30), human(105), [1, 0, 0])
        interrupted = merge_activity_events([phone, peer, wave, later])
        self.assertEqual(len(interrupted), 3)
        self.assertEqual(interrupted[0]["metadata"]["source_event_indices"], [1])
        self.assertEqual(interrupted[1]["metadata"]["source_event_indices"], [2, 4])
        phone["metadata"]["linked_objects"] = [{"entity_id": "known"}]
        self.assertEqual(len(merge_activity_events([phone, peer, same])), 2)

    def test_custom_site_wrapped_figures_are_context_not_people(self):
        site = ActivitySite("雕塑施工区", (-5, -5, 5, 5), (0, 0))
        figure = event(10, "站立", (20, 23, 25), human(130), [0.1, 0.1, 0.35])
        people = {23: [human(130), human(30, 160, 24, 55), human(64, 161, 24, 55)]}
        a = event(11, "站立", (30, 32, 35), human(30), [3, 0, -0.2])
        b = event(12, "拿着工具", (31, 32, 45), human(90), [2, 0, -0.2], interaction=True)
        excluded = []
        self.assertEqual(merge_activity_events([figure], people, sites=[site], excluded=excluded), [])
        self.assertEqual(excluded[0]["reason"], "raised_sculpture")
        self.assertEqual(len(merge_activity_events([figure], people, sites=[])), 1)
        (result,) = merge_activity_events([figure, a, b], people, sites=[site])
        m = result["metadata"]
        self.assertEqual(m["activity_tag"], "雕塑施工区事件")
        self.assertEqual(m["source_event_indices"], [1, 2, 3])
        self.assertEqual(m["context_event_indices"], [1])
        self.assertEqual(m["person_track_ids"], [11, 12])
        self.assertEqual(m["max_people_in_ep"], 2)
        self.assertEqual(m["frame"], 32)
        self.assertEqual(result["position_m"], a["position_m"])
        self.assertEqual(m["evidence_views"][0]["boxes"], people[23][1:])
        self.assertNotIn(human(130), m["boxes"])
        json.dumps(result, allow_nan=False)

    def test_passing_a_site_is_not_a_construction_event(self):
        rows = [event(t, "步行", (1, 2, 3), human(t * 70), [6 + t, -37, 0]) for t in range(2)]
        (result,) = merge_activity_events(rows)
        self.assertEqual(result["metadata"]["episode_kind"], "walking")

    def test_scooter_overlap_suppresses_only_the_embedded_weak_box(self):
        bikes = {
            5: [
                {"class_name": "motorcycle", "bbox": [39, 92, 83, 223], "score": 0.83},
                {"class_name": "bicycle", "bbox_xyxy": [98, 90, 155, 218], "confidence": 0.7},
            ]
        }
        false = event(1, "骑车", (2, 5, 8), human(40, confidence=0.71), [2, 2, 0])
        rider = event(2, "骑车", (2, 5, 8), human(100, top=23, confidence=0.71), [2, 3, 0])
        excluded = []
        (only,) = merge_activity_events([false, rider], vehicles=bikes, excluded=excluded)
        self.assertEqual(only["event_id"], rider["event_id"])
        self.assertEqual(
            excluded, [{"event_id": false["event_id"], "source_event_index": 1, "reason": "parked_two_wheeler"}]
        )

    def test_unrelated_events_pass_through(self):
        item = {"event_type": "dynamic_object_motion", "event_id": "bus"}
        legacy = {"event_type": "human_activity", "metadata": {"evidence_views": [{"frame": 5, "boxes": []}]}}
        self.assertEqual(merge_activity_events([legacy, item]), [legacy, item])
        self.assertEqual(merge_activity_events([]), [])

    def test_merged_record_uses_peak_provenance_and_preserves_interactions(self):
        first = event(1, "站立", (10, 12, 20), human(10, confidence=0.7), [3, 4, 0])
        first["metadata"].update(nearby_objects=[{"entity_id": "first"}], vlm={"activity_tag": "站立"})
        last = event(1, "看手机", (21, 25, 31), human(80), [4, 4, 0], interaction=True)
        last["metadata"].update(nearby_objects=[{"entity_id": "peak"}], linked_objects=[{"entity_id": "phone"}])
        last["related_entity_ids"] = ["phone"]
        (result,) = merge_activity_events([first, last])
        self.assertEqual(result["metadata"]["nearby_objects"], last["metadata"]["nearby_objects"])
        self.assertEqual(result["metadata"]["linked_objects"], last["metadata"]["linked_objects"])
        self.assertEqual(result["related_entity_ids"], ["phone"])
        self.assertNotIn("vlm", result["metadata"])
        self.assertEqual(merge_activity_events([result]), [result])


if __name__ == "__main__":
    unittest.main()
