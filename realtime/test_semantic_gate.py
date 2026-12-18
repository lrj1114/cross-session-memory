"""Regression of the semantic gate without needing to load CLIP."""

import unittest

from semantic_gate import PROMPTS, decide_patch


class Proposals(unittest.TestCase):
    def decision(self, cls, scores, w=60, h=54):
        values = dict.fromkeys(PROMPTS, 0.17)
        values.update(scores)
        return decide_patch(cls, [0, 0, w, h], values)

    def test_part_whole(self):
        plate = {"plate": 0.34, "car": 0.23}
        self.assertEqual(self.decision("car", plate, 100, 35)["part_of_class"], "car")
        self.assertEqual(self.decision("car", plate, 500, 240)["action"], "accept")
        self.assertEqual(self.decision("trash_can", {"letter": 0.31})["part_of_class"], "sign")
        self.assertEqual(self.decision("sign", {"strip": 0.31})["part_of_class"], "door")

    def test_negative_evidence(self):
        self.assertEqual(self.decision("bicycle", {"human": 0.31})["action"], "hold")
        self.assertEqual(self.decision("lamp_post", {"ground": 0.31})["action"], "hold")
        self.assertEqual(self.decision("sign", {"sign": 0.27, "letter": 0.28})["action"], "accept")
        self.assertEqual(self.decision("drain_grate", {"letter": 0.28})["action"], "accept")

    def test_window_visit_requires_repeated_overlap_and_clean_revisit(self):
        from semantic_gate import separate_window_visits

        def obs(i):
            return {
                "frame_idx": i,
                "box": [5, 5, 14, 15],
                "source": "test",
                "class_name": "sign",
                "conf": 0.9,
                "quality": 0.8,
            }

        vehicle = {
            "class_name": "car",
            "observations": [{"frame_idx": i, "box": [0, 0, 40, 40]} for i in range(3)],
        }
        sign = {
            "track_id": 19,
            "class_name": "sign",
            "observations": [obs(i) for i in [0, 1, 2, *range(80, 88)]],
        }
        rows, removed = separate_window_visits([sign, vehicle])
        self.assertEqual(rows[0]["frames"], list(range(80, 88)))
        self.assertEqual([o["frame_idx"] for o in removed[0]["observations"]], [0, 1, 2])
        self.assertEqual(len(sign["observations"]), 11)
        for subset in [sign["observations"][:-1], sign["observations"][1:]]:
            other = dict(sign, observations=subset)
            self.assertEqual(separate_window_visits([other, vehicle]), ([other, vehicle], []))
