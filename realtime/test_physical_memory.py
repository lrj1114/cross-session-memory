import unittest
from types import SimpleNamespace

import numpy as np

from physical_memory import (
    contested_slot,
    describe_layout,
    reserve_arrays,
    resolve_layouts,
)


def track(i, x, y=0):
    box = [i * 20, 0, i * 20 + 10, 24]
    return SimpleNamespace(
        track_id=i,
        center=np.array([x, y, 0.0]),
        best_frame=i,
        best_box=box,
        observations=[{"frame_idx": f, "box": box} for f in (i, i + 1)],
    )


class PhysicalObjects(unittest.TestCase):
    def setUp(self):
        self.layout = {
            "class_name": "temporary_sign",
            "subtype": "parking_a_frame",
            "layout": "line",
            "track_ids": [1, 2, 3],
            "reference_frames": [2, 3],
            "previous_groups": [],
        }
        self.tracks = [track(1, 1), track(2, 2.1), track(3, 3.2)]
        self.matches = dict(zip("abc", self.tracks))

    def test_reordered_shifted_signs_reserve_distinct_old_ids(self):
        updater = SimpleNamespace(
            groups={"g": list("cab")},
            entities={
                "g": {"class_name": "temporary_sign"},
                **{k: {"pos": np.array([x, 0, 0.0])} for x, k in enumerate("abc")},
            },
        )
        linked = reserve_arrays(updater, self.tracks[::-1], [self.layout])
        self.assertEqual([linked[i][0] for i in (1, 2, 3)], list("abc"))
        self.assertEqual(self.tracks[0].center[0], 1)
        updater.entities["a"]["subtype"] = "reflective_post"
        self.assertEqual(reserve_arrays(updater, self.tracks, [self.layout]), {})

    def test_join_old_fragmented_groups_without_duplicating_points(self):
        historical = {"one": list("ax"), "two": list("bcyz")}
        parents, layouts = resolve_layouts(historical, [self.layout], self.matches)
        (gid,) = layouts
        self.assertEqual(layouts[gid]["previous_groups"], ["one", "two"])
        self.assertEqual(parents[gid], list("abc"))
        self.assertEqual(set(parents["two"]), set("yz"))
        self.assertNotIn("one", parents)
        self.assertEqual(historical["one"], list("ax"))

    def test_ambiguous_departure_is_held_without_linking(self):
        old = {"class_name": "traffic_cone", "pos": [0, 0, 0]}
        new = track(7, 1.1)
        new.cls = "temporary_sign"
        new.subtype = "reflective_post"
        self.assertEqual(contested_slot(old, [new])["track_id"], 7)
        new.subtype = "parking_a_frame"
        self.assertIsNone(contested_slot(old, [new]))
        new.subtype = "striped_cone"
        new.cls = "traffic_cone"
        new.center[0] = 2.1
        self.assertIsNone(contested_slot(old, [new]))

    def test_one_group_per_member(self):
        with self.assertRaises(ValueError):
            resolve_layouts({}, [self.layout, self.layout], self.matches)

    def test_partial_witnesses_preserve_individual_positions_and_ids(self):
        info = {}
        describe_layout(info, self.matches, self.layout)
        self.assertEqual(info["gaps_m"], [1.1, 1.1])
        self.assertEqual(
            [[b["member_number"] for b in v["boxes"]] for v in info["references"]],
            [[1, 2], [2, 3]],
        )
        self.assertEqual(info["members"][2]["position_m"], [3.2, 0.0, 0.0])
        self.assertEqual(info["overview_box"], [20, 0, 50, 24])


if __name__ == "__main__":
    unittest.main()
