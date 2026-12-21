"""Regression tests for evidence-first streaming. No map or trained model needed."""

import unittest
from types import SimpleNamespace

import numpy as np

from physical_instances import (
    _appearance_reason,
    _panel_conflict,
    confirm_layouts,
    match_views,
    ready_members,
    reconcile_fragments,
)


def proposal(i, label="sign", box=(20, 20, 80, 80), x=0.0, frames=range(6)):
    observations = [
        dict(
            frame_idx=f,
            box=box,
            position_m=[x, 0, 5],
            class_name=label,
            conf=0.8,
            quality=0.9,
            source="test",
            depth_m=5.0,
        )
        for f in frames
    ]
    return dict(
        track_id=i,
        class_name=label,
        position_m=[x, 0, 5],
        frames=list(frames),
        observations=observations,
        num_obs=len(frames),
        best_box=box,
        best_frame=frames[0],
        best_truncated=False,
    )


class PhysicalInstanceTest(unittest.TestCase):
    def test_shared_object_across_class_boundary(self):
        rows, audit = reconcile_fragments(
            [
                proposal(20),
                proposal(33, "temporary_sign", x=0.45, frames=range(1, 7)),
                proposal(51, "temporary_sign", x=0.75, frames=range(2, 8)),
            ],
            {},
            None,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(len(audit), 2)
        self.assertEqual(rows[0]["merged_track_ids"], [20, 33, 51])
        self.assertEqual(rows[0]["num_obs"], 8)

    def test_simultaneous_neighbours_cannot_merge_through_wide_box(self):
        a = proposal(1, box=(10, 20, 40, 80))
        b = proposal(2, box=(60, 20, 90, 80), x=0.2)
        wide = proposal(3, box=(10, 20, 90, 80), x=0.1)
        self.assertIsNone(match_views(a, b, {}, None))
        for order in ([a, b, wide], [wide, b, a]):
            rows, _ = reconcile_fragments(order, {}, None)
            self.assertEqual(len(rows), 2)
            self.assertFalse(
                any({1, 2} <= set(r.get("merged_track_ids", [])) for r in rows)
            )

    def test_disjoint_bench_observations_require_both_projections(self):
        poses = {f: np.eye(4) for f in range(12)}
        k = np.array([[100, 0, 50], [0, 100, 50], [0, 0, 1]])
        a = proposal(1, "bench")
        b = proposal(2, "bench", x=0.45, frames=range(6, 12))
        self.assertIsNone(match_views(a, b, {}, k))
        self.assertEqual(match_views(a, b, poses, k), "reciprocal_centres")
        b["row_instance"] = True
        self.assertIsNone(match_views(a, b, poses, k))

    def test_whole_grate_is_not_displaced_by_its_part(self):
        whole = proposal(8, "drain_grate")
        part = proposal(7, "drain_grate", box=(22, 20, 40, 78), x=0.6)
        rows, _ = reconcile_fragments([part, whole], {}, None)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["position_m"], whole["position_m"])
        self.assertEqual(rows[0]["track_id"], 8)
        self.assertEqual(rows[0]["part_track_ids"], [7])
        self.assertEqual(rows[0]["best_box"], whole["best_box"])

    def test_hold_connected_chain_while_last_member_still_visible(self):
        waiting = [
            SimpleNamespace(
                track_id=i,
                cls="traffic_cone",
                center=(i * 3, 0),
                last_frame=0 if i < 3 else 80,
            )
            for i in range(4)
        ]
        waiting.append(
            SimpleNamespace(track_id=4, cls="bench", center=(9, 0), last_frame=1)
        )
        self.assertEqual(ready_members(waiting, 90, None, 25, 8), {4})
        self.assertEqual(ready_members(waiting, 140, None, 25, 8), set(range(5)))

    def test_group_requires_complete_current_collinear_observations(self):
        rows = [proposal(i, "traffic_cone", x=i * 2) for i in range(3)]
        layout = dict(track_ids=[0, 1, 2], layout="line")
        self.assertEqual(len(confirm_layouts(rows, [layout, layout])), 1)
        self.assertFalse(confirm_layouts(rows[:2], [layout]))
        self.assertFalse(confirm_layouts(rows, [dict(layout, track_ids=[0, 1])]))
        self.assertFalse(confirm_layouts(rows, [dict(layout, track_ids=[0, 0, 2])]))
        rows[1]["position_m"][1] = 2.0
        self.assertFalse(confirm_layouts(rows, [layout]))

    def test_face_and_oblique_view_compete_but_two_visible_signs_do_not(self):
        a = proposal(1, "temporary_sign", box=(20, 20, 80, 80))
        b = proposal(2, "temporary_sign", box=(30, 20, 50, 80), x=0.2)
        p, q = a["position_m"], b["position_m"]
        self.assertTrue(_panel_conflict(a, b, p, q, False))
        for o in b["observations"][:2]:
            o["box"] = (100, 20, 140, 80)
        self.assertFalse(_panel_conflict(a, b, p, q, True))

    def test_semantic_rivals_override_detection(self):
        box = np.zeros((120, 80, 3), np.uint8)
        scores = dict(strip=0.37, sign=0.31, glass=0.30, temporary_sign=0.30)
        self.assertTrue(_appearance_reason(proposal(1), scores, box))
        self.assertTrue(
            _appearance_reason(
                proposal(1, "fire_cabinet"), dict(fire_cabinet=0.29, wall=0.33), box
            )
        )
        self.assertTrue(
            _appearance_reason(proposal(2, "railing"), dict(letter=0.5), box)
        )


if __name__ == "__main__":
    unittest.main()
