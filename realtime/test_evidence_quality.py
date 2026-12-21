"""Representative selection must keep an auditable same-frame crop."""

import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

import evidence_quality as quality


def view(frame, box=(10, 10, 110, 110), score=.8, **fields):
    return dict(frame_idx=frame, box=list(box), conf=score, quality=score, **fields)


def track(label, *observations, **fields):
    first = observations[0]
    return dict(
        class_name=label,
        observations=list(observations),
        best_frame=first["frame_idx"],
        best_box=first["box"],
        best_score=first["quality"],
        **fields,
    )


class EvidenceQualityTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dataset = Path(tmp.name)
        (self.dataset / "rgb").mkdir()
        self.dataset.joinpath("camera_info.json").write_text(json.dumps({
            "intrinsics": [[500, 0, 100], [0, 500, 100], [0, 0, 1]],
        }))
        y, x = np.indices((180, 200))
        self.sharp = ((x // 8 + y // 8) % 2 * 115 + 65).astype(np.uint8)

    def write(self, frame, image):
        path = self.dataset / "rgb" / f"{frame:06d}.png"
        self.assertTrue(cv2.imwrite(str(path), image))
        return path

    def test_blur_loses_to_clear_observation_and_cross_window_can_recover(self):
        self.write(1, cv2.GaussianBlur(self.sharp, (19, 19), 5))
        self.write(2, self.sharp)
        self.write(3, self.sharp)
        earlier = track("bench", view(1, score=.98))
        kept, pending = quality.refine_evidence([earlier], dataset=self.dataset)
        self.assertFalse(kept)
        self.assertEqual(pending[0]["evidence_quality"]["decision"], "defer")
        merged = pending[0]
        chosen = view(2, (25, 16, 153, 102), score=.72)
        merged["observations"].extend([chosen, view(3, score=1., truncated=True)])
        snapshot = copy.deepcopy(merged)
        kept, pending = quality.refine_evidence([merged], dataset=self.dataset)
        self.assertFalse(pending)
        self.assertEqual(merged, snapshot)
        row, = kept
        self.assertEqual(row["best_frame"], 2)
        self.assertEqual(row["best_box"], chosen["box"])
        self.assertEqual(row["best_score"], chosen["quality"])
        self.assertFalse(row["best_truncated"])
        self.assertEqual(row["evidence_quality"]["previous_frame"], 1)
        json.dumps(row)

    def test_small_sign_needs_print_contrast_and_an_unsaturated_face(self):
        box = (0, 0, 72, 72)
        bright = self.sharp.copy()
        bright[:40] = 255
        self.write(1, bright)
        self.write(2, self.sharp // 10 + 25)
        self.write(3, self.sharp)
        tiny = track("sign", view(3, (0, 0, 30, 34)))
        washed = track("sign", view(1, box))
        dark = track("sign", view(2, box))
        board = track("temporary_sign", view(1, box, score=.9), view(3, box, score=.8))
        kept, pending = quality.refine_evidence([tiny, washed, dark, board], dataset=self.dataset)
        self.assertEqual([t["best_frame"] for t in kept], [3])
        self.assertEqual(
            [t["evidence_quality"]["reason"] for t in pending],
            ["insufficient_sign_resolution", "washed_out_sign", "low_contrast_sign"],
        )

    def test_grille_and_small_facade_are_not_whole_buildings(self):
        # Same outline at different depths. A full-scale structure must survive.
        box = (0, 0, 190, 60)
        self.write(1, self.sharp)
        self.write(2, self.sharp)
        self.write(3, self.sharp)
        slats = np.full_like(self.sharp, 40)
        slats[::5] = 72
        self.write(4, slats)
        small = track("building", *(view(f, box, depth_m=6.) for f in (1, 2, 3)))
        large = track("building", *(view(f, box, depth_m=42.) for f in (1, 2, 3)))
        grille = track("railing", view(4, box))
        kept, pending = quality.refine_evidence([small, large, grille], dataset=self.dataset)
        self.assertEqual([t["class_name"] for t in kept], ["building"])
        self.assertEqual(kept[0]["observations"], large["observations"])
        self.assertEqual([t["evidence_quality"]["reason"] for t in pending],
                         ["small_facade_component", "vent_grille"])

    def test_dedicated_selectors_never_lose_corrected_crops(self):
        cone = track("traffic_cone", view(1), view(2, score=1.), cone_instance={"rank": 3})
        board = track("temporary_sign", view(3), view(4, score=1.), subtype="parking_a_frame")
        board["best_box"] = [23, 29, 86, 170]
        kept, pending = quality.refine_evidence([cone, board], dataset=self.dataset)
        self.assertFalse(pending)
        self.assertEqual([t["best_frame"] for t in kept], [1, 3])
        self.assertEqual(kept[1]["best_box"], board["best_box"])

    def test_sign_on_same_post_at_another_height_is_not_a_rescue_view(self):
        lower = view(1, (0, 0, 21, 37), position_m=[3., 1., .7])
        upper = view(2, (0, 0, 72, 98), score=.43, position_m=[3., 1., 2.])
        row = track("sign", lower, upper, position_m=[3., 1., .75])
        self.write(2, self.sharp)
        kept, pending = quality.refine_evidence([row], dataset=self.dataset)
        self.assertFalse(kept)
        self.assertEqual(pending[0]["best_frame"], 1)
        self.assertEqual(pending[0]["observations"], row["observations"])

    def test_rejected_views_cannot_be_reintroduced_by_reranking(self):
        row = track("car", view(1, score=.9, partial_or_wide=True),
                    view(2, score=1., review_action="part"), view(3, score=.8),
                    view(4, score=.6, review_action="accept"))
        rejected = track("tree", view(5, review_action="hold"))
        kept, pending = quality.refine_evidence([row, rejected])
        self.assertEqual(kept[0]["best_frame"], 4)
        self.assertEqual(pending[0]["evidence_quality"]["reason"], "no_usable_view")
        self.assertEqual(quality.refine_evidence([row], dataset=self.dataset)[0][0]["best_frame"], 4)

    def test_review_cache_and_two_candidate_decode_limit(self):
        for idx in range(8):
            self.write(idx, self.sharp)
        row = track("sign", *(view(f) for f in range(8)))
        with patch.object(quality, "load_color", wraps=quality.load_color) as decoder:
            first, _ = quality.refine_evidence([row], dataset=self.dataset)
            again, _ = quality.refine_evidence(first, dataset=self.dataset)
            frame = again[0]["best_frame"]
            image = quality.read_image(self.dataset / "rgb" / f"{frame:06d}.png")
            np.testing.assert_array_equal(image[..., 0], self.sharp)
            self.assertEqual(decoder.call_count, 2)


if __name__ == "__main__":
    unittest.main()
