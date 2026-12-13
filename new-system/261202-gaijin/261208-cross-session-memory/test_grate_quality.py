"""Regression checks for the drain cover review gate without a live model."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image, ImageDraw

from grate_quality import BRIGHT_FRACTION, assess_grate


BOX = [554, 378, 606, 426]
FRAME_IDS = (20, 100)
DAM_SENTINEL = "Old DAM hallucination about concentric galvanized rings"


class Recording:
    width = 1280
    height = 720
    session_id = "20260813_152548"

    def __init__(self, root):
        self.root = root
        self.origins = np.zeros((101, 3))
        self.origins[FRAME_IDS[1], 0] = 2.0
        self.draw_frames(fully_bright=True)

    def draw_frames(self, *, fully_bright):
        for frame in FRAME_IDS:
            image = Image.new("RGB", (self.width, self.height), (60, 62, 66))
            draw = ImageDraw.Draw(image)
            # A light target makes this fixture exercise the paint signal as well.
            accent = BOX if fully_bright else [BOX[0], BOX[1], BOX[0] + 6, BOX[3]]
            draw.rectangle(accent, fill=(247, 247, 247))
            # Colored context just outside the box is absent from the tight crop.
            draw.rectangle([485, 364, 547, 430], fill=(0, 216, 20))
            draw.rectangle([612, 371, 656, 432], fill=(10, 30, 230))
            image.save(self.rgb(frame))

    def rgb(self, frame):
        return self.root / f"{frame:06d}.png"

    def project(self, position):
        return (
            np.full(101, 580.0),
            np.full(101, 402.0),
            np.full(101, 3.6),
        )


def model_result(surface_a, surface_b, *, frames=FRAME_IDS, same_location=True):
    descriptions = {
        "physical_cover": "A bounded cover set into the pavement, with visible raised metal slots.",
        "painted_marking": "A flat white digit 0 inside a painted parking number.",
        "unclear": "Surface obscured by glare.",
    }
    return {
        "same_location": same_location,
        "observations": [
            {"frame": frame, "surface": surface, "detail": descriptions[surface]}
            for frame, surface in zip(frames, (surface_a, surface_b))
        ],
    }


class GrateQualityTest(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.recording = Recording(Path(scratch.name))
        self.item = SimpleNamespace(
            key="entity:fixture:dsg:1",
            cls="drain_grate",
            p=np.array([0.0, 0.0, 3.6]),
            frames=list(FRAME_IDS),
            box=BOX,
            box_frame=FRAME_IDS[0],
            desc=DAM_SENTINEL,
            description=DAM_SENTINEL,
        )
        self.refined = {"frame": FRAME_IDS[0], "box": BOX, "box_source": "gdino_refined"}

    def check(self, reply):
        return assess_grate(self.recording, self.item, self.refined, lambda *_: reply)

    def test_paint_rejected_from_two_views_and_prompt_sees_context(self):
        reply = model_result("painted_marking", "painted_marking")
        seen = []

        def ask(image, prompt):
            seen.append(prompt)
            self.assertNotIn(DAM_SENTINEL, prompt)
            pixels = np.asarray(image.convert("RGB"))
            self.assertTrue(((pixels[:, :, 0] < 50) & (pixels[:, :, 1] > 175) &
                             (pixels[:, :, 2] < 70)).any())
            self.assertTrue(((pixels[:, :, 0] < 50) & (pixels[:, :, 1] < 70) &
                             (pixels[:, :, 2] > 170)).any())
            return reply

        result = assess_grate(self.recording, self.item, self.refined, ask)
        self.assertTrue(seen)
        self.assertEqual(result["verdict"], "rejected_paint")
        self.assertEqual(result["model"], reply)
        self.assertEqual({view["frame"] for view in result["views"]}, set(FRAME_IDS))

    def test_bright_positive_reply_requires_review_instead_of_classifying_as_paint(self):
        result = self.check(model_result("physical_cover", "physical_cover"))
        self.assertGreater(result["bright_paint_fraction"], BRIGHT_FRACTION)
        self.assertEqual(result["verdict"], "pending")

    def test_cover_with_two_physical_confirmations_and_light_accent_is_verified(self):
        self.recording.draw_frames(fully_bright=False)
        result = self.check(model_result("physical_cover", "physical_cover"))
        self.assertGreater(result["bright_paint_fraction"], 0)
        self.assertLess(result["bright_paint_fraction"], BRIGHT_FRACTION)
        self.assertEqual(result["verdict"], "verified")

    def test_model_disagreement_or_unbound_frames_remain_pending(self):
        self.recording.draw_frames(fully_bright=False)
        for reply in (
            model_result("physical_cover", "painted_marking"),
            model_result("physical_cover", "unclear"),
            model_result("physical_cover", "physical_cover", same_location=False),
            model_result("physical_cover", "physical_cover", frames=(20, 20)),
            model_result("physical_cover", "physical_cover", frames=(20, 99)),
            {"same_location": True, "observations": []},
        ):
            with self.subTest(reply=reply):
                self.assertEqual(self.check(reply)["verdict"], "pending")

    def test_second_frame_from_same_camera_position_does_not_count(self):
        self.recording.origins[FRAME_IDS[1]] = self.recording.origins[FRAME_IDS[0]]
        result = self.check(model_result("physical_cover", "physical_cover"))
        self.assertEqual(result["verdict"], "pending")

    def test_absent_second_source_frame_does_not_get_a_positive_verdict(self):
        self.recording.rgb(FRAME_IDS[1]).unlink()
        result = self.check(model_result("physical_cover", "physical_cover"))
        self.assertEqual(result["verdict"], "pending")

    def test_unavailable_model_does_not_verify(self):
        def offline(*_):
            raise OSError("service unavailable")

        result = assess_grate(self.recording, self.item, self.refined, offline)
        self.assertEqual(result["verdict"], "pending")
        self.assertEqual(result["reason"], "review_unavailable")

    def test_frame_review_binds_two_calls_and_reads_literal_null(self):
        calls = []

        def classify(wide, detail):
            calls.append((wide.width, detail.width))
            return {"surface": "painted_marking", "detail": "A zero aligned with two adjacent digits.",
                    "paint_feature": "white", "hardware_feature": "null"}

        result = assess_grate(self.recording, self.item, self.refined, ask_frame=classify)
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(wide > local for wide, local in calls))
        self.assertEqual(result["verdict"], "rejected_paint")

    def test_painted_parking_bay_by_itself_is_not_proof_of_paint(self):
        def classify(*_):
            return {"surface": "painted_marking", "detail": "Located within a painted parking bay.",
                    "paint_feature": "white", "hardware_feature": None}

        result = assess_grate(self.recording, self.item, self.refined, ask_frame=classify)
        self.assertEqual(result["verdict"], "pending")

    def test_paint_claim_on_bare_asphalt_remains_pending(self):
        for frame in FRAME_IDS:
            Image.new("RGB", (1280, 720), (92, 91, 90)).save(self.recording.rgb(frame))
        result = self.check(model_result("painted_marking", "painted_marking"))
        self.assertEqual(result["verdict"], "pending")
        self.assertEqual(result["reason"], "paint_prediction_without_visible_paint_color")


if __name__ == "__main__":
    unittest.main()
