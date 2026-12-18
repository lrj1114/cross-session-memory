"""History cards must use the same marked region as each period's original."""

import base64
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from history_crops import boxed_crop, prepare_history_crops


class HistoryCrops(unittest.TestCase):
    def test_group_boxes_are_distinct_after_resizing_and_clipping(self):
        image = np.full((720, 1280, 3), 130, np.uint8)
        jpeg, region = boxed_crop(image, [[-3, 75, 150, 300], [940, 400, 1280, 720]])
        self.assertEqual(region, [0, 0, 1280, 720])
        crop = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(crop.shape, (225, 400, 3))
        # Corners of each member are marked. No enclosing box across the gap.
        for x, y in [(0, 24), (47, 93), (294, 125), (399, 224)]:
            b, g, r = map(int, crop[y, x])
            self.assertGreater(r - b, 110)
            self.assertGreater(r - g, 55)
        self.assertTrue(np.all(crop[24, 200] == 130))
        self.assertTrue(np.all(image == 130))

    def test_representative_is_rendered_from_its_own_frame(self):
        with TemporaryDirectory() as tmp, patch("history_crops.PROJECT", Path(tmp)):
            root = Path(tmp)
            manifest = root / "manifest.json"
            name = "park-memory-two-period-000017-recording.png"
            manifest.write_text(json.dumps({"assets": {name: "000017.png"}}))
            cv2.imwrite(str(root / "000017.png"), np.full((240, 320, 3), 25, np.uint8))
            rgb = root / "20260911_123456/rgb"
            rgb.mkdir(parents=True)
            cv2.imwrite(str(rgb / "000017.png"), np.full((240, 320, 3), 225, np.uint8))
            card = dict(id="all", frame=17, frame_url="/guide/" + name, box=[25, 30, 125, 140], crop="stale")
            other = dict(card, id="other", frame_url="/frame?session=20260911_123456&index=17")
            card["history"] = [dict(frame=17, frame_url=other["frame_url"])]
            data = {"objects": [card, dict(card, id="repeat"), other]}
            links = prepare_history_crops(data, root, manifest=manifest, sessions=root)
            self.assertEqual(card["crop"], data["objects"][1]["crop"])
            self.assertNotEqual(card["crop"], other["crop"])
            self.assertEqual(links[Path(other["frame_url"]).name], rgb / "000017.png")
            self.assertEqual(card["history"][0]["frame_url"], other["frame_url"])
            self.assertEqual(card["crop_region"], [1, 6, 149, 164])
            self.assertEqual(cv2.imread(str(links[Path(card["crop"]).name]))[70, 70].tolist(), [25] * 3)
            # An updated physical cover on the same source must invalidate the old JPEG URL.
            old_url = card["crop"]
            card["box"] = [25, 30, 215, 160]
            prepare_history_crops(data, root, manifest=manifest, sessions=root)
            self.assertNotEqual(card["crop"], old_url)
            self.assertEqual(data["objects"][1]["crop"], old_url)
            prepare_history_crops(data, root, manifest=manifest, sessions=root, inline_crops=True)
            jpeg = base64.b64decode(other["crop"].split(",")[1])
            self.assertEqual(cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1)[70, 70].tolist(), [225] * 3)
            card["frame"] = 18
            with self.assertRaisesRegex(ValueError, "Wrong frame"):
                prepare_history_crops({"objects": [card]}, root, manifest=manifest, sessions=root)

    def test_invalid_box_cannot_silently_publish_an_unmarked_crop(self):
        for boxes in ([], [[100, 200, 150, 220]], [None], [[1, 2, 3, float("nan")]]):
            with self.subTest(boxes=boxes), self.assertRaises(ValueError):
                boxed_crop(np.zeros((50, 100, 3), np.uint8), boxes)
