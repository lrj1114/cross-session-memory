"""Regression coverage for the notified RGB-D input path."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import rgbd_io
import run_realtime as rt


class RGBDInputTests(unittest.TestCase):
    def test_rgbd_matches_native_decoder_including_channel_order(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            (root / "rgb").mkdir()
            (root / "depth").mkdir()
            rng = np.random.default_rng(2)
            for idx, shape in enumerate([(32, 25, 3), (32, 25), (32, 25, 4)]):
                path = root / "rgb" / f"{idx:06d}.png"
                self.assertTrue(cv2.imwrite(str(path), rng.integers(0, 256, shape, dtype=np.uint8)))
                depth = rng.random(shape[:2], dtype=np.float32)
                np.save(root / "depth" / f"{idx:06d}.npy", depth)
                expected = cv2.imread(str(path), cv2.IMREAD_COLOR)
                for decoder in (rgbd_io.spng_decode, None):
                    with self.subTest(idx=idx, decoder=decoder), patch.object(rgbd_io, "spng_decode", decoder):
                        bgr, rgb, actual_depth = rt.load_frame(root, idx)
                        np.testing.assert_array_equal(bgr, expected)
                        np.testing.assert_array_equal(rgb, expected[:, :, ::-1])
                        np.testing.assert_array_equal(actual_depth, depth)
                        self.assertTrue(rgb.flags.c_contiguous and bgr.flags.c_contiguous)

    def test_only_one_notified_pair_is_read_ahead_and_timestamps_are_causal(self):
        allowed, read = [], []
        decoded = Event()
        clock = [10.]

        def incoming():
            for idx in range(1, 5):
                allowed.append(idx)
                yield 10. + idx

        def load(dataset, idx):
            if idx and idx not in allowed:
                raise AssertionError("Image requested before notification")
            read.append(idx)
            if idx == 2:
                decoded.set()
            return idx

        with patch.object(rt, "load_frame", load):
            stream = rt.iter_arrivals(None, clock, incoming())
            self.assertEqual(next(stream), (0, 0))
            self.assertEqual(next(stream), (1, 1))
            self.assertTrue(decoded.wait(2))
            self.assertEqual(allowed, [1, 2])
            self.assertEqual(read, [0, 1, 2])
            self.assertEqual(clock, [10., 11.])
            self.assertEqual(list(stream), [(2, 2), (3, 3), (4, 4)])
            self.assertEqual(clock, [10., 11., 12., 13., 14.])

    def test_failed_read_or_invalid_notification_propagates_in_order(self):
        for error in (ValueError, OSError):
            lines = [json.dumps(dict(frame_idx=1 if error is ValueError else 0, timestamp=2.))]
            stream = rt.iter_arrivals(None, [1.], rt.frame_notifications(lines))
            with patch.object(rt, "load_frame", side_effect=["ok", OSError("missing depth")]):
                self.assertEqual(next(stream), (0, "ok"))
                with self.assertRaises(error):
                    next(stream)

    def test_open_input_does_not_block_current_frame_or_cancellation(self):
        waiting, release = Event(), Event()

        def upstream():
            yield 2.
            waiting.set()
            if release.wait(2):
                yield 3.

        with patch.object(rt, "load_frame", side_effect=["first", "second"]):
            stream = rt.iter_arrivals(None, [1.], upstream())
            try:
                self.assertEqual(next(stream), (0, "first"))
                self.assertEqual(next(stream), (1, "second"))
                self.assertTrue(waiting.wait(1))
                stream.close()
            finally:
                release.set()
