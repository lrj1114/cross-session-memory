"""CPU fixtures verify asynchronous provenance, failure and resource bounds."""
from collections import Counter
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np

from park_memory.native_semantics import NativeSemanticStream, NativeFrameSelector


class BestSeenSelector:
    def __init__(self, config):
        self.minimum = config['min_observations']

    def select(self, history, prompted):
        counts = Counter(t['track_id'] for f in history for t in f['tracks'])
        remaining = {tid for tid, count in counts.items() if count >= self.minimum}-prompted
        groups = []
        while remaining:
            frame = max(history, key=lambda f: sum(t['region_area'] for t in f['tracks']
                                                  if t['track_id'] in remaining))
            ids = [t['track_id'] for t in frame['tracks'] if t['track_id'] in remaining]
            if not ids:
                break
            groups.append(dict(frame_id=frame['frame_id'], track_ids=ids))
            remaining.difference_update(ids)
        return groups


class FixtureDAM:
    def __init__(self, config):
        self.delay = float(config.get('fixture_delay', 0))

    def query_multi_image_multi_mask(self, image_mask_pairs, **kwargs):
        time.sleep(self.delay)
        return [[f'Fixture object RGB {np.asarray(image)[0,0,0]}, area {np.count_nonzero(mask)}'
                 for mask in masks] for image, masks in image_mask_pairs]


class BrokenDAM(FixtureDAM):
    def query_multi_image_multi_mask(self, *args, **kwargs):
        return []


class SlowDAM(FixtureDAM):
    def __init__(self, config):
        time.sleep(30)


class NativeSemanticsTests(unittest.TestCase):
    def stream(self, **config):
        model = config.pop('model_factory', FixtureDAM)
        values = dict(min_observations=2, selection_interval=3, history_frames=12,
                      input_queue_size=8, max_attempts=1)
        values.update(config)
        stream = NativeSemanticStream(values, device='cpu', model_factory=model,
                                      selector_factory=BestSeenSelector)
        self.addCleanup(stream.close)
        self.wait_for(stream, lambda: stream.stats['ready'])
        return stream

    def wait_for(self, stream, condition, timeout=10):
        updates = []
        end = time.monotonic()+timeout
        while time.monotonic() < end:
            updates.extend(stream.poll())
            if condition():
                return updates
            time.sleep(.01)
        self.fail(f'semantic worker timeout: {stream.stats}')

    def frame(self, color=10, side=4, tid='daaam-123'):
        rgb = np.full((16,20,3), color, np.uint8)
        mask = np.zeros((16,20), bool)
        mask[2:2+side, 3:3+side] = True
        track = dict(track_id=tid, mask=mask, bbox=[3,2,3+side,2+side])
        return rgb, [track]

    def test_delayed_result_keeps_exact_selected_source_id_time_box_and_rgb(self):
        stream = self.stream(fixture_delay=.15)
        for frame_id, timestamp, color, side in [(10,100.,10,3), (40,101.,40,7), (90,102.,90,4)]:
            rgb, tracks = self.frame(color, side)
            self.assertTrue(stream.submit(rgb, tracks, frame_id, timestamp))
            rgb[:] = 255
            tracks[0]['mask'][:] = False
        updates = self.wait_for(stream, lambda: stream.stats['completed'] == 1)
        self.assertEqual(len(updates), 1)
        row = updates[0]
        self.assertEqual((row['track_id'], row['frame_id'], row['observed_at']), ('daaam-123',40,101.))
        self.assertEqual(row['bbox'], [3.,2.,10.,9.])
        self.assertEqual(int(row['source_rgb'][0,0,0]), 40)
        self.assertIn('area 49', row['description'])
        self.assertEqual(row['metadata']['selected_at_frame_id'], 90)
        self.assertFalse(row['metadata']['verified'])

    def test_selected_evidence_saved_as_exact_image_and_packed_mask_supported(self):
        with tempfile.TemporaryDirectory() as folder:
            stream = self.stream(output_dir=folder)
            for index in range(3):
                rgb, tracks = self.frame(50+index, 4+index)
                track = tracks[0]
                track['mask_bits'] = np.packbits(track['mask'])
                track['mask_shape'] = track.pop('mask').shape
                self.assertTrue(stream.submit(rgb, tracks, index, 100+index))
            rows = self.wait_for(stream, lambda: stream.stats['completed'] == 1)
            row = rows[0]
            self.assertNotIn('source_rgb', row)
            path = Path(row['source_rgb_path'])
            self.assertTrue(path.is_file())
            from PIL import Image
            self.assertEqual(int(np.asarray(Image.open(path))[0,0,0]), 52)
            self.assertEqual(row['frame_id'], 2)

    def test_failed_or_misaligned_model_output_never_creates_semantics(self):
        stream = self.stream(model_factory=BrokenDAM)
        for index in range(3):
            self.assertTrue(stream.submit(*self.frame(), frame_id=index, timestamp=100+index))
        rows = self.wait_for(stream, lambda: stream.stats['failed'] > 0)
        self.assertEqual(rows, [])
        self.assertEqual(stream.stats['completed'], 0)
        self.assertIn('invalid image result count', stream.stats['error'])

    def test_subminimum_tracks_not_prompted_and_drain_is_bounded(self):
        stream = self.stream(min_observations=8)
        stream.submit(*self.frame(), frame_id=1, timestamp=100)
        self.assertEqual(stream.drain(timeout=2), [])
        self.assertEqual(stream.stats['selected'], 0)
        self.assertEqual(stream.stats['completed'], 0)

    def test_frame_cache_and_nonblocking_input_queue_are_bounded(self):
        stream = self.stream(history_frames=3, selection_interval=1, input_queue_size=1)
        start = time.monotonic()
        for index in range(100):
            stream.submit(*self.frame(), frame_id=index, timestamp=100+index)
        self.assertLess(time.monotonic()-start, 2)
        self.assertGreater(stream.stats['dropped'], 0)
        stream.drain(timeout=5)
        self.assertLessEqual(stream.stats['history_frames'], 3)
        self.assertLessEqual(stream.stats['history_bytes'], 3*(16*20*3+40))

    def test_input_validation_does_not_accept_reversed_times_or_bad_masks(self):
        stream = self.stream()
        rgb, tracks = self.frame()
        stream.submit(rgb, tracks, 10, 100)
        with self.assertRaises(ValueError):
            stream.submit(rgb, tracks, 9, 101)
        with self.assertRaises(ValueError):
            stream.submit(rgb, tracks, 11, 99)
        tracks[0]['mask'] = np.ones((2,2), bool)
        with self.assertRaises(ValueError):
            stream.submit(rgb, tracks, 11, 101)
        self.assertEqual(stream.stats['submitted'], 1)

    def test_close_preserves_completed_results_for_final_poll(self):
        stream = self.stream(fixture_delay=.15)
        for index in range(3):
            stream.submit(*self.frame(), frame_id=index, timestamp=100+index)
        self.wait_for(stream, lambda: stream.stats['selected'] == 1)
        time.sleep(.3)
        stream.close()
        rows = stream.poll()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]['track_id'], 'daaam-123')
        self.assertEqual(stream.stats['completed'], 1)
        self.assertEqual(stream.stats['cancelled'], 0)
        self.assertEqual(stream.poll(), [])

    def test_close_terminates_model_load_that_exceeds_grace_period(self):
        stream = self.stream(model_factory=SlowDAM)
        for index in range(3):
            stream.submit(*self.frame(), frame_id=index, timestamp=100+index)
        self.wait_for(stream, lambda: stream.stats['selected'] == 1)
        start = time.monotonic()
        stream.close(timeout=.1)
        self.assertLess(time.monotonic()-start, 2)
        self.assertFalse(stream.stats['alive'])
        self.assertEqual(stream.stats['pending'], 0)
        self.assertEqual(stream.stats['cancelled'], 1)
        self.assertEqual(stream.stats['unfinished'], 1)
        self.assertFalse(stream.stats['ready'])
        self.assertEqual(stream.poll(), [])

    def test_native_selector_maps_nonconsecutive_source_frames_after_size_selection(self):
        # Execute DAAAM's real CPU selection code, without loading any model.
        config = dict(daaam_source='/home/jialianzheng/DAAAM/src', min_observations=2,
                      max_masks_per_batch=4, min_mask_region_area=1, selection_mode='native_mip')
        if not Path(config['daaam_source']).is_dir():
            self.skipTest('Native DAAAM checkout unavailable')
        selector = NativeFrameSelector(config)
        history = []
        for frame_id, side in [(12,2), (70,10), (999,3)]:
            rgb, tracks = self.frame(30, side)
            tracks[0]['region_area'] = side*side
            history.append(dict(frame_id=frame_id, rgb=rgb, tracks=tracks))
        groups = selector.select(history, set())
        self.assertEqual(groups, [dict(frame_id=70, track_ids=['daaam-123'])])
        self.assertEqual(selector.select(history, {'daaam-123'}), [])


if __name__ == '__main__':
    unittest.main()
