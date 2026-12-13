import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from park_memory.online import _id
from park_memory.online_overlay import OverlayIndex, select_endpoint_masks, valid_bbox


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.index = OverlayIndex(self.folder, start_timestamp=100.)
        self.packet = dict(session_id='a', frame_id=20, timestamp=102., observations=[
            dict(track_id='one', category='door', description='door', evidence=dict(
                frame_id=10, observed_at=101., available_at=102., rgb_path='/source/frame.png',
                image_width=640, image_height=360, pixel=[120, 80], source_sha256='version-a'))])
        self.oid = _id('obs', 'a', '20', 0)
        self.associations = [dict(observation_id=self.oid, entity_id='old-one', status='supported')]

    def tearDown(self):
        self.tmp.cleanup()

    def test_point_is_not_invented_box_and_source_time_is_preserved(self):
        frames = self.index.decorate(self.packet, self.associations)
        self.assertEqual(frames[0]['offset_s'], 1.)
        self.assertEqual(frames[0]['frame_id'], 10)
        self.assertEqual(frames[0]['boxes'], [])
        self.assertEqual(frames[0]['points'][0]['entity_id'], 'old-one')
        self.assertEqual(frames[0]['points'][0]['pixel'], [120., 80.])
        self.assertLessEqual(frames[0]['valid_window_s'], .15)

    def test_future_evidence_is_not_released(self):
        self.packet['timestamp'] = 101.5
        self.assertEqual(self.index.decorate(self.packet, self.associations), [])

    def test_current_mask_box_needs_explicit_coordinate_format(self):
        evidence = self.packet['observations'][0]['evidence']
        evidence['bbox'] = [100, 50, 160, 120]
        self.assertFalse(self.index.decorate(self.packet)[0]['boxes'])
        evidence['bbox_format'] = 'xyxy'
        boxes = self.index.decorate(self.packet)[0]['boxes']
        self.assertEqual(boxes[0]['bbox_xyxy'], [100., 50., 160., 120.])
        self.assertEqual(boxes[0]['box_status'], 'saved_current_frame_mask')

    def test_sidecar_reload_source_version_gate_and_deferred_identity(self):
        record = dict(session_id='a', track_id='one', frame_id=10, observed_at=101.,
                      source_rgb_path='/source/frame.png', source_sha256='different-version',
                      pixel=[120, 80], image_width=640, image_height=360,
                      bbox_xyxy=[100, 50, 160, 120], reason='unique_containing_mask')
        path = self.folder/'overlay-boxes.ndjson'
        path.write_text(json.dumps(record)+'\n')
        self.assertFalse(self.index.decorate(self.packet)[0]['boxes'])
        record['source_sha256'] = 'version-a'
        path.write_text(json.dumps(record)+'\n')
        frames = self.index.decorate(self.packet, deferred=[dict(track_id='one', observation_id=self.oid)])
        self.assertEqual(frames[0]['boxes'][0]['status'], 'deferred')
        self.assertIsNone(frames[0]['boxes'][0]['entity_id'])
        self.assertEqual(frames[0]['boxes'][0]['box_status'], 'unverified_candidate')

    def test_no_invalid_boxes(self):
        for box in ([1, 2, 1, 5], [-1, 2, 5, 9], [1, 2, 999, 9], [1, 2, float('nan'), 9]):
            self.assertIsNone(valid_bbox(box, 640, 360))

    def test_overlapping_masks_and_shared_masks_rejected(self):
        a = np.zeros((20, 30), bool)
        a[2:15, 2:15] = True
        b = np.zeros_like(a)
        b[3:16, 4:18] = True
        choices, details = select_endpoint_masks([a, b], [[5, 5]])
        self.assertEqual(choices, [None])
        self.assertEqual(details[0]['reason'], 'overlapping_masks')
        choices, details = select_endpoint_masks([a], [[5, 5], [6, 7]])
        self.assertEqual(choices, [None, None])
        self.assertTrue(all(r['reason'] == 'mask_contains_multiple_endpoints' for r in details))
        choices, details = select_endpoint_masks([a], [[5, 5], [25, 18]])
        self.assertEqual(choices, [0, None])


if __name__ == '__main__':
    unittest.main()
