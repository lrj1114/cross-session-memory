"""Causal image inspection must not rewind memory or borrow another frame's box."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from park_memory.online_server import ReplayController


class EntityEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.images = []
        for name in ('old', 'first', 'future'):
            path = self.folder / (name + '.png')
            Image.new('RGB', (160, 100)).save(path)
            self.images.append(str(path))
        def packet(session, frame, at, image, source_frame, category='fire_extinguisher'):
            return dict(session_id=session, frame_id=frame, timestamp=at, coordinate_frame='world',
                localization={'status':'localized', 'version':'test'}, observations=[dict(
                    track_id='extinguisher-track', category=category, description='red fire extinguisher',
                    position=[1, 2, 3], evidence=dict(rgb_path=image, frame_id=source_frame,
                        observed_at=at-.2, available_at=at, pixel=[50, 45], source_sha256='source-version'))])
        seed = packet('old', 8, 10, self.images[0], 7)
        replay = [packet('new', 20, 101, self.images[1], 19),
                  packet('new', 25, 105, self.images[2], 24)]
        (self.folder/'seed.ndjson').write_text(json.dumps(seed)+'\n')
        (self.folder/'replay.ndjson').write_text('\n'.join(map(json.dumps, replay)))
        (self.folder/'manifest.json').write_text(json.dumps(dict(
            prepared=True, session_id='new', start_timestamp=100, duration_s=10)))
        sidecar = dict(session_id='new', track_id='extinguisher-track', frame_id=19,
            source_rgb_path=self.images[1], source_sha256='source-version', pixel=[50,45],
            image_width=160, image_height=100, observed_at=100.8,
            bbox_xyxy=[40,20,70,90], reason='unique_containing_mask')
        (self.folder/'overlay-boxes.ndjson').write_text(json.dumps(sidecar)+'\n')
        self.controller = ReplayController(self.folder)
        self.entity_id = self.controller.state()['entities'][0]['entity_id']

    def tearDown(self):
        self.controller.close()
        self.tmp.cleanup()

    def test_baseline_frame_uses_own_pixel_dimensions_and_no_current_video_offset(self):
        history = self.controller.history(self.entity_id)
        frame = history['first_evidence_frame']
        self.assertTrue(frame['archive'])
        self.assertEqual(frame['session_id'], 'old')
        self.assertEqual(frame['frame_id'], 7)
        self.assertEqual((frame['image_width'], frame['image_height']), (160,100))
        self.assertEqual(frame['annotation_status'], 'point')
        self.assertEqual(frame['points'][0]['pixel'], [50.,45.])
        self.assertFalse(frame['same_replay_session'])
        self.assertIsNone(frame['offset_s'])
        self.assertEqual(history['observations'][0]['overlay_frame'], frame)
        self.assertEqual(history['latest_evidence_frame'], frame)
        self.assertTrue(frame['image_url'].startswith('/evidence/'))

    def test_original_track_recovers_source_bound_box_without_future_frames(self):
        self.controller.advance(1)
        history = self.controller.history(self.entity_id)
        self.assertEqual(len(history['evidence_frames']), 2)
        frame = history['latest_evidence_frame']
        self.assertTrue(frame['same_replay_session'])
        self.assertAlmostEqual(frame['offset_s'], .8)
        self.assertEqual(frame['frame_id'], 19)
        self.assertEqual(frame['boxes'][0]['bbox_xyxy'], [40.,20.,70.,90.])
        self.assertEqual(frame['boxes'][0]['entity_id'], self.entity_id)
        self.assertEqual(frame['boxes'][0]['box_status'], 'unverified_candidate')
        self.assertEqual(history['observations'][-1]['track_id'], 'extinguisher-track')
        self.assertNotIn(24, [row['frame_id'] for row in history['evidence_frames']])

    def test_example_is_read_only_before_and_after_replay_and_never_seeks(self):
        initial = self.controller.evidence_example()
        self.assertEqual(initial['entity_id'], self.entity_id)
        self.assertEqual(initial['source'], 'historical_baseline')
        self.assertEqual((self.controller.index, self.controller.time), (0,0))
        self.controller.advance(8)
        cursor = self.controller.checkpoint.read_bytes()
        example = self.controller.evidence_example()
        self.assertEqual(example['source'], 'current_replay')
        self.assertEqual(example['frame']['frame_id'], 19)
        self.assertEqual(self.controller.checkpoint.read_bytes(), cursor)
        self.assertEqual((self.controller.index, self.controller.time), (2,8))

    def test_future_image_token_is_unavailable_until_frame_is_consumed(self):
        token = hashlib.sha256(self.images[2].encode()).hexdigest()[:24]
        self.assertIsNone(self.controller.evidence_resource(token))
        self.assertNotIn('image_url', self.controller._image_urls({'rgb_path':self.images[2]}))
        self.controller.advance(5)
        self.assertEqual(self.controller.evidence_resource(token), Path(self.images[2]))
        self.controller.advance(1)
        self.assertIsNone(self.controller.evidence_resource(token))
        self.assertEqual(len(self.controller.history(self.entity_id)['evidence_frames']), 2)

    def test_missing_annotation_does_not_invent_a_box(self):
        observation = self.controller.memory.history(self.entity_id)['observations'][0]
        observation['evidence'].pop('pixel')
        frame = self.controller.overlay.history_frame(observation, replay_session_id='new')
        self.assertEqual(frame['annotation_status'], 'not_saved')
        self.assertEqual(frame['boxes'], [])
        self.assertEqual(frame['points'], [])


if __name__ == '__main__':
    unittest.main()
