"""Historical feature extraction cannot guess identity or use a held-out image."""
import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest

import numpy as np
from PIL import Image

_script = runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/prepare_safety_reference.py'))
select_unique_boxes = _script['select_unique_boxes']
build_reference = _script['build_reference']


def observation(track='old-1', pixel=(10,10), frame=0):
    return {'track_id':track, 'category':'other', 'description':'A red fire extinguisher with a black hose.',
            'position':[99,98,97], 'evidence':{'frame_id':frame, 'pixel':list(pixel), 'observed_at':100.}}


def detection(category='fire_extinguisher', box=(5,5,15,15)):
    return {'category':category,'bbox':list(box),'score':.8,'raw_label':category.replace('_',' ')}


class SafetyReferenceTests(unittest.TestCase):
    def test_matching_class_requires_one_containing_box(self):
        source=observation()
        self.assertEqual(select_unique_boxes([source],[detection()]),({0:0},{}))
        for boxes,reason in (([], 'no_containing_box'),
                ([detection('fire_hydrant')], 'category_mismatch'),
                ([detection(),detection('fire_hydrant')], 'ambiguous_overlapping_boxes')):
            with self.subTest(reason=reason):
                self.assertEqual(select_unique_boxes([source],boxes),({}, {0:reason}))

    def test_two_old_entities_cannot_share_one_measured_box(self):
        accepted,rejected=select_unique_boxes([observation('a'),observation('b')],[detection()])
        self.assertEqual(accepted,{})
        self.assertEqual(set(rejected.values()),{'multiple_seed_observations_share_box'})

    def test_first_session_only_sidecar_preserves_original_seed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);dataset=root/'first';dataset.mkdir()
            (dataset/'rgb').mkdir();(dataset/'depth').mkdir()
            rgb=np.zeros((24,32,3),np.uint8);rgb[5:15,5:15]=[220,0,0]
            image_path=dataset/'rgb/000000.png';Image.fromarray(rgb).save(image_path)
            np.save(dataset/'depth/000000.npy',np.full((24,32),2,np.float32))
            (dataset/'timestamps.json').write_text('[100]')
            (dataset/'camera_info.json').write_text(json.dumps({'intrinsics':[[20,0,16],[0,20,12],[0,0,1]]}))
            seed=root/'seed.ndjson'
            original=observation()
            seed.write_text('\n'.join(json.dumps(row) for row in [
                {'session_id':'first','observations':[original]},
                {'session_id':'query','observations':[observation(frame=999)]}]))
            before=seed.read_bytes()
            class Detector:
                calls=0
                def detect(self,image):
                    self.calls+=1
                    np.testing.assert_array_equal(image,rgb)
                    return [detection()]
            detector=Detector()
            result=build_reference(seed,dataset,'first',root/'sidecar.json',detector)
            self.assertEqual(detector.calls,1)
            self.assertEqual(seed.read_bytes(),before)
            self.assertFalse(result['query_inputs_used'])
            self.assertEqual(result['source_sessions_used'],['first'])
            self.assertEqual(result['diagnostics']['ignored_other_session_packets'],1)
            measured=result['annotations']['0:old-1']
            self.assertEqual(measured['category'],'fire_extinguisher')
            self.assertNotIn('position',measured)
            self.assertNotIn('description',measured)
            self.assertEqual(len(measured['embedding']),48)
            self.assertAlmostEqual(np.linalg.norm(measured['embedding']),1.)
            self.assertEqual(measured['evidence']['bbox'],[5.,5.,15.,15.])
            self.assertEqual(measured['evidence']['original_source_pixel'],[10,10])
            self.assertEqual(measured['evidence']['source_sensor_timestamp'],100.)
            self.assertEqual(measured['evidence']['source_rgb_sha256'],hashlib.sha256(image_path.read_bytes()).hexdigest())


if __name__=='__main__':unittest.main()
