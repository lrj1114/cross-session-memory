import unittest
import numpy as np

from park_memory.realtime_perception import SafetyPerception, _category


class Segmenter:
    def __init__(self):
        self.offset = 0
        self.empty = False
    def segment(self, rgb):
        if self.empty:
            return np.empty((0,6)), []
        mask = np.zeros(rgb.shape[:2],bool)
        mask[10:35,10+self.offset:30+self.offset] = True
        return np.array([[10+self.offset,10,30+self.offset,35,.9,0]]),[mask]


class Tracker:
    def update(self, detections, rgb):
        return np.array([[*box[:4], index+1,box[4],box[5],index]
                         for index,box in enumerate(detections)]).reshape(-1,8)


class Detector:
    def __init__(self):
        self.rows = [dict(bbox=[10,10,30,35],score=.8,category='fire_extinguisher',raw_label='fire extinguisher')]
        self.calls = 0
    def detect(self, rgb):
        self.calls += 1
        return [dict(row) for row in self.rows]


class RealtimePerceptionTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((60,80,3),127,np.uint8)
        self.depth = np.full((60,80),2.,np.float32)
        self.k = np.array([[50,0,40],[0,50,30],[0,0,1]],float)
        self.segmenter, self.detector = Segmenter(), Detector()
        self.perception = SafetyPerception(device='cpu',segmenter=self.segmenter,
            tracker=Tracker(),detector=self.detector,detector_tracker=Tracker())

    def test_detection_and_track_use_current_frame_mask_and_exact_sensor_time(self):
        first = self.perception.process(self.rgb,1,100,depth=self.depth,camera_intrinsics=self.k)
        observation = first['observations'][0]
        self.assertEqual(observation['evidence']['bbox'],[10.,10.,30.,35.])
        self.assertEqual(observation['category'],'fire_extinguisher')
        self.assertAlmostEqual(observation['position'][2],2.)
        self.assertEqual(observation['embedding_kind'],'rgb_histogram_48')
        self.assertEqual(len(observation['embedding']),48)
        self.segmenter.offset = 5
        second = self.perception.process(self.rgb,2,100.1,depth=self.depth,camera_intrinsics=self.k)
        observation2 = second['observations'][0]
        self.assertEqual(self.detector.calls,1)
        self.assertFalse(second['detector_ran'])
        self.assertEqual(observation2['track_id'],observation['track_id'])
        self.assertEqual(observation2['evidence']['bbox'],[15.,10.,35.,35.])
        self.assertEqual(observation2['evidence']['frame_id'],2)
        self.assertEqual(observation2['evidence']['observed_at'],100.1)
        self.assertEqual(observation2['evidence']['semantic_source_frame_id'],1)
        self.assertEqual(observation2['evidence']['semantic_observed_at'],100)

    def test_unmatched_detection_uses_real_detector_box_and_no_depth_fabrication(self):
        self.segmenter.empty = True
        row = self.perception.process(self.rgb,1,100)['observations'][0]
        self.assertEqual(row['track_id'],'grounded-1')
        self.assertIsNone(row['position'])
        self.assertIsNone(row['dimensions'])
        self.assertEqual(row['evidence']['bbox_source'],'current_grounding_dino_detection')
        next_frame = self.perception.process(self.rgb,2,100.1)
        self.assertEqual(next_frame['observations'],[])

    def test_old_semantic_labels_expire_and_unobserved_masks_are_not_predicted(self):
        self.perception.process(self.rgb,1,100)
        self.detector.rows = []
        self.segmenter.empty = True
        absent = self.perception.process(self.rgb,2,100.1)
        self.assertEqual(absent['observations'],[])
        self.segmenter.empty = False
        expired = self.perception.process(self.rgb,3,102)
        self.assertEqual(expired['observations'],[])

    def test_invalid_inputs_do_not_advance_state(self):
        with self.assertRaises(ValueError):
            self.perception.process(self.rgb,1,100,depth=np.ones((1,1)))
        self.assertEqual(self.perception.frames_processed,0)
        self.perception.process(self.rgb,1,100)
        with self.assertRaises(ValueError):
            self.perception.process(self.rgb,2,99)
        self.assertEqual(self.perception.frames_processed,1)

    def test_native_mode_exports_all_measured_masks_without_eight_class_detector(self):
        native=SafetyPerception(device='cpu',segmenter=self.segmenter,tracker=Tracker(),
            detector=self.detector,semantic_model='daaam_native_dam')
        found=native.process(self.rgb,30,100.,depth=self.depth,camera_intrinsics=self.k)
        self.assertEqual(self.detector.calls,0)
        self.assertEqual(found['semantic_backend'],'daaam_native_dam')
        self.assertEqual(found['observations'][0]['category'],'unknown')
        self.assertEqual(found['observations'][0]['description'],'')
        self.assertEqual(found['observations'][0]['attributes']['semantic_status'],'awaiting_dam_description')
        track=found['native_tracks'][0]
        mask=np.unpackbits(track['mask_bits'],count=int(np.prod(track['mask_shape']))).reshape(track['mask_shape'])
        self.assertEqual(mask.sum(),500)
        self.assertEqual(track['bbox'],[10,10,30,35])

    def test_semantic_prompt_never_classifies_vehicle_parts_as_facilities(self):
        self.assertIsNone(_category('wheel'))
        self.assertIsNone(_category('fire extinguisher fire hydrant'))
        self.assertEqual(_category('fire extinguisher'),'fire_extinguisher')
        self.assertEqual(_category('drain grate'),'drain')


if __name__ == '__main__':
    unittest.main()
