"""Guards against frame-index and global-rigid-transform map-placement mistakes."""
import unittest
from unittest.mock import Mock
import numpy as np
from park_memory.shared_coordinates import match_frames, transfer_local_point, SharedCoordinates, check_source_camera_snapshot


class SharedCoordinateTests(unittest.TestCase):
    def test_dropped_frames_match_sensor_time_not_index(self):
        np.testing.assert_array_equal(match_frames([10,11,12,13,14], [12,13,14]), [-1,-1,0,1,2])

    def test_timestamp_nearby_but_different_frame_is_not_matched(self):
        np.testing.assert_array_equal(match_frames([10,10.1,10.2], [10.01,10.11,10.21]), [-1,-1,-1])

    def test_duplicate_time_is_rejected(self):
        with self.assertRaises(ValueError):
            match_frames([1,1], [1,2])

    def test_local_mapping_composes_rotation_and_translation_in_order(self):
        s=np.repeat(np.eye(4)[None],3,axis=0);s[:,:3,3]=[4,5,6]
        t=s.copy();t[:,:3,:3]=[[0,-1,0],[1,0,0],[0,0,1]];t[:,:3,3]=[10,20,30]
        p,m=transfer_local_point([5,5,6],s,t)
        np.testing.assert_allclose(p,[10,21,30]);self.assertEqual(m['correction_spread_max_m'],0)

    def test_nonrigid_session_disagreement_is_measured(self):
        s=np.repeat(np.eye(4)[None],3,axis=0);t=s.copy();t[:,0,3]=[0,2,4]
        p,m=transfer_local_point([1,0,0],s,t)
        np.testing.assert_allclose(p,[3,0,0]);self.assertEqual(m['correction_spread_max_m'],2)
        self.assertGreater(m['correction_spread_p90_m'],.5)

    def test_invalid_rotation_is_rejected(self):
        s=np.eye(4)[None];t=s.copy();t[0,0,0]=2
        with self.assertRaises(ValueError):transfer_local_point([1,0,0],s,t)


    def test_camera_snapshot_accepts_original_uniform_sampling_and_rounding(self):
        source=np.repeat(np.eye(4)[None],1250,axis=0)
        source[:,:3,3]=np.arange(1250)[:,None]*np.array([.001234,.000457,.000813])
        indices=np.unique(np.linspace(0,len(source)-1,900,dtype=int))
        check=check_source_camera_snapshot(source,np.round(source[indices,:3,3],3))
        self.assertEqual(check['sample_count'],900)
        self.assertLess(check['max_difference_m'],.001)

    def test_camera_snapshot_rejects_in_place_pose_translation_change(self):
        source=np.repeat(np.eye(4)[None],1250,axis=0)
        snapshot=np.zeros((900,3));source[0,0,3]=.0021
        with self.assertRaisesRegex(ValueError,'differ from original map camera snapshot'):
            check_source_camera_snapshot(source,snapshot)

    def test_camera_snapshot_rejects_different_sampling_scheme(self):
        source=np.repeat(np.eye(4)[None],1250,axis=0)
        with self.assertRaisesRegex(ValueError,'sample count'):
            check_source_camera_snapshot(source,np.zeros((899,3)))

    def _mapper(self, translations):
        mapper=SharedCoordinates.__new__(SharedCoordinates)
        mapper.coordinate_frame='shared:test';mapper.max_spread_p90_m=.5
        mapper.max_spread_m=1.5;mapper.max_camera_distance_m=12
        source=np.repeat(np.eye(4)[None],len(translations),axis=0)
        target=source.copy();target[:,0,3]=translations
        mapper._session=Mock(return_value=dict(source=source,shared=target,frame_map=np.arange(len(source)),
            source_times=np.arange(len(source)),target_times=np.arange(len(source)),provenance={}))
        mapper._same_rgb=Mock(return_value=True)
        return mapper

    def test_unstable_correction_does_not_emit_a_display_position(self):
        mapper=self._mapper([0,2,4])
        result=mapper._map('s',[1,0,0],[0,1,2],1)
        self.assertIsNone(result['shared_position']);self.assertEqual(result['status'],'unlocated')
        self.assertIn('local pose corrections disagree',result['reasons'][0])

    def test_rgb_mismatch_is_rejected_despite_matching_timestamp(self):
        mapper=self._mapper([0,0,0]);mapper._same_rgb=Mock(return_value=False)
        result=mapper._map('s',[1,0,0],[0,1,2],1)
        self.assertIsNone(result['shared_position']);self.assertIn('RGB source differs',result['reasons'][0])

    def test_stable_transfer_does_not_claim_accuracy_or_identity(self):
        mapper=self._mapper([2,2,2])
        result=mapper._map('s',[1,0,0],[0,1,2],1)
        self.assertEqual(result['shared_position'],[3,0,0]);self.assertEqual(result['status'],'approximate')
        self.assertFalse(result['accuracy_accepted']);self.assertNotIn('identity_confirmed',result)

    def test_observation_from_wrong_map_version_is_rejected(self):
        mapper=self._mapper([0,0,0]);mapper.sessions={'s':{'coordinate_frame':'map:s','map_root':'/source/map'}}
        result=mapper.map_observation({'session_id':'s','coordinate_frame':'map:s','map_version':'/different/map'})
        self.assertIsNone(result['shared_position']);self.assertIn('source object map/version differs',result['reasons'][0])


if __name__=='__main__':unittest.main()
