import unittest
import numpy as np
from fire_vision_core import nms,locate,project,Tracker,coverage,compare_visits,non_equipment_veto
from fire_checkpoint_alignment import rigid

class FireChecks(unittest.TestCase):
 def setUp(self):
  self.K=np.array([[100.,0,50],[0,100,50],[0,0,1]]);self.T=np.eye(4);self.depth=np.ones((100,100))*2
 def detection(self,x=45,concept='fire_extinguisher'):
  box=[x-2,35,x+2,65];return dict(box=box,score=.7,concept=concept,**locate(box,self.depth,self.K,self.T))
 def test_cross_class_same_box_count_once(self):
  a=self.detection();b=dict(a,score=.3,concept='fire_hydrant');self.assertEqual(len(nms([a,b],class_agnostic=True)),1)
 def test_adjacent_objects_not_suppressed(self):self.assertEqual(len(nms([self.detection(45),self.detection(55)],class_agnostic=True)),2)
 def test_repeated_frames_not_accumulated_count(self):
  t=Tracker()
  for i in [0,2,4,6]:out=t.update(i,[self.detection(45),self.detection(55)],self.K,self.T,(100,100));self.assertEqual(len(out),2)
  self.assertEqual(len(t.tracks),2)
 def test_simultaneous_close_objects_separate(self):
  t=Tracker();t.update(0,[self.detection(49),self.detection(51)],self.K,self.T,(100,100));self.assertEqual(len(t.tracks),2)
 def test_classifier_flip_does_not_duplicate_track(self):
  t=Tracker();a=t.update(0,[self.detection()],self.K,self.T,(100,100));b=t.update(2,[self.detection(concept='fire_hydrant')],self.K,self.T,(100,100));self.assertEqual(a[0]['track_id'],b[0]['track_id'])
 def test_prediction_not_counted_as_observation(self):
  t=Tracker();t.update(0,[self.detection()],self.K,self.T,(100,100));self.assertEqual(t.update(2,[],self.K,self.T,(100,100)),[])
 def test_large_gap_not_assumed_same_identity(self):
  t=Tracker();t.update(0,[self.detection()],self.K,self.T,(100,100));t.update(200,[self.detection()],self.K,self.T,(100,100));self.assertEqual(len(t.tracks),2)
 def test_valid_depth_projection_round_trip(self):
  r=self.detection();p=project(r['position_m'],self.K,self.T);np.testing.assert_allclose(p[:2],[45,50]);self.assertTrue(r['geometry_supported'])
 def test_invalid_depth_no_position(self):self.assertIsNone(locate([40,30,50,60],np.zeros((100,100)),self.K,self.T)['position_m'])
 def test_visibility_foreground_is_uncertain(self):
  d=self.depth.copy();d[45:55,45:55]=.8;self.assertFalse(coverage([[0,0,2]],[],self.K,self.T,d,'fire')['complete_view'])
 def test_no_depth_is_not_disappearance(self):self.assertFalse(coverage([[0,0,2]],[],self.K,self.T,np.zeros((100,100)),'fire')['complete_view'])
 def test_outside_fov_is_not_disappearance(self):self.assertFalse(coverage([[10,0,2]],[],self.K,self.T,self.depth,'fire')['complete_view'])
 def test_behind_camera_is_not_visible(self):self.assertIsNone(project([0,0,-2],self.K,self.T))
 def test_no_reference_no_full_visibility(self):self.assertFalse(coverage([],[],self.K,self.T,self.depth,'fire')['complete_view'])
 def test_equal_real_counts_not_forced_alarm(self):self.assertEqual(compare_visits(dict(count=2,qualified=True),dict(count=2,qualified=True))['status'],'same_count')
 def test_bad_alignment_or_view_does_not_alarm(self):self.assertEqual(compare_visits(dict(count=3,qualified=True),dict(count=2,qualified=False))['status'],'uncertain')
 def test_count_reduction_is_candidate_not_confirmed(self):self.assertEqual(compare_visits(dict(count=3,qualified=True),dict(count=2,qualified=True))['status'],'count_decrease_candidate')
 def test_background_rigid_transform(self):
  a=np.random.default_rng(4).normal(size=(30,3));R=np.array([[0,-1,0],[1,0,0],[0,0,1]]);shift=np.array([.2,.7,-.1]);b=a@R.T+shift;fit,t=rigid(a,b);np.testing.assert_allclose(a@fit.T+t,b,atol=1e-8);self.assertAlmostEqual(np.linalg.det(fit),1)
 def test_single_weak_clip_disagreement_does_not_remove_object(self):self.assertFalse(non_equipment_veto([dict(top_class='fire_extinguisher',margin=.01),dict(top_class='sign_or_picture',margin=.011)]))
 def test_two_bollard_views_are_veto(self):self.assertTrue(non_equipment_veto([dict(top_class='traffic_bollard',margin=.014),dict(top_class='traffic_bollard',margin=.003)]))
 def test_future_visit_cannot_be_baseline(self):self.assertEqual(compare_visits(dict(count=3,qualified=True,first_observed_at=100),dict(count=2,qualified=True,first_observed_at=20))['status'],'uncertain')
if __name__=='__main__':unittest.main(verbosity=2)
