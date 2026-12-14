import tempfile,unittest
from pathlib import Path
from patrol_memory import MemoryStore

class MemoryChecks(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.s=MemoryStore(Path(self.temp.name)/'m.db')
 def tearDown(self):self.temp.cleanup()
 def rule(self,expected=3,at=1,confirmed=True,concept='fire_extinguisher'):
  return dict(id='rule',kind='rule',event_time=at,available_at=at,checkpoint='cp',visit='baseline',payload=dict(expected_count=expected,concept=concept,confirmed=confirmed,source='synthetic_manual_rule'))
 def sample(self,i,count,**kw):
  payload=dict(count=count,concept='fire_extinguisher',physical_count_verified=True,complete_view=True,occluded=False,source='synthetic_test',reviewer='fixture',evidence=dict(frame=i));payload.update(kw)
  return dict(id='s'+str(i),kind='count_sample',event_time=10+i,available_at=10+i,checkpoint='cp',visit='visit',payload=payload)
 def setup_count(self,a,b,**kw):
  self.s.append(self.rule());self.s.append(self.sample(1,a,**kw));self.s.append(self.sample(2,b,**kw));return self.s.decide('cp','visit',20)
 def test_normal(self):self.assertEqual(self.setup_count(3,3)['status'],'normal')
 def test_missing(self):self.assertEqual(self.setup_count(2,2)['status'],'count_decrease')
 def test_increase(self):self.assertEqual(self.setup_count(4,4)['status'],'count_increase')
 def test_occluded_not_missing(self):self.assertEqual(self.setup_count(2,2,occluded=True)['status'],'uncertain_visibility')
 def test_incomplete_not_missing(self):self.assertEqual(self.setup_count(2,2,complete_view=False)['status'],'uncertain_visibility')
 def test_unverified_count(self):self.assertEqual(self.setup_count(2,2,physical_count_verified=False)['status'],'needs_count_review')
 def test_not_visited(self):
  self.s.append(self.rule());self.assertEqual(self.s.decide('cp','never',20)['status'],'uncertain_not_observed')
 def test_disagree(self):self.assertEqual(self.setup_count(2,3)['status'],'inconsistent_counts')
 def test_single_view(self):
  self.s.append(self.rule());self.s.append(self.sample(1,2));self.assertEqual(self.s.decide('cp','visit',20)['status'],'insufficient_repeat_views')
 def test_same_frame(self):
  self.s.append(self.rule());a=self.sample(1,2);b=self.sample(2,2);b['payload']['evidence']=a['payload']['evidence'];self.s.append(a);self.s.append(b);self.assertEqual(self.s.decide('cp','visit',20)['status'],'insufficient_repeat_views')
 def test_no_future_observations(self):
  self.setup_count(2,2);self.assertEqual(len(self.s.events(10,kind='count_sample')),0);self.assertEqual(self.s.decide('cp','visit',11)['status'],'insufficient_repeat_views');self.assertEqual(self.s.decide('cp','visit',12)['status'],'count_decrease')
 def test_delayed_export_no_leak(self):
  self.s.append(self.rule());a=self.sample(1,2);a['available_at']=100;self.s.append(a);self.assertEqual(len(self.s.events(99,kind='count_sample')),0);self.assertEqual(len(self.s.events(100,kind='count_sample')),1)
 def test_future_rule_no_leak(self):
  self.s.append(self.rule(at=100));self.s.append(self.sample(1,2));self.s.append(self.sample(2,2));self.assertEqual(self.s.decide('cp','visit',20)['status'],'needs_rule_confirmation');self.assertEqual(self.s.decide('cp','visit',100)['status'],'retrospective_rule_only')
 def test_unconfirmed_rule(self):
  self.s.append(self.rule(confirmed=False));self.s.append(self.sample(1,2));self.assertEqual(self.s.decide('cp','visit',20)['status'],'needs_rule_confirmation')
 def test_hydrant_is_not_extinguisher(self):
  self.s.append(self.rule(concept='fire_hydrant'));self.s.append(self.sample(1,2));self.assertEqual(self.s.decide('cp','visit',20)['status'],'needs_rule_confirmation')
 def test_fragments_are_not_count(self):
  self.s.append(self.rule())
  for i in range(9):self.s.append(dict(id='o'+str(i),kind='observation',event_time=2,available_at=2,checkpoint='cp',visit='visit',payload=dict(concept='fire_extinguisher')))
  d=self.s.decide('cp','visit',20);self.assertEqual(d['status'],'uncertain_not_observed');self.assertIsNone(d['observed_count']);self.assertEqual(d['fragment_count'],9)
 def test_idempotent_restart(self):
  a=self.rule();self.assertTrue(self.s.append(a));self.assertFalse(self.s.append(a));s=MemoryStore(self.s.path);self.assertEqual(len(s.events(100)),1)
 def test_conflicting_id_rejected(self):
  self.s.append(self.rule());a=self.rule(expected=2)
  with self.assertRaises(ValueError):self.s.append(a)
 def test_local_mock_only_deduplicated(self):
  self.setup_count(2,2);self.s.record_decision('cp','visit',20);self.s.record_decision('cp','visit',30);d=self.s.state(100);self.assertEqual(len(d['notifications']),1);self.assertFalse(d['notifications'][0]['payload']['external_message_sent']);self.assertEqual(len(d['robot_tasks']),1);self.assertFalse(d['robot_tasks'][0]['payload']['robot_command_sent'])
 def test_nonfinite_rejected(self):
  with self.assertRaises(ValueError):self.s.events(float('nan'))
 def test_new_evidence_no_duplicate_delivery(self):
  self.setup_count(2,2);self.s.record_decision('cp','visit',20);self.s.append(self.sample(3,2));self.s.record_decision('cp','visit',30);self.assertEqual(len(self.s.state(100)['notifications']),1)
 def test_derived_state_not_visible_before_computation(self):
  self.setup_count(2,2);self.s.record_decision('cp','visit',20);self.assertEqual(len(self.s.state(19)['state_history']),0);self.assertEqual(len(self.s.state(19)['notifications']),0);self.assertEqual(len(self.s.state(20)['notifications']),1)
 def test_no_visit_state_not_backdated_to_rule(self):
  self.s.append(self.rule());self.s.record_decision('cp','absent_visit',40);self.assertEqual(len(self.s.state(39)['state_history']),0)
 def test_review_replaces_frame_proposal(self):
  self.s.append(self.rule());self.s.append(self.sample(1,2));old=self.sample(2,2,physical_count_verified=False);self.s.append(old);new=self.sample(2,2);new['id']='reviewed';new['available_at']=20;self.s.append(new);self.assertEqual(self.s.decide('cp','visit',21)['status'],'count_decrease')
 def test_new_views_after_mid_visit_rule(self):
  self.s.append(self.rule(at=11.5));self.s.append(self.sample(1,2));self.s.append(self.sample(2,2));self.s.append(self.sample(3,2));self.assertEqual(self.s.decide('cp','visit',20)['status'],'count_decrease')
 def test_negative_count_rejected(self):
  with self.assertRaises(ValueError):self.s.append(self.sample(1,-1))
 def test_before_capture_rejected(self):
  a=self.sample(1,2);a['available_at']=0
  with self.assertRaises(ValueError):self.s.append(a)
class ExplicitReviewChecks(unittest.TestCase):
 def setUp(self):
  import patrol_memory_review as module
  self.module=module;self.temp=tempfile.TemporaryDirectory();self.previous=module.ROOT;module.ROOT=Path(self.temp.name)
 def tearDown(self):self.module.ROOT=self.previous;self.temp.cleanup()
 def test_rule_requires_reviewer(self):
  with self.assertRaises(ValueError):self.module.review(dict(action='confirm_rule',checkpoint='parking_fire_candidate',expected_count=2,source='test'))
 def test_manual_rule_provenance(self):
  r=self.module.review(dict(action='confirm_rule',checkpoint='parking_fire_candidate',reviewer='test-only',expected_count=2,source='isolated test'))
  self.assertTrue(r['event']['payload']['confirmed']);self.assertFalse(r['external_message_sent']);self.assertEqual(r['event']['payload']['baseline_mode'],'manual_configuration_not_learned')
 def test_real_frame_timestamp_and_review_time_separate(self):
  r=self.module.review(dict(action='review_count',checkpoint='parking_fire_candidate',reviewer='test-only',session_id='20260914_111154',frame_index=3620,count=2,complete_view=True,occluded=False))
  self.assertLess(r['event']['event_time'],r['event']['available_at']);self.assertEqual(r['decision']['status'],'needs_rule_confirmation')
 def test_out_of_range_frame_rejected(self):
  with self.assertRaises(ValueError):self.module.review(dict(action='review_count',checkpoint='parking_fire_candidate',reviewer='test-only',session_id='20260914_111154',frame_index=999999,count=2,complete_view=True,occluded=False))
if __name__=='__main__':unittest.main(verbosity=2)
