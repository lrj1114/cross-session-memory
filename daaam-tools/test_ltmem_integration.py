"""Behavioural tests: uncertainty, persistence, date scope, observed free space.
Controlled scenes here are synthetic tests, not evidence of real video changes.
"""
import hashlib,json,tempfile,unittest
from pathlib import Path
import numpy as np
from daaam_ltmem_bridge import MemorySystem,Observation,ReIDDecision,ChangeDetector,ChangeDetectorInput,ChangeDetectionResult,UpdatePolicy,run_update_stage,VisibilityEvidence,OUTPUT,export_native_state,restore_native_state
from lifelong_memory_api import LifelongMemory

def obs(session,pos):return Observation(time=session,object_id='test_'+session+'_0',session_id=session,semantic_label='target',location=tuple(pos),embedding=np.ones(3),center_point=np.asarray(pos,float))
def first(memory):
 memory.meta.set_volatility_prior('target',.2);o=obs('Session1',[0,0,0]);run_update_stage(o,ReIDDecision('NEW_TRACK',1.,track_id='t'),ChangeDetectionResult(),memory=memory,policy=UpdatePolicy())
class NativeMemory(unittest.TestCase):
 def test_move_requires_absence_and_same_identity(self):
  m=MemorySystem();first(m);detector=ChangeDetector();change=detector.decide(ChangeDetectorInput(1,.2,True));e=run_update_stage(obs('Session2',[1,0,0]),ReIDDecision('MATCH',.95,track_id='t'),ChangeDetectionResult(change.value),memory=m,policy=UpdatePolicy());self.assertEqual(e.event_type,'MOVE');self.assertEqual(m.live.tracks['t'].current_location,(1,0,0));count=len(m.delta.events);run_update_stage(obs('Session2',[1,0,0]),ReIDDecision('MATCH',.95,track_id='t'),ChangeDetectionResult(change.value),memory=m,policy=UpdatePolicy());self.assertEqual(len(m.delta.events),count)
 def test_unknown_visibility_retains_hypotheses(self):
  m=MemorySystem();first(m);change=ChangeDetector().decide(ChangeDetectorInput(1,.2,None));self.assertEqual(change.value,'UNCERTAIN');run_update_stage(obs('Session2',[1,0,0]),ReIDDecision('MATCH',.95,track_id='t'),ChangeDetectionResult(change.value),memory=m,policy=UpdatePolicy());self.assertGreaterEqual(len(m.live.tracks['t'].hypotheses),2);self.assertFalse(any(e.event_type=='MOVE' for e in m.delta.events));self.assertTrue(m.live.tracks['t'].metadata['present'])
 def test_checkpoint_preserves_multiple_hypotheses_and_can_update(self):
  m=MemorySystem();first(m);run_update_stage(obs('Session2',[1,0,0]),ReIDDecision('MATCH',.95,track_id='t'),ChangeDetectionResult('UNCERTAIN'),memory=m,policy=UpdatePolicy());encoded=json.loads(json.dumps(export_native_state(m)));restored=restore_native_state(encoded);self.assertEqual(encoded,export_native_state(restored));run_update_stage(obs('Session3',[1,0,0]),ReIDDecision('MATCH',.95,track_id='t'),ChangeDetectionResult('UNCERTAIN'),memory=restored,policy=UpdatePolicy());run_update_stage(obs('Session3',[1,0,0]),ReIDDecision('MATCH',.95,track_id='t'),ChangeDetectionResult('UNCERTAIN'),memory=m,policy=UpdatePolicy());self.assertEqual(export_native_state(m),export_native_state(restored))
class Visibility(unittest.TestCase):
 def run_scene(self,depth,pos=(0,0,2)):
  with tempfile.TemporaryDirectory() as d:
   folder=Path(d);(folder/'depth').mkdir();(folder/'camera_info.json').write_text(json.dumps({'width':100,'height':100}));poses=np.repeat(np.eye(4)[None],31,0);k=np.array([[30,0,50],[0,30,50],[0,0,1.]])
   for i in [0,10,20,30]:np.save(folder/'depth'/f'{i:06d}.npy',np.full((100,100),depth,float))
   v=VisibilityEvidence();v.registration['test']={'registration':'reference identity'};v.cache['test']=(folder,k,poses);return v.check('test',pos,[.2,.2,.2])
 def test_free_space_candidate(self):self.assertIs(self.run_scene(5)['old_location_absent'],True)
 def test_occluded_or_invalid_not_absent(self):
  self.assertIsNone(self.run_scene(1)['old_location_absent']);self.assertIsNone(self.run_scene(0)['old_location_absent']);self.assertIsNone(self.run_scene(5,(100,0,2))['old_location_absent'])
class RealEvidenceAPI(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.api=LifelongMemory();cls.catalog=cls.api.entities()['entities'];cls.key=cls.catalog[0]['entity_id']
 def test_date_cutoff_no_later_observations(self):
  data=self.api.history(self.key,'2026-08-27');self.assertTrue(all(r['session_id'].startswith('20260827') for r in data['observations']));self.assertTrue(all(e['capture_date']<='2026-08-27' for e in data['events']))
 def test_selected_session_does_not_expose_earlier_state(self):
  full=self.api.history(self.key);last=full['observations'][-1]['session_id'];limited=self.api.history(self.key,last,[last]);self.assertTrue(all(r['session_id']==last for r in limited['observations']));self.assertEqual(limited['native_live_memory'],[]);self.assertTrue(all(e['visibility'] is None and e['displacement_m'] is None for e in limited['events']))
 def test_scope_cannot_escape(self):
  with self.assertRaises(ValueError):self.api.compare(self.key,'20260827_151638','20260911_151539',['20260827_151638'])
 def test_read_only_queries_and_restart(self):
  db=self.api.root/'memory.sqlite3';before=hashlib.sha256(db.read_bytes()).hexdigest();first=self.api.history(self.key);self.assertEqual(first,LifelongMemory().history(self.key));self.assertEqual(before,hashlib.sha256(db.read_bytes()).hexdigest())
 def test_unknown_object_does_not_become_identity(self):
  with self.assertRaises(ValueError):self.api.resolve('../../etc/passwd')
 def test_not_reobserved_never_disappeared(self):
  for e in self.catalog:
   data=self.api.history(e['entity_id'])
   if data['selected_session_status']!='observed':self.assertFalse(data['absence_confirmed'])
if __name__=='__main__':unittest.main()
