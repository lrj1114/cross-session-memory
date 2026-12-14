import json, tempfile, unittest, sqlite3
from pathlib import Path
from park_memory.core import ChangeEvidence, classify_change, asof_history, rank_memory, episode_groups, uid
from park_memory.events import safety_decision
from park_memory.store import Store,dump
from park_memory.query import review_event
from park_memory.registration import audit_registration

class EvidenceRules(unittest.TestCase):
    def setUp(self):self.policy={'unchanged_distance_m':.15,'moved_distance_m':.6}
    def test_missing_detection_is_unknown(self):
        self.assertEqual(classify_change(ChangeEvidence(negative_observation=True),self.policy)[0],'not_observed_unknown')
    def test_same_coordinates_in_different_maps_not_change(self):
        self.assertEqual(classify_change(ChangeEvidence(distance_m=0,uncertainty_m=0),self.policy)[0],'reobserved_unresolved')
    def test_identity_uncertainty_preserved(self):
        e=ChangeEvidence(False,True,True,False,False,.02,.03)
        self.assertEqual(classify_change(e,self.policy)[0],'position_consistent_candidate')
    def test_movement_threshold_requires_lower_bound(self):
        e=ChangeEvidence(True,True,True,False,False,.65,.2)
        self.assertEqual(classify_change(e,self.policy)[0],'reobserved_unresolved')
    def test_explicit_absence_evidence(self):
        e=ChangeEvidence(True,True,True,True,True)
        self.assertEqual(classify_change(e,self.policy)[0],'absence_supported')
    def test_cutoff_removes_future_frames_and_crop(self):
        r={'id':'o','first':1.,'last':3.,'samples':[{'frame':0,'time':1.},{'frame':1,'time':3.}],'representative_time':3.,'crop_path':'later.jpg'}
        history=asof_history([r],2.)
        self.assertEqual(history[0]['last'],1.);self.assertIsNone(history[0]['crop_path']);self.assertEqual(len(history[0]['samples']),1)
        self.assertEqual(asof_history([r],0.),[])
    def test_episode_large_gaps_not_filled(self):
        groups=episode_groups([{'id':'a','time':0},{'id':'b','time':20}],2,20);self.assertEqual(len(groups),2)
    def test_hazard_needs_verified_zone(self):
        self.assertEqual(safety_decision('blocked_exit',{'persistent_obstruction':True})['status'],'insufficient_evidence')
    def test_budget_and_old_ids(self):
        rows=[{'id':str(i),'entity_id':'e','first':i,'last':i,'description':'same sign','safety_relevant':False,'quality':.5} for i in range(20)]
        memory=rank_memory(rows,3);self.assertEqual(sum(v['tier']=='hot' for v in memory.values()),3);self.assertEqual(len(memory),20)
        self.assertEqual(uid('entity','source'),uid('entity','source'))
    def test_sparse_alignment_rejected(self):
        rows=audit_registration(['a','b','c'],[],{},dict(minimum_independent_objects=3,minimum_spatial_span_m=10,maximum_heldout_error_m=.3))
        self.assertEqual(len(rows),3);self.assertFalse(any(r['accepted'] for r in rows))
    def test_idempotency_and_foreign_key(self):
        with tempfile.TemporaryDirectory() as root:
            db=Store(Path(root)/'memory.sqlite3');db.upsert('sessions','id,payload',('s','{}'));db.upsert('sessions','id,payload',('s','{}'))
            self.assertEqual(db.db.execute('SELECT count(*) FROM sessions').fetchone()[0],1)
            with self.assertRaises(sqlite3.IntegrityError):db.upsert('observations','id,entity_id,session_id,first,last,payload',('o','missing','s',0,1,'{}'))
            db.close()
    def test_review_rejects_unrelated_evidence(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'memory.sqlite3';db=Store(path);db.upsert('sessions','id,payload',('s','{}'))
            db.upsert('events','id,session_id,start,end,type,status,payload',('e','s',0,1,'observation','candidate',dump({'observation_ids':['real-observation']})));db.close()
            with self.assertRaises(ValueError):review_event(path,'e','reviewer',['fabricated'],'confirmed')
            review_event(path,'e','reviewer',['real-observation'],'uncertain')
            con=sqlite3.connect(path);self.assertEqual(con.execute('SELECT count(*) FROM reviews').fetchone()[0],1);con.close()

if __name__=='__main__':unittest.main()
