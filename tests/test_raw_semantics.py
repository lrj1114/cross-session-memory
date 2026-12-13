"""Late captions update their exact track, keep source evidence, and stay causal."""
from copy import deepcopy
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from park_memory.raw_stream import process_rgbd, save_image, RawStreamManager
from park_memory.raw_semantics import RawSemanticBridge
from park_memory.online import OnlineMemory
from test_raw_stream import FakeTracker

class NativePerception:
    def process(self,rgb,frame_id,timestamp,**kwargs):
        return dict(frame_id=frame_id,timestamp=timestamp,semantic_backend='daaam_native_dam',
            observations=[dict(track_id='daaam-1',category='unknown',description='',position=[0,0,2],
                attributes={'semantic_status':'awaiting_dam_description'},evidence={'bbox':[5.,6.,15.,18.]})],
            native_tracks=[{'track_id':'daaam-1'}])

class RawSemanticTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.images=self.root/'evidence';self.images.mkdir()
        self.memory=OnlineMemory(self.root/'memory.sqlite3',coordinate_frame='first-map');self.addCleanup(self.memory.close)
        self.rgb=np.full((48,64,3),127,np.uint8);self.k=np.array([[50,0,32],[0,50,24],[0,0,1.]])
        self.stream=SimpleNamespace(submit=lambda *args:True,poll=lambda:[],stats={})
        self.bridge=RawSemanticBridge(self.stream,self.memory,'current',self.images,image_saver=save_image)
        self.frame(0,100.)

    def frame(self,frame,timestamp):
        return process_rgbd(self.memory,FakeTracker(np.eye(4).tolist()),NativePerception(),self.rgb,
            np.full((48,64),2.,np.float32),self.k,timestamp,frame,'current',self.images,semantic_bridge=self.bridge)

    def update(self,**kwargs):
        return dict(track_id='daaam-1',frame_id=0,observed_at=100.,description='A red wooden bench.',
            source_rgb=self.rgb.copy(),bbox=[5.,6.,15.,18.],**kwargs)

    def test_late_caption_updates_only_semantics_and_keeps_observations_immutable(self):
        before=deepcopy(self.memory.snapshot())
        result=self.bridge.apply([self.update()],101.)[0]
        self.assertTrue(result['current_applied'])
        eid=result['entity_id'];history=self.memory.history(eid)
        self.assertEqual(history['entity']['category'],'bench')
        self.assertEqual(history['entity']['attributes']['semantic_status'],'dam_description_unverified')
        self.assertEqual(history['entity']['position'],[0.,0.,2.])
        self.assertEqual(history['observations'][0]['description'],'')
        self.assertEqual(history['observations'][0]['timestamp'],100.)
        self.assertEqual(self.memory.snapshot()['counts']['observations'],before['counts']['observations'])
        self.assertEqual([e['type'] for e in result['events']],['semantic_updated'])
        self.assertEqual(history['semantic_revisions'][0]['evidence']['frame_id'],0)

    def test_carry_forward_does_not_retime_caption_or_mark_model_lifecycle_as_change(self):
        result=self.bridge.apply([self.update()],101.)[0]
        next_frame=self.frame(10,102.)
        self.assertEqual(next_frame['delta']['associations'][0]['entity_id'],result['entity_id'])
        entity=self.memory.history(result['entity_id'])['entity']
        self.assertEqual(entity['semantic_observed_at'],100.)
        self.assertEqual(entity['semantic_available_at'],101.)
        self.assertFalse(any('difference' in e['type'] for e in next_frame['delta']['events']))

    def test_live_unknown_regions_stay_internal_until_relevant_description_returns(self):
        first = self.frame(1, 100.1)
        self.assertEqual(first['latest_frame']['boxes'], [])
        self.assertTrue(first['packet']['observations'])
        self.bridge.apply([self.update()], 101.)
        named = self.frame(2, 102.)
        self.assertEqual(len(named['latest_frame']['boxes']), 1)
        self.assertEqual(named['latest_frame']['boxes'][0]['inspection_category'], 'bench')
        self.assertEqual(named['latest_frame']['frame_id'], 2)

    def test_live_background_descriptions_do_not_publish_regions_as_assets(self):
        update = self.update()
        update['description'] = 'A green tree with dense leaves.'
        self.bridge.apply([update], 101.)
        frame = self.frame(2, 102.)
        self.assertEqual(frame['latest_frame']['boxes'], [])
        self.assertEqual(frame['packet']['observations'][0]['description'], update['description'])

    def test_bad_whole_image_person_caption_keeps_source_quality_when_carried_forward(self):
        class WholeImagePerception(NativePerception):
            def process(inner, *args, **kwargs):
                result = super().process(*args, **kwargs)
                result['observations'][0]['evidence']['bbox'] = [0., 0., 64., 48.]
                return result
        process_rgbd(self.memory, FakeTracker(np.eye(4).tolist()), WholeImagePerception(), self.rgb,
            np.full((48,64),2.,np.float32), self.k, 102., 3, 'current', self.images,
            semantic_bridge=self.bridge)
        update = self.update(metadata={'mask_area':3000})
        update.update(frame_id=3, observed_at=102., bbox=[0.,0.,64.,48.],
                      description='A man in a white shirt.')
        self.bridge.apply([update], 103.)
        current = self.frame(4, 104.)
        self.assertEqual(current['latest_frame']['boxes'], [])
        self.assertEqual(current['packet']['observations'][0]['evidence']['semantic_source_evidence']['mask_area'], 3000)
        self.assertEqual(current['packet']['observations'][0]['description'], update['description'])

    def test_retried_caption_is_idempotent_and_keeps_first_availability(self):
        first=self.bridge.apply([self.update()],101.)[0]
        retry=self.bridge.apply([self.update()],102.)[0]
        self.assertEqual(retry['status'],'duplicate')
        self.assertEqual(retry['revision_id'],first['revision_id'])
        self.assertEqual(self.bridge.labels['daaam-1']['available_at'],101.)
        self.assertEqual(self.memory.db.execute('SELECT count(*) FROM online_semantic_revisions').fetchone()[0],1)

    def test_future_wrong_image_wrong_box_and_unknown_track_are_rejected(self):
        invalid=[]
        future=self.update();future['observed_at']=105.;invalid.append(future)
        wrong=self.update();wrong['source_rgb']=np.zeros_like(self.rgb);invalid.append(wrong)
        wrong=self.update();wrong['bbox']=[1,2,3,4];invalid.append(wrong)
        wrong=self.update();wrong['track_id']='daaam-2';invalid.append(wrong)
        self.assertEqual(self.bridge.apply(invalid,101.),[])
        self.assertEqual(self.bridge.rejected,4)
        self.assertEqual(self.memory.db.execute('SELECT count(*) FROM online_semantic_revisions').fetchone()[0],0)

    def test_delayed_older_caption_remains_history_without_overwriting_newer(self):
        self.frame(10,102.)
        newer=self.update();newer.update(frame_id=10,observed_at=102.,description='A blue wooden bench.')
        first=self.bridge.apply([newer],103.)[0]
        result=self.bridge.apply([self.update()],104.)[0]
        self.assertFalse(result['current_applied'])
        self.assertEqual(self.memory.history(first['entity_id'])['entity']['description'],'A blue wooden bench.')
        self.assertEqual(self.bridge.labels['daaam-1']['description'],'A blue wooden bench.')

    def test_raw_history_exposes_caption_source_image_and_two_times(self):
        result=self.bridge.apply([self.update()],101.)[0]
        manager=RawStreamManager(self.root);manager.folder.mkdir()
        # Use a separate read-only manager against the fixture database.
        run=manager.folder/'run-test';run.mkdir()
        import json,sqlite3
        with sqlite3.connect(run/'live.sqlite3') as target:self.memory.db.backup(target)
        (manager.folder/'current.json').write_text(json.dumps({'run_id':'run-test'}))
        evidence=manager.folder/'evidence';evidence.mkdir()
        for path in self.images.iterdir():(evidence/path.name).write_bytes(path.read_bytes())
        history=manager.history(result['entity_id']);revision=history['semantic_revisions'][0]
        self.assertEqual(revision['observed_at'],100.)
        self.assertEqual(revision['available_at'],101.)
        self.assertEqual(revision['overlay_frame']['frame_id'],0)
        self.assertEqual(revision['overlay_frame']['boxes'][0]['bbox_xyxy'],[5.,6.,15.,18.])
