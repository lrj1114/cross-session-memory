"""Memory retrieval must not turn source matches or retrieval edges into identity."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from park_memory.entity_history import EntityHistory
from park_memory.episode_history import EpisodeHistory


class EntityHistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.dataset = self.root/'dataset'
        for name in ('rgb','pose'):
            (self.dataset/name).mkdir(parents=True)
        for i in range(3):
            Image.new('RGB',(30,20),(i*40,80,60)).save(self.dataset/'rgb'/f'{i:06d}.png')
        (self.dataset/'timestamps.json').write_text('[100,101,102]')
        (self.dataset/'camera_info.json').write_text(json.dumps(dict(intrinsics=[[10,0,15],[0,10,10],[0,0,1]])))
        np.savetxt(self.dataset/'pose/poses.txt',np.repeat(np.eye(4)[None],3,axis=0).reshape(-1,4))
        self.db = self.root/'memory.sqlite3'
        samples = [dict(frame=i,time=100.+i) for i in range(3)]
        self.anchor = dict(id='obs-anchor',entity_id='entity-anchor',session_id='current',category='sign',
            description='A triangular sign.',first=100.,last=102.,position=[0,0,3],samples=samples,
            representative_frame=1,rgb_path=str(self.dataset/'rgb/000001.png'),identity_confirmed=False)
        self.other = {**self.anchor,'id':'obs-other','entity_id':'entity-other','session_id':'earlier','first':90.,'last':92.}
        self.transitive = {**self.other,'id':'obs-transitive','entity_id':'entity-transitive'}
        with sqlite3.connect(self.db) as c:
            c.executescript('CREATE TABLE sessions(payload TEXT); CREATE TABLE observations(id TEXT,payload TEXT);'
                'CREATE TABLE events(payload TEXT); CREATE TABLE entities(id TEXT,payload TEXT);'
                'CREATE TABLE changes(entity_id TEXT,payload TEXT);'
                'CREATE TABLE identity_candidates(source_id TEXT,target_id TEXT,payload TEXT);')
            for sid,first in [('earlier',90.),('current',100.)]:
                c.execute('INSERT INTO sessions VALUES(?)',(json.dumps(dict(id=sid,first=first,last=first+2,dataset=str(self.dataset))),))
            for o in (self.anchor,self.other,self.transitive):
                c.execute('INSERT INTO observations VALUES(?,?)',(o['id'],json.dumps(o)))
                c.execute('INSERT INTO entities VALUES(?,?)',(o['entity_id'],json.dumps(dict(identity_confirmed=False))))
            for a,b in [('obs-anchor','obs-other'),('obs-other','obs-transitive')]:
                c.execute('INSERT INTO identity_candidates VALUES(?,?,?)',(a,b,json.dumps(dict(id=a+'-'+b,source_id=a,target_id=b,status='candidate',image_cosine=None))))
            for oid in ['obs-anchor','obs-other','obs-transitive']:
                c.execute('INSERT INTO events VALUES(?)',(json.dumps(dict(id='event-'+oid,session_id='current' if oid=='obs-anchor' else 'earlier',type='sign_observation',start=100.,end=102.,observation_ids=[oid])),))
            c.execute('INSERT INTO changes VALUES(?,?)',('entity-anchor',json.dumps(dict(id='first-anchor',status='first_observed',start=100.,end=100.,target_observation_id='obs-anchor'))))
        (self.root/'park-memory-current.json').write_text(json.dumps(dict(database='memory.sqlite3')))
        self.history = dict(run_id='run',entity=dict(description='a triangular sign.'),
            observations=[dict(frame_id=str(i),timestamp=100.+i,evidence=dict(bbox_format='xyxy',bbox=[12,7,18,13])) for i in range(3)],
            events=[dict(event_id='current-event',type='semantic_updated',timestamp=105.,observed_at=101.,
                         available_at=105.,evidence=dict(completed_wall_at=200.))])
        comparison = SimpleNamespace(history=lambda run,eid:deepcopy(self.history),lock=threading.RLock(),
            config=dict(source_dataset=str(self.dataset)),session='current')
        self.memory = EntityHistory(EpisodeHistory(self.root/'out',self.root),comparison)

    def tearDown(self):
        self.tmp.cleanup()

    def replay(self):
        self.memory.cache.clear()
        return self.memory.replay('new','selected')

    def test_exact_source_correspondence_preserves_candidate_and_event_boundaries(self):
        before = hashlib.sha256(self.db.read_bytes()).hexdigest()
        r = self.replay()
        self.assertEqual(r['source_bridge']['status'],'source_correspondence')
        self.assertEqual(r['anchor']['id'],'obs-anchor')
        self.assertFalse(r['physical_identity_confirmed'])
        self.assertEqual([o['id'] for o in r['confirmed_history']],['obs-anchor'])
        self.assertEqual([c['observation']['id'] for c in r['unverified_candidates']],['obs-other'])
        self.assertEqual(r['counts']['confirmed_cross_episode_sessions'],0)
        self.assertEqual({e['id'] for e in r['events']},{'event-obs-anchor','first-anchor','current-event'})
        self.assertTrue(all(not e['physical_change_confirmed'] for e in r['events']))
        semantic=next(e for e in r['events'] if e['id']=='current-event')
        self.assertEqual((semantic['start'],semantic['available_at'],semantic['model_completed_wall_at']),(101.,105.,200.))
        self.assertEqual(before,hashlib.sha256(self.db.read_bytes()).hexdigest())

    def test_timestamp_or_caption_mismatch_cannot_inherit_historical_events(self):
        original = deepcopy(self.history)
        for field in ('timestamp','frame_id','caption'):
            with self.subTest(field=field):
                self.history = deepcopy(original)
                if field=='caption':self.history['entity']['description']='A different sign.'
                elif field=='frame_id':self.history['observations'][0]['frame_id']='10'
                else:self.history['observations'][0]['timestamp']+=.000001
                r=self.replay()
                self.assertIsNone(r['anchor'])
                self.assertEqual(r['unverified_candidates'],[])
                self.assertEqual([e['id'] for e in r['events']],['current-event'])

    def test_same_picture_different_object_box_is_not_a_source_match(self):
        for row in self.history['observations']:row['evidence']['bbox']=[1,1,5,5]
        self.assertEqual(self.replay()['source_bridge']['status'],'unmatched')

    def test_duplicate_source_signatures_are_ambiguous(self):
        with sqlite3.connect(self.db) as c:
            duplicate={**self.anchor,'id':'obs-duplicate'}
            c.execute('INSERT INTO observations VALUES(?,?)',(duplicate['id'],json.dumps(duplicate)))
        r=self.replay()
        self.assertEqual(r['source_bridge']['status'],'ambiguous')
        self.assertEqual(r['confirmed_history'],[])

    def test_frame_bytes_must_match_not_just_names(self):
        other=self.root/'other.png';Image.new('RGB',(30,20),'yellow').save(other)
        with sqlite3.connect(self.db) as c:
            self.anchor['rgb_path']=str(other)
            c.execute('UPDATE observations SET payload=? WHERE id=?',(json.dumps(self.anchor),'obs-anchor'))
        self.assertEqual(self.replay()['source_bridge']['status'],'unmatched')

    def test_archive_entry_can_be_opened_independently(self):
        r=self.memory.archive('obs-other')
        self.assertEqual(r['anchor']['id'],'obs-other')
        self.assertIsNone(r['source_bridge'])
        self.assertEqual([e['id'] for e in r['events']],['event-obs-other'])
        self.assertIn('observation=obs-other',r['anchor']['archive_url'])
        with self.assertRaises(KeyError):self.memory.archive('../unknown')


if __name__=='__main__':unittest.main()
