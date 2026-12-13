import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
import numpy as np
from PIL import Image
from park_memory.episode_history import EpisodeHistory


class EpisodeHistoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name);self.runtime=self.root/'runtime';self.runtime.mkdir()
        self.dataset=self.runtime/'dataset'
        for sub in ['pose','depth','rgb']:(self.dataset/sub).mkdir(parents=True,exist_ok=True)
        poses=np.repeat(np.eye(4)[None],3,axis=0);poses[:,0,3]=[0,2,4]
        np.savetxt(self.dataset/'pose/poses.txt',poses.reshape(-1,4));(self.dataset/'timestamps.json').write_text('[100,101,102]')
        (self.dataset/'camera_info.json').write_text(json.dumps(dict(intrinsics=[[20,0,15],[0,20,10],[0,0,1]],width=30)))
        for i in range(3):
            np.save(self.dataset/'depth'/f'{i:06d}.npy',np.ones((20,30),dtype=np.float32));Image.new('RGB',(30,20),(i*80,100,20)).save(self.dataset/'rgb'/f'{i:06d}.png')
        self.db=self.runtime/'memory.sqlite3'
        with sqlite3.connect(self.db) as c:
            for t in ['sessions','observations','events','change_events']:c.execute('CREATE TABLE '+t+'(payload TEXT)')
            self.s=dict(id='first',first=100.,last=102.,frames=3,dataset=str(self.dataset),map_root='native-map',coordinate_frame='map:first')
            self.o=dict(id='obs',session_id='first',entity_id='entity-a',category='barrier',description='a traffic cone',first=100.,last=101.,position=[1,2,3],rgb_path=str(self.dataset/'rgb/000001.png'))
            self.e=dict(id='transition-change',session_id='first',start=100.,end=101.,type='native_motion',status='candidate',observation_ids=['obs'])
            for t,r in [('sessions',self.s),('observations',self.o),('events',self.e),('change_events',self.e)]:c.execute('INSERT INTO '+t+' VALUES(?)',(json.dumps(r),))
        (self.runtime/'park-memory-current.json').write_text(json.dumps(dict(database='memory.sqlite3')))
        self.h=EpisodeHistory(self.root/'output',self.runtime)

    def tearDown(self):self.tmp.cleanup()

    def test_time_gate_dedup_and_source_database_unchanged(self):
        before=hashlib.sha256(self.db.read_bytes()).hexdigest()
        self.assertEqual(self.h.catalog()['sessions'][0]['events'],1)
        self.assertEqual(self.h.state('first',.5)['objects'],[])
        end=self.h.state('first',1.)
        self.assertEqual(len(end['objects']),1);self.assertEqual(len(end['events']),1)
        self.assertEqual(end['frame_id'],1);self.assertEqual(end['objects'][0]['available_at'],102.)
        self.assertEqual(self.h.state('first',1.,mode='available')['objects'],[])
        self.assertEqual(len(self.h.state('first',2.,mode='available')['objects']),1)
        self.assertEqual(before,hashlib.sha256(self.db.read_bytes()).hexdigest())
        with self.assertRaises(KeyError):self.h.state('../other',0.)
        with self.assertRaises(ValueError):self.h.state('first',float('nan'))
        with self.assertRaises(ValueError):self.h.frame_resource('first',-1)

    def test_progressive_geometry_cannot_draw_future_source_frames(self):
        first,fp=self.h.geometry('first',0)
        full,bp=self.h.geometry('first',2)
        rewind,rp=self.h.geometry('first',0)
        self.assertEqual(first['last_source_frame'],0);self.assertEqual(full['last_source_frame'],2)
        self.assertEqual(first['sampled_frames'],1);self.assertEqual(full['sampled_frames'],3)
        self.assertEqual(first['bounds'],full['bounds']);self.assertEqual(rewind,first)
        early=np.asarray(Image.open(fp));late=np.asarray(Image.open(bp));self.assertLess(np.count_nonzero(early[:,:,3]),np.count_nonzero(late[:,:,3]))
        self.assertEqual(fp,rp)

    def test_merge_baseline_excludes_current_and_future_recordings(self):
        with sqlite3.connect(self.db) as db:
            db.execute('CREATE TABLE location_audits(observation_id TEXT,payload TEXT)')
            for sid,first,last in [('previous',90.,92.),('future',110.,112.)]:
                session={**self.s,'id':sid,'first':first,'last':last}
                obs={**self.o,'id':sid+'-obs','entity_id':sid+'-entity','session_id':sid,'first':first,'last':last}
                db.execute('INSERT INTO sessions VALUES(?)',(json.dumps(session),))
                db.execute('INSERT INTO observations VALUES(?)',(json.dumps(obs),))
                db.execute('INSERT INTO location_audits VALUES(?,?)',(obs['id'],json.dumps(dict(shared_position=[1,2,3]))))
        state=self.h.state('first',1.)
        self.assertEqual(state['prior_memory']['sessions'],1)
        self.assertEqual(state['prior_memory']['observations'],1)
        self.assertEqual(sum(c['count'] for c in state['prior_memory']['cells']),1)

if __name__=='__main__':unittest.main()
