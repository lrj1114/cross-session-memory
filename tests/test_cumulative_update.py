from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import numpy as np
from PIL import Image

from park_memory.cumulative_update import audit_baseline, build, digest, ro
from park_memory.online import OnlineMemory


class CumulativeUpdateTests(unittest.TestCase):
    def test_saved_observations_update_historical_entity_without_rewriting_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);folder=root/'online';folder.mkdir();native=folder/'run-fixture';native.mkdir()
            output=folder/'experiment';output.mkdir();runtime=root/'runtime';reg=runtime/'unified-registration-road-core-20261113';(reg/'joint').mkdir(parents=True)
            dataset=root/'rgbd';(dataset/'rgb').mkdir(parents=True);(dataset/'depth').mkdir()
            times=[300.,301.];(dataset/'timestamps.json').write_text(json.dumps(times));(dataset/'camera_info.json').write_text(json.dumps(dict(intrinsics=[[20,0,16],[0,20,12],[0,0,1]])))
            for i in range(2):
                np.save(dataset/'depth'/f'{i:06d}.npy',np.full((24,32),3.,np.float32))
                Image.fromarray(np.random.default_rng(i).integers(30,220,(24,32,3),dtype=np.uint8)).save(dataset/'rgb'/f'{i:06d}.png')
            sessions=['a','b'];query='c';h=hashlib.sha256()
            for sid in ['a','b','c']:
                p=reg/'joint'/(sid+'-poses.txt');np.savetxt(p,np.repeat(np.eye(4)[None],2,axis=0).reshape(-1,16));h.update((sid+digest(p)).encode())
            frame='offline_pose_replay:'+h.hexdigest()[:16]
            (reg/'input-manifest.json').write_text(json.dumps(dict(sessions={'c':dict(dataset=str(dataset))})))
            (folder/'manifest.json').write_text(json.dumps(dict(session_id=query,seed_sessions=sessions)))
            (folder/'raw-stream').mkdir();(folder/'raw-stream/config.json').write_text(json.dumps(dict(query_dataset=str(dataset))))
            with OnlineMemory(folder/'baseline.sqlite3',coordinate_frame=frame) as mem:
                for sid,t,pos in [('a',100.,[0,0,3]),('b',200.,[10,0,3])]:
                    mem.ingest(dict(session_id=sid,frame_id=0,timestamp=t,coordinate_frame=frame,localization={'status':'localized'},observations=[dict(track_id=sid,category='sign',description='black triangular parking sign',position=pos)],map_points=[pos]))
                prior=next(e for e in mem._entities.values() if e['first_session_id']=='a')
            source_session='c-run-fixture';(native/'status.json').write_text('{}')
            with OnlineMemory(native/'live.sqlite3',coordinate_frame='original') as mem:
                oid=None
                for i,t in enumerate(times):
                    ev=dict(camera_position=[0,0,3],frame_id=i,rgb_path=str(dataset/'rgb'/f'{i:06d}.png'))
                    d=mem.ingest(dict(session_id=source_session,frame_id=i,timestamp=t,coordinate_frame='original',localization={'status':'localized'},observations=[dict(track_id='track',category='unknown',description='',position=[0,0,3],evidence=ev)]))
                    if i==0:
                        oid=d['associations'][0]['observation_id']
                        mem.revise_semantics(source_session,'track','black triangular parking sign','sign',observed_at=t,available_at=300.5,evidence={**ev,'source_observation_id':oid})
                eid=mem.db.execute('SELECT entity_id FROM online_tracks WHERE session_id=?',(source_session,)).fetchone()[0]
                (output/'source-visible.json').write_text(json.dumps([dict(entity_id=eid,inspection_name='标志牌')]))
            report=build(folder,native,runtime,output)
            self.assertEqual(report['status'],'completed')
            self.assertEqual(report['baseline']['counts']['sessions'],2)
            self.assertEqual(report['after_counts']['sessions'],3)
            self.assertEqual(report['visible_outcomes'],{'reused_historical':1})
            self.assertEqual(report['visible_records'][0]['entity_id'],prior['entity_id'])
            self.assertTrue(report['sources_unchanged'])
            self.assertEqual(report['processed_frames'],2)
            self.assertTrue(report['map_cells_added']>0)
            with closing(ro(folder/'baseline.sqlite3')) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM online_sessions WHERE session_id LIKE 'c%'").fetchone()[0],0)
            with self.assertRaisesRegex(ValueError,'requested historical sessions'):
                audit_baseline(folder/'baseline.sqlite3',['a'],'c',300.)


if __name__=='__main__':unittest.main()
