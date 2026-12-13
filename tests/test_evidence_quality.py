import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from park_memory.evidence_quality import assess_crop, assess_evidence
from park_memory.online import OnlineMemory


class EvidenceQualityTests(unittest.TestCase):
    def test_black_tiny_and_sliver_are_rejected_but_dark_detailed_crop_survives(self):
        black=np.zeros((360,640,3),np.uint8)
        self.assertIn('dark_low_information',assess_crop(black,[50,50,100,100])['reasons'])
        self.assertIn('insufficient_resolution',assess_crop(black,[583,113,600,125])['reasons'])
        self.assertIn('thin_fragment',assess_crop(black,[50,50,53,200])['reasons'])
        detailed=black.copy();detailed[:,::2]=80
        self.assertEqual(assess_crop(detailed,[0,0,100,100])['status'],'accepted')

    def test_invalid_box_and_missing_source_are_different(self):
        rgb=np.full((360,640,3),120,np.uint8)
        for box in ([float('nan'),0,20,20],[30,0,20,20],[700,0,720,20]):
            self.assertEqual(assess_crop(rgb,box)['reasons'],['invalid_box'])
        self.assertEqual(assess_evidence(dict(rgb_path='/missing',bbox=[0,0,20,20]))['status'],'unassessed')

    def test_resolution_scaled_decision(self):
        for scale in (1,2):
            rgb=np.full((360*scale,640*scale,3),120,np.uint8)
            self.assertEqual(assess_crop(rgb,[0,0,17*scale,12*scale])['status'],'rejected')
            self.assertEqual(assess_crop(rgb,[0,0,30*scale,30*scale])['status'],'accepted')

    def test_bad_good_bad_track_has_one_usable_entity_and_two_audit_records(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            for name,value in [('dark',0),('good',120)]:
                Image.new('RGB',(640,360),(value,)*3).save(folder/(name+'.png'))
            with OnlineMemory(folder/'memory.sqlite3') as memory:
                def ingest(frame,name):
                    return memory.ingest(dict(session_id='s',frame_id=frame,timestamp=100+frame,
                        localization=dict(status='localized'),observations=[dict(track_id='one',category='sign',
                        description='A rectangular sign.',position=[1,2,3],evidence=dict(
                            rgb_path=str(folder/(name+'.png')),bbox=[20,20,80,80],bbox_format='xyxy'))]))
                a=ingest(0,'dark');self.assertEqual(a['created_entity_ids'],[])
                b=ingest(1,'good');self.assertEqual(len(b['created_entity_ids']),1)
                before=memory.snapshot()['entities']
                c=ingest(2,'dark');self.assertEqual(c['events'],[])
                self.assertEqual(before,memory.snapshot()['entities'])
                self.assertEqual(memory.snapshot()['counts']['deferred_observations'],2)
                data=[json.loads(r[0]) for r in memory.db.execute('SELECT data FROM online_deferred_observations')]
                self.assertTrue(all(r['evidence']['evidence_quality']['status']=='rejected' for r in data))


if __name__=='__main__':unittest.main()
