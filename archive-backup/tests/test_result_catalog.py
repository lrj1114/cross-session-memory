from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sqlite3
import tempfile
import threading
import unittest
import xml.etree.ElementTree as ET

from park_memory.result_catalog import ResultCatalog
from park_memory.pipeline_content import STEPS, OVERVIEW


class ResultCatalogTests(unittest.TestCase):
    def test_separate_result_scopes_and_source_database_are_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);database=root/'history.sqlite3'
            with sqlite3.connect(database) as db:
                db.execute('CREATE TABLE entities(id TEXT)')
                db.executemany('INSERT INTO entities VALUES(?)',[('one',),('two',),('three',)])
            before=hashlib.sha256(database.read_bytes()).hexdigest()
            guide=root/'multi-session-20261031/technical-guide';guide.mkdir(parents=True)
            (guide/'unified-safety-data.json').write_text(json.dumps(dict(meta=dict(
                counts=dict(entities=1,observations=2),source_registry='older.sqlite3',coordinate_frame='shared'))))
            episodes=SimpleNamespace(lock=threading.RLock(),_load=lambda:None,database=str(database),runtime=root,
                sessions={'first':{},'second':{}},observations={'a':{},'b':{},'c':{},'d':{}},
                events=[dict(id='ordinary'),dict(id='transition-change')])
            comparison=SimpleNamespace(status=lambda:dict(duration=10,total_frames=100,session_id='second',runs=dict(new=dict(
                run_id='native',processed_frames=100,semantic_revisions=5,metrics=dict(fps=3.5,localized_frames=60)))),
                state=lambda at:dict(runs=dict(new=dict(counts=dict(entities=7),entity_groups=[{}]))),
                geometry_revision=dict(future_frames_used=True,report=dict(valid_frames=90,total_frames=100,missing_frames=list(range(10)))))
            catalog=ResultCatalog(comparison,episodes);data=catalog.summary()
            self.assertEqual(data['historical']['entities'],3)
            self.assertEqual(data['native_dam']['usable_records'],7)
            self.assertEqual(data['total_map']['counts']['entities'],1)
            self.assertFalse(data['total_map']['native_dam_merged'])
            self.assertEqual(data['geometry']['missing_frames'],10)
            self.assertEqual(data['historical']['change_candidates'],1)
            data['native_dam']['usable_records']=10000
            self.assertEqual(catalog.summary()['native_dam']['usable_records'],7)
            self.assertEqual(before,hashlib.sha256(database.read_bytes()).hexdigest())

    def test_downloadable_pipeline_and_interactive_details_cover_same_steps(self):
        root=Path(__file__).resolve().parents[1]
        svg=ET.parse(root/'docs/CURRENT_PIPELINE.svg')
        drawn={node.attrib['data-step'] for node in svg.iter() if 'data-step' in node.attrib}
        self.assertEqual(drawn,{step['id'] for step in OVERVIEW})
        rectangles=[node[0].attrib for node in svg.iter() if 'data-step' in node.attrib]
        self.assertEqual(len({r['x'] for r in rectangles}),1)
        self.assertEqual(OVERVIEW[-1]['state'],'pending')
        self.assertIn('第一期种子',OVERVIEW[-1]['method'])
        detail=ET.parse(root/'docs/CURRENT_PIPELINE_DETAILS.svg')
        self.assertEqual({n.attrib['data-step'] for n in detail.iter() if 'data-step' in n.attrib},{s['id'] for s in STEPS})
        byid={step['id']:step for step in STEPS}
        self.assertEqual(byid['retrospective']['kind'],'retrospective')
        self.assertIn('后续帧',byid['retrospective']['boundary'])
        self.assertIn('未',byid['map26']['boundary'])
        self.assertTrue(all(s['input'] and s['output'] and s['code'] and s['boundary'] for s in STEPS))


if __name__=='__main__':unittest.main()
