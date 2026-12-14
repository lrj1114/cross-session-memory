"""Full admission and a single entity identity across source and reviewed views."""
import json
import tempfile
import unittest
from pathlib import Path
from park_memory.adapters import entity_registry, load_daaam
from park_memory.core import asof_history, uid


class FullRegistryTests(unittest.TestCase):
    def test_explicit_review_joins_existing_history_without_inventing_object_id(self):
        raw=[{'id':s} for s in ['s:a','s:b','t:a','u:a']]
        previous=[{'observation_ids':['s:a','s:b']}]
        review={'id':'safe-old','entity_scope':'equipment_group',
                'association_status':'reviewed_local_match',
                'observations':[{'id':uid('obs',s)} for s in ['s:b','t:a']]}
        ids,meta=entity_registry(raw,previous,[review])
        self.assertEqual(ids['s:a'],ids['s:b'])
        self.assertEqual(ids['s:a'],ids['t:a'])
        self.assertNotEqual(ids['s:a'],ids['u:a'])
        self.assertTrue(ids['s:a'].startswith('entity-'))
        self.assertEqual(meta[ids['s:a']]['entity_scope'],'equipment_group')
        self.assertEqual(entity_registry(list(reversed(raw)),previous,[review])[0],ids)

    def test_unknown_review_reference_is_not_silently_dropped(self):
        review={'observations':[{'id':'missing'}]}
        with self.assertRaises(ValueError):entity_registry([{'id':'a'}],[],[review])

    def test_all_categories_and_missing_frame_records_survive_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);dataset=root/'dataset';dataset.mkdir()
            def write(path,value):
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(value))
            write(dataset/'timestamps.json',[10,11])
            write(root/'pose-repair-20261111/current-versions.json',{'s':{'dataset':str(dataset),'map_root':'map'}})
            write(root/'visual-review-20261111/s/map-evidence.json',
                  {'meta':{'dataset':str(dataset)},'objects':[],'regions':[],'camera':[]})
            rows=[]
            for i,(description,frames) in enumerate([('a bench',[0]),('a floor',[1]),('',[])]):
                rows.append({'id':f's:{i}','node_id':str(i),'session_id':'s','description':description,
                             'frame_ids':frames,'observation_timestamps':[10+f for f in frames],
                             'position_supported':True,'position_m':[0,0,0],'dimensions_m':[1,1,1],
                             'source_graph':'map/dsg.json'})
            memory=root/'entity-memory-20261112'
            write(memory/'all-source-observations.json',rows)
            write(memory/'observations.json',[])
            write(memory/'entities.json',{'entities':[]})
            write(memory/'verified-pairs.json',[])
            policy={'categories':{'seating':['bench']},'asset_categories':['seating'],'safety_observation_categories':[]}
            _,observations,_,_,provenance=load_daaam(root,policy)
            self.assertEqual(len(observations),3)
            self.assertEqual([r['category'] for r in observations],['seating','unclassified','unclassified'])
            self.assertEqual(provenance['excluded'],[])
            missing=observations[-1]
            for key in ('first','last','representative_frame','representative_time','rgb_path'):
                self.assertIsNone(missing[key])
            self.assertEqual(asof_history([missing],None),[missing])
            self.assertEqual(asof_history([missing],100),[])


if __name__=='__main__':unittest.main()
