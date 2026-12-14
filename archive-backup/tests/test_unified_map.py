import json
from pathlib import Path
import tempfile
import unittest
from park_memory.unified_map import classify, curation_inputs, reviewed_selection

class SafetySelectionTests(unittest.TestCase):
    def test_person_mentions_vehicle_does_not_become_a_vehicle(self):
        category,name,_=classify({'category':'person','description':'A person beside a red car.'})
        self.assertEqual((category,name),('人员','人员'))

    def test_vehicle_door_does_not_become_entrance(self):
        self.assertIsNone(classify({'category':'door','description':'A black car door with silver trim.'}))
        self.assertEqual(classify({'category':'door','description':'A red entrance door.'})[0],'门与出入口')

    def test_generic_advertising_is_not_a_warning_sign(self):
        self.assertIsNone(classify({'category':'sign','description':'A poster with a singer and text.'}))
        self.assertEqual(classify({'category':'sign','description':'A blue parking sign with a car icon.'})[0],'交通与警示标识')

    def test_single_word_substrings_do_not_create_vehicles(self):
        self.assertEqual(classify({'category':'vehicle','description':'A silver caravan.'})[1],'车辆')

    def test_missing_explicit_quality_file_cannot_publish_unfiltered_objects(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                curation_inputs(folder, quality_decisions=Path(folder)/'typo.json')

    def test_previously_cleaned_map_cannot_silently_lose_quality_filter(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'unified-safety-data.json').write_text(json.dumps({'merge': {'quality': {'version': 'curated'}}}))
            with self.assertRaises(FileNotFoundError):
                curation_inputs(root)

    def test_existing_facility_definitions_are_required_for_rebuild(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'unified-safety-data.json').write_text(json.dumps({'merge': {'quality': {'version': 'curated'}},
                'catalog': {'facility_definitions': [{'id': 'whole-entrance'}]}}))
            (root/'unified-quality-decisions.json').write_text('{}')
            (root/'unified-safety-appearance.npz').touch()
            with self.assertRaises(FileNotFoundError):
                curation_inputs(root)
            (root/'unified-facility-definition.json').write_text('{}')
            self.assertTrue(all(p.is_file() for p in curation_inputs(root)))

    def test_only_source_backed_review_can_bypass_caption_keyword_gate(self):
        import hashlib
        from PIL import Image
        with tempfile.TemporaryDirectory() as folder:
            image = Path(folder)/'source.png'
            Image.new('RGB',(40,50),'black').save(image)
            observation = dict(id='obs',source_id='source',category='sign',
                description='a black triangular a-frame signboard',samples=[{'frame':241}])
            self.assertIsNone(classify(observation))
            review = dict(observation_id='obs',source_id='source',accepted=True,
                derived_category='交通与警示标识',name_zh='A字牌',description_zh='原帧中的独立牌',
                inventory_admission=dict(source_id='source',source_frame=241,source_rgb=str(image),
                    source_rgb_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),thumbnail_bbox=[1,1,39,49]))
            self.assertEqual(reviewed_selection(observation,review)[0],'交通与警示标识')
            review['accepted']=False
            self.assertIsNone(reviewed_selection(observation,review))
            review['accepted']=True
            review['inventory_admission']['source_frame']=999
            with self.assertRaisesRegex(ValueError,'outside'):
                reviewed_selection(observation,review)
            review['inventory_admission']['source_frame']=241
            review['inventory_admission']['source_rgb_sha256']='wrong'
            with self.assertRaisesRegex(ValueError,'hash'):
                reviewed_selection(observation,review)
            review['inventory_admission']['source_rgb_sha256']=hashlib.sha256(image.read_bytes()).hexdigest()
            review['source_id']='another-object'
            with self.assertRaisesRegex(ValueError,'different source'):
                reviewed_selection(observation,review)

    def test_rebuild_cannot_discard_persistent_equipment_groups(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'unified-safety-data.json').write_text(json.dumps({'catalog': {
                'equipment_group_definitions': [{'id':'storage'}]}}))
            definition = root/'unified-facility-definition.json'
            definition.write_text(json.dumps({'facilities':[]}))
            with self.assertRaisesRegex(ValueError,'discard'):
                curation_inputs(root)
            definition.write_text(json.dumps({'equipment_groups':[{'id':'storage'}]}))
            self.assertEqual(curation_inputs(root)[1],definition)

if __name__=='__main__':unittest.main()
