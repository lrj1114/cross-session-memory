import copy
import tempfile
from pathlib import Path
import sqlite3
import unittest

import numpy as np
from PIL import Image

from park_memory.static_campus_catalog import build_catalog
from park_memory.static_entity_merge import save_index


class CleanCampusCatalogTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.crop = self.folder/'clear.jpg'
        Image.new('RGB', (120, 140), 'orange').save(self.crop)

    def source(self, *specs):
        rows = [dict(id=oid, entity_id='entity-'+oid, source_id='source:'+oid,
            session_id=session, category=category, name_zh='旧模型标签',
            description='an old caption', first=100, last=110, shared_position=[x, 0., 0.],
            location=dict(quality='stable_local', coordinate_frame='shared:test'))
            for oid, session, category, x in specs]
        entities = [dict(id=r['entity_id'], name_zh=r['name_zh'], category=r['category'], observation_ids=[r['id']]) for r in rows]
        return dict(observations=rows, entities=entities, candidate_links={},
            meta=dict(coordinate_frame='shared:test', latest_session='s2', counts={}))

    def decisions(self, data, rejected=()):
        return dict(final_ready=True, policy='explicit test decisions', records=[dict(observation_id=r['id'],
            accepted=r['id'] not in rejected, reason_codes=['fragment'] if r['id'] in rejected else [],
            thumbnail_path=str(self.crop), source_frame=10, quality_score=.9,
            visual_subtype='cone', name_zh='交通锥') for r in data['observations']])

    def test_model_proposals_cannot_be_published_as_final_inventory(self):
        data = self.source(('proposal', 's1', '隔离与施工', 0))
        quality = self.decisions(data)
        quality['final_ready'] = False
        with self.assertRaises(ValueError):
            self.build(data, quality)

    def build(self, data, quality, facility=None):
        return build_catalog(data, quality, facility,
            features={r['source_id']: np.array([1., 0.]) for r in data['observations']},
            output_directory=self.folder/'published')

    def test_rejected_detections_are_absent_from_every_active_view_and_persisted(self):
        data = self.source(('clear', 's1', '隔离与施工', 0), ('fragment', 's2', '隔离与施工', 0))
        original = copy.deepcopy(data)
        result = self.build(data, self.decisions(data, rejected=['fragment']))
        self.assertEqual([o['id'] for o in result['observations']], ['clear'])
        self.assertEqual([e['id'] for e in result['entities']], ['entity-clear'])
        self.assertTrue(all('fragment' not in r['observation_entity'] for r in result['merge']['runs']))
        save_index(self.folder/'catalog.sqlite3', result)
        with sqlite3.connect(self.folder/'catalog.sqlite3') as db:
            self.assertEqual(db.execute('select id from observations').fetchall(), [('clear',)])
            self.assertEqual(db.execute('select observation_id from exclusions').fetchall(), [('fragment',)])
        self.assertEqual(data, original)

    def test_no_readable_thumbnail_means_no_independent_entity(self):
        data = self.source(('missing', 's1', '隔离与施工', 0))
        decisions = self.decisions(data)
        decisions['records'][0]['thumbnail_path'] = str(self.folder/'missing.jpg')
        result = self.build(data, decisions)
        self.assertEqual(result['entities'], [])
        self.assertEqual(result['catalog']['exclusions'][0]['reason_codes'], ['missing_or_unreadable_thumbnail'])

    def test_whole_entrance_is_one_entity_even_for_concurrent_panels_and_distant_frames(self):
        data = self.source(('leaf', 's1', '门与出入口', 0), ('frame', 's1', '门与出入口', 5), ('again', 's2', '门与出入口', 2))
        facility = dict(id='entrance', name_zh='起点门厅入口整体', observation_ids=['leaf', 'frame', 'again'],
            thumbnail_path=str(self.crop), position=[1, 0, 0])
        result = self.build(data, self.decisions(data, rejected=['leaf', 'frame', 'again']), facility)
        self.assertEqual(len(result['entities']), 1)
        for run in result['merge']['runs']:
            self.assertEqual(len(run['entities']), 1)
            entity = run['entities'][0]
            self.assertEqual(entity['id'], 'entrance')
            self.assertEqual(entity['session_count'], 2)
            self.assertEqual(len(entity['source_entity_ids']), 3)
            self.assertEqual(entity['position'], [1, 0, 0])
            self.assertEqual(entity['thumbnail']['kind'], 'reviewed_context_crop')

    def test_unverified_door_fragments_do_not_create_more_entrances(self):
        data = self.source(('door', 's1', '门与出入口', 25))
        result = self.build(data, self.decisions(data))
        self.assertEqual(result['observations'], [])
        self.assertEqual(result['catalog']['exclusions'][0]['reason_codes'], ['unverified_door_fragment'])

    def test_clear_visual_type_overrides_a_hallucinated_source_sign_category(self):
        data = self.source(('sign-label', 's1', '交通与警示标识', 0), ('cone-label', 's2', '隔离与施工', .1))
        quality = self.decisions(data)
        for decision in quality['records']:
            decision['derived_category'] = '隔离与施工'
        result = self.build(data, quality)
        run = next(r for r in result['merge']['runs'] if r['threshold'] == .82)
        self.assertEqual(len(run['entities']), 1)
        self.assertEqual(result['observations'][0]['original_category'], '交通与警示标识')
        self.assertEqual(result['observations'][0]['category'], '隔离与施工')

    def test_representative_is_best_clear_crop_and_does_not_follow_latest_time(self):
        data = self.source(('old-clear', 's1', '隔离与施工', 0), ('new-less-clear', 's2', '隔离与施工', .1))
        quality = self.decisions(data)
        quality['records'][0]['quality_score'] = .99
        quality['records'][1]['quality_score'] = .8
        result = self.build(data, quality)
        entity = next(r for r in result['merge']['runs'] if r['threshold'] == .82)['entities'][0]
        self.assertEqual(entity['representative_observation_id'], 'old-clear')

    def test_nearby_parking_numbers_keep_their_visually_read_identity(self):
        data = self.source(('bay-028', 's1', '交通与警示标识', 0), ('bay-029', 's2', '交通与警示标识', .1))
        quality = self.decisions(data)
        for row, number in zip(quality['records'], ['028', '029']):
            row.update(visual_subtype='parking-space-number', name_zh='停车位地面编号', visual_inscriptions=[number])
        result = self.build(data, quality)
        self.assertTrue(all(len(run['entities']) == 2 for run in result['merge']['runs']))

    def test_clear_small_sign_is_restored_without_merging_co_visible_neighbors(self):
        small = self.folder/'small-sign.jpg'
        Image.new('RGB', (39, 55), 'white').save(small)
        data = self.source(('left', 's1', '交通与警示标识', 0), ('right', 's2', '交通与警示标识', .1))
        quality = self.decisions(data)
        for row, slot in zip(quality['records'], ['left', 'right']):
            row.update(thumbnail_path=str(small), visual_subtype='freestanding-parking-warning',
                       scene='entrance', visual_instance_key=slot, name_zh='门口A字停车警示牌')
        result = self.build(data, quality)
        self.assertEqual(len(result['observations']), 2)
        self.assertTrue(all(len(run['entities']) == 2 for run in result['merge']['runs']))

    def test_explicitly_different_facilities_do_not_merge_by_similarity(self):
        data = self.source(('one', 's1', '门与出入口', 0), ('two', 's2', '门与出入口', .01))
        facilities = {'facilities': [dict(id='facility-'+i, name_zh=i, observation_ids=[i], thumbnail_path=str(self.crop)) for i in ('one', 'two')]}
        result = self.build(data, self.decisions(data), facilities)
        self.assertTrue(all(len(r['entities']) == 2 for r in result['merge']['runs']))


if __name__ == '__main__':
    unittest.main()
