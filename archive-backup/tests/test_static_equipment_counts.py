"""Storage identity and quantity evidence remain separate from detection counts."""
import hashlib
import tempfile
from pathlib import Path
import unittest
from PIL import Image
from park_memory.static_equipment_counts import count_attributes
from park_memory.static_campus_catalog import build_catalog


class StorageQuantityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(); self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name); self.image = self.root/'frame.jpg'
        Image.new('RGB', (80, 80), 'red').save(self.image)
        self.rows = {key: dict(id=key, entity_id='entity-'+key, source_id=key,
            session_id=session, first=at, last=at+10, category='消防设施', name_zh='灭火器',
            shared_position=[x, 0, 0], location={'quality':'stable_local'})
            for key, session, at, x in [('one','s1',100,0),('part','s1',100,8),('two','s2',200,.1)]}
        self.group = dict(id='storage', name_zh='门口灭火器存放组', category='消防设施',
            observation_ids=list(self.rows), thumbnail_path=str(self.image), position=[0,0,0],
            count_observations=[self.fact('one',3), self.fact('two',2)])

    def fact(self, oid, value, status='lower_bound'):
        return dict(observation_id=oid, observed_at=self.rows[oid]['first']+1,
            value=value, status=status, source_frame=1, complete_group_visible=False,
            source_rgb=str(self.image), source_rgb_sha256=hashlib.sha256(self.image.read_bytes()).hexdigest(),
            marked_centers=[[n+1,20] for n in range(value)])

    def attrs(self):
        return count_attributes(self.group, self.rows, self.root, lambda *a,**k: {})

    def test_lower_bounds_are_not_summed_across_frames_or_periods(self):
        self.group['count_observations'].append(self.fact('part',1))
        result = self.attrs()
        self.assertEqual(result['member_count'],2)
        self.assertEqual(result['member_count_status'],'lower_bound')
        self.assertIsNone(result['member_count_max'])
        self.assertEqual(result['count_by_session']['s1']['value'],3)

    def test_later_unmeasured_period_is_unknown_instead_of_zero_or_carried_count(self):
        self.rows['later'] = dict(self.rows['two'], id='later', session_id='s3', first=300,last=310)
        self.group['observation_ids'].append('later')
        result=self.attrs()
        self.assertIsNone(result['member_count'])
        self.assertEqual(result['member_count_status'],'unknown')

    def test_zero_is_valid_and_outranks_unknown(self):
        self.group['count_observations']=[self.fact('two',0,'unknown'),self.fact('two',0)]
        self.assertEqual(self.attrs()['member_count'],0)

    def test_partial_view_cannot_claim_exact_total(self):
        self.group['count_observations'][0]['status']='exact'
        with self.assertRaisesRegex(ValueError,'partial view'):self.attrs()

    def test_count_needs_distinct_visible_marks_and_original_image_hash(self):
        self.group['count_observations'][0]['marked_centers']=[[1,1]]*3
        with self.assertRaisesRegex(ValueError,'distinct image mark'):self.attrs()
        self.group['count_observations'][0]=self.fact('one',3)
        self.group['count_observations'][0]['source_rgb_sha256']='wrong'
        with self.assertRaisesRegex(ValueError,'hash'):self.attrs()

    def test_group_survives_all_merge_thresholds_and_keeps_other_fire_site_separate(self):
        cabinet=dict(self.rows['two'],id='cabinet',entity_id='cabinet',source_id='cabinet')
        rows=list(self.rows.values())+[cabinet]
        source=dict(observations=rows,entities=[dict(id=r['entity_id'],observation_ids=[r['id']]) for r in rows],
            candidate_links={},meta={'counts':{},'latest_session':'s2'})
        quality=dict(final_ready=True,records=[dict(observation_id=r['id'],accepted=r['id']=='cabinet',
            thumbnail_path=str(self.image), name_zh='消防箱') for r in rows])
        result=build_catalog(source,quality,{'equipment_groups':[self.group]},features={},output_directory=self.root/'out')
        for run in result['merge']['runs']:
            groups=[e for e in run['entities'] if e['entity_scope']=='equipment_group']
            self.assertEqual(len(groups),1)
            group=groups[0]
            self.assertEqual(group['session_count'],2)
            self.assertEqual(group['member_count'],2)
            self.assertEqual(set(group['observation_ids']),set(self.rows))
            self.assertEqual(len(run['entities']),2)

if __name__=='__main__':unittest.main()
