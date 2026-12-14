import unittest
from park_memory.entity_groups import build_groups, project_group


def observation(eid,frame,x,box=None,category='traffic_cone',session='s'):
    return dict(entity_id=eid,observation_id=eid+'-'+str(frame),frame_id=frame,timestamp=100+frame,
        session_id=session,category=category,position=[x,0,0],coordinate_frame='map:s',
        evidence=dict(bbox=box or [x*50,0,x*50+20,40],sha256='a'*64))


class EntityGroupsTests(unittest.TestCase):
    def test_count_comes_from_coframe_boxes_not_accumulated_tracks(self):
        rows=[observation('a',0,0),observation('b',0,1),observation('a',1,0),observation('c',1,1)]
        g=build_groups(rows)[0]
        self.assertEqual((g['member_count'],g['record_count']),(2,3))
        self.assertFalse(g['physical_identity_confirmed'])
        early=project_group(g,100)
        self.assertEqual(early['member_entity_ids'],['a','b'])
        self.assertEqual(early['last_seen'],100)

    def test_no_group_without_same_frame_nearby_distinct_boxes(self):
        cases=[
            [observation('a',0,0),observation('b',1,1)],
            [observation('a',0,0),observation('b',0,10)],
            [observation('a',0,0),observation('b',0,1,box=[0,0,20,40])],
            [observation('a',0,0),observation('b',0,1,session='other')],
        ]
        for rows in cases:self.assertEqual(build_groups(rows),[])

    def test_fire_extinguishers_can_have_group_and_individual_members(self):
        g=build_groups([observation('a',0,0,category='fire_extinguisher'),observation('b',0,1,category='fire_extinguisher')])[0]
        self.assertEqual((g['name'],g['member_count']),('灭火器组',2))
        self.assertIsNone(project_group(g,99))

    def test_overall_box_and_cone_parts_cannot_inflate_count(self):
        large=observation('large',0,0,box=[0,0,500,300])
        little=observation('little',0,1,box=[20,20,40,60])
        self.assertEqual(build_groups([large,little]),[])
        for description in ['A series of traffic cones.','A black traffic cone base.']:
            large=observation('a',0,0);large['description']=description
            self.assertEqual(build_groups([large,observation('b',0,1)]),[])


if __name__=='__main__':unittest.main()
