import sqlite3
import tempfile
import unittest
from pathlib import Path
from park_memory.layers import MemoryLayers


class LayerContracts(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.m = MemoryLayers(Path(self.tmp.name)/'memory.db')
        self.m.append(dict(id='map1',kind='map',subject='session',available=20,
                           coordinate_frame='local',version='v1',status='candidate'))
        self.source('s1',10,20)

    def tearDown(self):
        self.m.close()
        self.tmp.cleanup()

    def source(self,sid,capture,available):
        return self.m.append(dict(id=sid,kind='source',subject='session',
                                 capture_start=capture,capture_end=capture,
                                 available=available,locator='raw:'+sid))

    def state(self,**changes):
        r=dict(id='r1',kind='state',subject='object1',available=20,
               field='location',value=[1,2,3],valid_interval=[10,10],
               status='candidate',source_ids=['s1'],previous_id=None,
               spatial=dict(map_id='map1',coordinate_frame='local'))
        r.update(changes)
        return r

    def test_offline_replay_does_not_leak_future_aggregate(self):
        self.assertEqual(self.m.working_window('session',15)['source_ids'],[])
        self.assertEqual(self.m.working_window('session',20)['source_ids'],['s1'])
        self.source('s2',21,22)
        w=self.m.working_window('session',22,limit=1,actions=[{'time':23,'action':'future'}])
        self.assertEqual(w['source_ids'],['s2'])
        self.assertEqual(w['omitted_sources'],1)
        self.assertEqual(w['action_history'],[])

    def test_revisions_preserve_history_and_reject_stale_writer(self):
        self.m.append(self.state())
        self.source('s2',30,30)
        self.m.append(self.state(id='r2',source_ids=['s2'],available=30,
                                 valid_interval=[30,30],previous_id='r1',value=[2,2,3]))
        self.assertEqual(len(self.m.entity_history('object1')['revisions']),2)
        self.assertEqual(len(self.m.entity_history('object1',25)['revisions']),1)
        with self.assertRaises(ValueError):
            self.m.append(self.state(id='r3',previous_id='r1',available=31))
        with self.assertRaises(sqlite3.IntegrityError):
            self.m.db.execute("DELETE FROM memory_records WHERE id='r1'")
        self.m.db.rollback()
        self.assertEqual(self.m.get('r1')['value'],[1,2,3])

    def test_write_rejection_is_atomic_and_frame_aware(self):
        for bad in [dict(spatial=dict(map_id='map1',coordinate_frame='shared')),
                    dict(source_ids=['unknown']),dict(available=15),
                    dict(valid_interval=[10,19]),dict(identity_confirmed=True)]:
            with self.assertRaises((KeyError,ValueError)):
                self.m.append(self.state(**bad))
            self.assertEqual(self.m.records('state'),[])
            self.assertEqual(self.m.db.execute('SELECT count(*) FROM memory_links').fetchone()[0],0)
        self.m.append(self.state())
        self.m.append(self.state())
        self.assertEqual(len(self.m.records('state')),1)
        with self.assertRaises(ValueError):
            self.m.append(self.state(value=[9,9,9]))

    def test_presence_cannot_silently_become_an_incident(self):
        self.m.append(self.state())
        e=dict(id='e1',kind='episode',subject='session',available=20,
               valid_interval=[10,10],source_ids=['s1'],participants=['object1'],
               status='candidate',episode_kind='presence',actions=[],outcome=None)
        for changes in [dict(outcome='accident'),dict(participants=['unknown']),
                        dict(safety_confirmed=True)]:
            with self.assertRaises(ValueError):self.m.append(dict(e,**changes))
        self.m.append(e)
        self.assertEqual(len(self.m.records('episode')),1)

    def test_action_and_state_commit_together_or_neither(self):
        self.m.append(self.state())
        e=dict(id='action1',kind='episode',subject='session',available=20,
               valid_interval=[10,10],source_ids=['s1'],participants=['object1'],
               status='candidate',episode_kind='action',actions=['pickup'],outcome=None)
        with self.assertRaises(ValueError):
            self.m.transition(e,self.state(id='r2',previous_id='stale'))
        self.assertEqual(self.m.records('episode'),[])
        self.m.transition(e,self.state(id='r2',previous_id='r1',value=[2,3,4]))
        self.assertEqual(self.m.get('r2')['transition_id'],'action1')

    def test_change_episode_requires_explicit_transition(self):
        self.m.append(self.state())
        event=dict(id='change1',kind='episode',subject='session',available=20,
                   valid_interval=[10,10],source_ids=['s1'],participants=['object1'],
                   status='candidate',episode_kind='change',actions=[],outcome=None)
        with self.assertRaises(ValueError):
            self.m.append(event)
        event['transition']={'type':'description_difference','status':'candidate','before':'a','after':'b'}
        self.m.append(event)
        self.assertEqual(self.m.get('change1')['episode_kind'],'change')


if __name__=='__main__':unittest.main()
