import gzip
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from park_memory.replay_changes import ReplayChanges, is_change
from park_memory.online import _id


class ChangePresentationTests(unittest.TestCase):
    def test_observation_and_identity_events_do_not_imply_changes(self):
        base = dict(session_id='current', before='a', after='b', status='observed')
        for kind in ('first_observed','reobserved','identity_linked','identity_quarantined'):
            self.assertFalse(is_change({**base,'type':kind},'current'))
        self.assertTrue(is_change({**base,'type':'description_difference'},'current'))
        self.assertFalse(is_change({**base,'type':'description_difference','after':'a'},'current'))
        self.assertFalse(is_change({**base,'type':'moved','session_id':'old'},'current'))
        self.assertFalse(is_change({**base,'type':'moved','status':'rejected'},'current'))

    def test_time_gating_removes_old_and_future_entities_and_changes(self):
        index = ReplayChanges.__new__(ReplayChanges)
        index.session='current';index.start=100;index.markers=[];index.times=[]
        event=dict(event_id='change',entity_id='seen',session_id='current',type='position_difference',before=[0,0],after=[1,0],timestamp=105,status='candidate')
        index.events={'seen':[event]}
        state=dict(entities=[dict(entity_id='old',last_session_id='old'),dict(entity_id='seen',last_session_id='current')],replay=dict(time=3,active_entity_ids=[]))
        before=index.decorate(state)
        self.assertEqual([e['entity_id'] for e in before['entities']],['seen'])
        self.assertFalse(before['entities'][0]['has_change'])
        after=index.decorate({**state,'replay':dict(time=6,active_entity_ids=[])})
        self.assertEqual(after['replay']['change_entity_ids'],['seen'])
        self.assertEqual(after['entities'][0]['change_status'],'candidate')
        self.assertFalse(index.decorate(state)['entities'][0]['has_change'])

    def test_deferred_sighting_is_not_promoted_to_persistent_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            archive=Path(directory)/'saved.sqlite3'
            with sqlite3.connect(archive) as db:
                db.execute('CREATE TABLE histories (data BLOB)')
            controller=SimpleNamespace(manifest=dict(session_id='current',start_timestamp=100),packets=[dict(
                session_id='current',frame_id=1,timestamp=105,localization=dict(status='localized'),
                observations=[dict(category='chair',description='chair',position=[1,2,3])])],
                overlay=SimpleNamespace(history_frame=lambda *args,**kwargs:None))
            index=ReplayChanges(archive,controller)
            self.assertEqual(len(index.decorate(dict(entities=[],replay=dict(time=4)))['entities']),0)
            result=index.decorate(dict(entities=[],replay=dict(time=5)))
            entity=result['entities'][0]
            self.assertTrue(entity['entity_id'].startswith('observation-'))
            self.assertIsNone(entity['position'])
            self.assertEqual(entity['reported_position'],[1,2,3])
            self.assertEqual(index.history(entity['entity_id'])['history_scope'],'current_video_unassociated_observation')
