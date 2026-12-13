"""A native patrol projection hides provisional/background masks, not evidence."""
from copy import deepcopy
import unittest

from park_memory.raw_stream import apply_inspection_view


class RawInspectionViewTests(unittest.TestCase):
    def test_same_scope_for_map_list_and_current_frame_without_retroactive_live_names(self):
        def entity(eid, description, observed=True):
            return dict(entity_id=eid, category='other', description=description,
                        observed_this_run=observed)
        source = dict(state=dict(entities=[
            entity('bench', 'A wooden bench beside a tree.'),
            entity('person', 'A man wearing a white shirt.'),
            entity('tree', 'A green tree.'),
            entity('unknown', ''),
            entity('historical', 'A fire extinguisher.', False)],
            recent_events=[dict(entity_id='tree'), dict(entity_id='bench')], counts={}),
            latest_frame=dict(frame_id=42, observed_at=100., boxes=[
                dict(entity_id='bench', inspection_visible=True),
                dict(entity_id='person', semantic_status='awaiting_dam_description'),
                dict(entity_id='tree'), dict(entity_id='unknown')], points=[]))
        result = apply_inspection_view(deepcopy(source))
        self.assertEqual([e['entity_id'] for e in result['state']['entities']], ['bench', 'person'])
        self.assertEqual([e['entity_id'] for e in result['state']['recent_events']], ['bench'])
        self.assertEqual([a['entity_id'] for a in result['latest_frame']['boxes']], ['bench'])
        self.assertEqual(result['focus_policy']['counts']['entities'], dict(raw=4, visible=2, hidden=2))
        self.assertEqual(result['focus_policy']['counts']['annotations'], dict(raw=4, visible=1, hidden=3))
        self.assertEqual(result['latest_frame']['frame_id'], 42)
        self.assertEqual(len(source['state']['entities']), 5)


if __name__ == '__main__':
    unittest.main()
