import unittest

from park_memory.entity_labels import classify_safety, presentation_fields


class EntityLabelTests(unittest.TestCase):
    def test_existing_description_names_preserve_identity_inputs(self):
        cases = [('A circular manhole cover with a textured surface.', '井盖'),
                 ('A traffic cone with black and yellow stripes.', '路锥'),
                 ('A rectangular license plate with a dark background.', '车牌'),
                 ('A metallic latch with a rectangular base plate.', '门闩'),
                 ('The curb cut is a sloped, concrete ramp.', '路缘坡道'),
                 ('A black, rectangular cushion with a smooth texture.', '坐垫')]
        for description, name in cases:
            entity = {'entity_id': 'same-id', 'category': 'other', 'description': description}
            self.assertEqual(presentation_fields(entity)['display_name'], name)
            self.assertEqual(entity['category'], 'other')
            self.assertEqual(entity['entity_id'], 'same-id')

    def test_subject_is_not_an_object_mentioned_later(self):
        for description in ('A poster depicting a person with a fire extinguisher.',
                            'A poster with a picture of a car.'):
            self.assertEqual(presentation_fields({'description': description})['display_category'], 'poster')
            self.assertFalse(classify_safety({'description': description})['safety_relevant'])
        self.assertEqual(presentation_fields({'description': 'A white handbag with a car-shaped clasp.'})['display_name'], '包')

    def test_no_invented_name_when_unknown(self):
        entity = {'category': 'other', 'description': 'A curved metallic structure.'}
        self.assertEqual(presentation_fields(entity)['display_name'], entity['description'])
        self.assertEqual(presentation_fields({})['display_name_source'], 'unknown')
        self.assertFalse(classify_safety(entity)['safety_relevant'])
        self.assertEqual(classify_safety({})['safety_priority'], 'pending_semantics')

    def test_safety_priority_and_deferred_background(self):
        for text in ('A fire extinguisher.', 'A traffic cone.', 'A staircase.', 'A man.', 'An electrical box.'):
            self.assertTrue(classify_safety({'description': text})['safety_relevant'], text)
        for text in ('A white handbag.', 'A rose.', 'A window.'):
            self.assertFalse(classify_safety({'description': text})['safety_relevant'], text)
        self.assertTrue(classify_safety({'description': 'A window.', 'attributes': {'damaged': True}})['safety_relevant'])

    def test_facility_patrol_does_not_prioritize_parts_or_scenery(self):
        for text in ('A vehicle wheel.', 'A black tire.', 'A taillight.',
                     'A clear blue sky.', 'A patch of green grass.',
                     'A white dashed line.', 'A rearview mirror.'):
            result = classify_safety({'description': text})
            self.assertFalse(result['safety_relevant'], text)
            self.assertEqual(result['safety_priority'], 'deferred', text)
        for text in ('A fire extinguisher.', 'A fire hydrant.', 'A fire hose cabinet.'):
            self.assertEqual(classify_safety({'description': text})['safety_priority'], 'critical', text)
        self.assertEqual(classify_safety({'description': 'A drainage grate.'})['safety_priority'], 'focus')
        self.assertEqual(classify_safety({'description': 'A white van.'})['safety_priority'], 'context')


if __name__ == '__main__':
    unittest.main()
