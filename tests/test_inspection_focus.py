"""Patrol selection must not turn scene context into independent assets."""
import unittest

from park_memory.inspection_focus import inspection_fields, is_recordworthy_change


class InspectionFocusTests(unittest.TestCase):
    def row(self, description, category='unknown', **fields):
        return dict(description=description, category=category, **fields)

    def test_useful_whole_objects_survive_background_mentions(self):
        for description, kind in [
            ('A red fire extinguisher beside a tree.', 'fire_extinguisher'),
            ('A traffic cone with white stripes on the road.', 'traffic_cone'),
            ('A wooden bench with plants behind it.', 'bench'),
            ('A man wearing a white shirt next to a glass door.', 'person'),
            ('A dark-colored SUV with glossy windows and wheels.', 'vehicle'),
            ('A rectangular electrical junction box.', 'electrical_box'),
            ('A blue parking sign with a car icon.', 'sign'),
        ]:
            with self.subTest(description=description):
                fields = inspection_fields(self.row(description))
                self.assertTrue(fields['inspection_visible'])
                self.assertEqual(fields['inspection_category'], kind)

    def test_background_and_unnamed_masks_do_not_get_assets_or_english_fallbacks(self):
        for description in ['', 'The sky is bright blue.', 'A dense green bush with a bench behind it.',
                            'A white crosswalk line.', 'The road with traffic cones in the distance.',
                            'The floor has dark stripes.', 'A large window.', 'A smooth white platform.']:
            with self.subTest(description=description):
                self.assertFalse(inspection_fields(self.row(description))['inspection_visible'])
        self.assertFalse(inspection_fields(self.row('', 'person', attributes={
            'semantic_status': 'awaiting_dam_description'}))['inspection_visible'])

    def test_vehicle_parts_and_depictions_do_not_become_people_or_cars(self):
        for description in ['The car window is curved.', 'A silver car door with black trim.',
                            'A rectangular rear car window.', 'The brake light has a red lens.',
                            'A black tire with a wheel.', 'A poster depicting a man.',
                            'A pair of black trousers.', 'A shirt with a person pictured on it.']:
            with self.subTest(description=description):
                self.assertFalse(inspection_fields(self.row(description))['inspection_visible'])

    def test_measured_position_and_caption_changes_are_not_physical_findings(self):
        for kind in ['position_difference', 'description_difference', 'semantic_updated',
                     'attribute_difference:semantic_status', 'attribute_difference:track_id']:
            self.assertFalse(is_recordworthy_change(dict(type=kind, status='candidate', before='old', after='new')))
        self.assertTrue(is_recordworthy_change(dict(type='attribute_difference:blocked',
                        status='candidate', before=False, after=True)))
        event = dict(type='position_difference', status='confirmed', before=[0, 0, 0], after=[2, 0, 0])
        self.assertTrue(is_recordworthy_change(event, self.row('A wooden bench.')))
        self.assertFalse(is_recordworthy_change(event, self.row('A man wearing a white shirt.')))
        self.assertFalse(is_recordworthy_change(event, self.row('A wooden bench.', identity_status='quarantined')))
        self.assertFalse(is_recordworthy_change({**event, 'status': 'rejected'}))
        self.assertFalse(is_recordworthy_change({**event, 'after': [0, 0, 0]}))

    def test_only_person_source_masks_with_both_near_full_image_areas_are_rejected(self):
        full = dict(image_width=640, image_height=360, bbox=[7, 0, 638, 360], mask_area=223752)
        small = dict(image_width=640, image_height=360, bbox=[200, 50, 260, 250], mask_area=9000)
        person = self.row('A man wearing a white shirt.', evidence=small, semantic_source_evidence=full)
        fields = inspection_fields(person)
        self.assertFalse(fields['inspection_visible'])
        self.assertEqual(fields['inspection_reason'], 'invalid_person_mask')
        self.assertGreater(fields['inspection_quality']['mask_image_fraction'], .95)
        # The check belongs to the selected caption mask, not a drifting
        # current tracking box, and requires both area conditions.
        for source in [small, {**full, 'mask_area': 9000}, {**small, 'mask_area': 223752}]:
            with self.subTest(source=source):
                self.assertTrue(inspection_fields({**person, 'evidence': full,
                    'semantic_source_evidence': source})['inspection_visible'])
        self.assertTrue(inspection_fields(self.row('A wooden bench.', evidence=full))['inspection_visible'])


if __name__ == '__main__':
    unittest.main()
