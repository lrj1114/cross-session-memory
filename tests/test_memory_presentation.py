import io
from pathlib import Path
import tempfile
import unittest
from PIL import Image
from park_memory.evidence_thumbnail import encode_thumbnail
from park_memory.memory_presentation import event_presentation, observation_segments


class MemoryPresentationTests(unittest.TestCase):
    def test_frame_gaps_do_not_create_new_memories_but_separate_visits_do(self):
        rows=[dict(observation_id=str(i),frame_id=i,timestamp=t,source_time_s=t-100,
                   description_source_frame_id=2) for i,t in [(1,100.),(2,100.2),(4,100.4),(20,103.)]]
        groups=observation_segments(rows)
        self.assertEqual(len(groups),2)
        self.assertEqual(groups[0]['frame_count'],3)
        self.assertEqual(groups[0]['representative_observation_id'],'2')
        self.assertAlmostEqual(groups[0]['duration_s'],.4)
        self.assertEqual(groups[1]['frame_count'],1)

    def test_sighting_is_not_presented_as_behavior_or_physical_change(self):
        person=dict(category='person',description='a person wearing a white shirt')
        e=event_presentation(dict(type='person_observation',label='人员活动线索'),[person])
        self.assertEqual(e['display_kind'],'ordinary_observation')
        self.assertEqual(e['display_title'],'看到行人')
        self.assertNotIn('活动',e['display_title'])
        cone=event_presentation(dict(type='barrier_observation'),[dict(category='barrier',description='a traffic cone')])
        self.assertIn('路锥',cone['display_title'])
        self.assertIn('单张',cone['evidence_explanation'])

    def test_motion_measurement_remains_unverified(self):
        e=event_presentation(dict(id='transition-a',type='native_motion',reason='可能误跟踪'),[])
        self.assertEqual(e['display_status'],'变化待核实')
        self.assertIn('误跟踪',e['evidence_explanation'])

    def test_thumbnail_is_target_crop_and_rejects_invalid_coordinates(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'image.png';im=Image.new('RGB',(200,100),'blue')
            im.paste('red',(60,20,100,80));im.save(p)
            crop=Image.open(io.BytesIO(encode_thumbnail(p,[62,22,98,78])))
            self.assertLessEqual(crop.width,144);self.assertLessEqual(crop.height,108)
            r,g,b=crop.getpixel((crop.width//2,crop.height//2));self.assertGreater(r,200);self.assertLess(b,40)
            for box in ([0,0,float('nan'),2],[5,5,1,1],[300,200,330,230]):
                with self.subTest(box=box),self.assertRaises(ValueError):encode_thumbnail(p,box)


if __name__=='__main__':unittest.main()
