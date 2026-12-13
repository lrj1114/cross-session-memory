from copy import deepcopy
import tempfile
import unittest
from park_memory.description_translations import DescriptionTranslations


class DescriptionTranslationTests(unittest.TestCase):
    def test_background_translation_is_deduplicated_and_persistent(self):
        calls=[]
        def translate(text):
            calls.append(text);return '一个红色路锥。'
        with tempfile.TemporaryDirectory() as folder:
            service=DescriptionTranslations(folder,translate=translate)
            for _ in range(5):service.lookup('A red traffic cone.')
            service.queue.join()
            self.assertEqual(calls,['A red traffic cone.'])
            self.assertEqual(service.lookup('A red traffic cone.')['description_zh'],'一个红色路锥。')
            reopened=DescriptionTranslations(folder,translate=lambda _:self.fail('cached text should not be translated again'))
            self.assertEqual(reopened.lookup('A red traffic cone.')['translation_status'],'ready')

    def test_history_keeps_source_ids_timestamps_and_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            service=DescriptionTranslations(folder,translate=lambda text:'黑白相间的路锥。')
            service.put('A black and white cone.','黑白相间的路锥。')
            original=dict(entity=dict(entity_id='entity',description='A black and white cone.'),observations=[dict(
                observation_id='old-frame',timestamp=100,description='A black and white cone.',evidence=dict(rgb_path='old.png'))])
            result=service.decorate(deepcopy(original))
            self.assertEqual(result['observations'][0]['description'],original['observations'][0]['description'])
            self.assertEqual(result['observations'][0]['evidence'],dict(rgb_path='old.png'))
            self.assertEqual(result['observations'][0]['timestamp'],100)
            self.assertEqual(result['observations'][0]['description_zh'],'黑白相间的路锥。')
            self.assertFalse(result['translations_pending'])

    def test_failure_keeps_original_available_and_stops_pending(self):
        def fail(text):raise ConnectionError('model unavailable')
        with tempfile.TemporaryDirectory() as folder:
            service=DescriptionTranslations(folder,translate=fail)
            service.lookup('A chair.');service.queue.join()
            self.assertEqual(service.lookup('A chair.')['translation_status'],'unavailable')
            self.assertEqual(service.lookup('原始中文')['description_zh'],'原始中文')
