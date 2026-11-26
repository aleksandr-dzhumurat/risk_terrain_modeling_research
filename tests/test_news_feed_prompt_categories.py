import unittest
from pathlib import Path

from pipelines.news_feed_aggregation.extraction_schema import FIELDS


class PromptCategoryTests(unittest.TestCase):
    def test_new_outputs_merge_blockade_into_mass_event(self):
        self.assertNotIn('blockade', FIELDS['event_type']['enum'])
        self.assertIn('mass_event', FIELDS['event_type']['enum'])
        root = Path(__file__).resolve().parents[1]
        for city in ['mexico_city', 'belgrade']:
            prompt = (root / 'pipelines/news_feed_aggregation/prompts' / (city + '.txt')).read_text()
            self.assertIn('ONE mass_event mention', prompt)
            self.assertNotIn('both supported mentions may be extracted separately', prompt)
