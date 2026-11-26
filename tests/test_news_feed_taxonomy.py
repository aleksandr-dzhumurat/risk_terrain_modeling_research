import unittest
from pipelines.news_feed_aggregation.taxonomy import EVENT_TYPES
from pipelines.news_feed_aggregation.extraction_schema import SCHEMA
from pipelines.news_feed_aggregation.extract import city_prompt
from pipelines.news_feed_aggregation.compare_models import differences
from pipelines.news_feed_aggregation.validation import validate_mentions


class TaxonomyTests(unittest.TestCase):
    def test_all_legacy_mass_event_labels_share_one_type(self):
        for label in ['protest', 'riot', 'strike', 'blockade', 'mass_event']:
            with self.subTest(label=label):
                mention = {'event_type': label, 'event_date': '2026-11-17',
                           'started_at': None, 'ongoing': None, 'place_text': 'Santa Fe',
                           'quote': 'manifestación en Santa Fe',
                           'date_evidence': '17 de noviembre de 2026', 'time_evidence': None}
                result = validate_mentions({'status': 'extracted', 'mentions': [mention]},
                    'El 17 de noviembre de 2026 hubo manifestación en Santa Fe')
                self.assertEqual(result['mentions'][0]['event_type'], 'mass_event')
                self.assertEqual(mention['event_type'], label)
                self.assertFalse(differences({'mentions': [mention]},
                    {'mentions': [dict(mention, event_type='mass_event')]}))

    def test_schema_has_only_canonical_events(self):
        values=SCHEMA['properties']['mentions']['items']['properties']['event_type']['enum']
        self.assertEqual(set(values),EVENT_TYPES)
        self.assertNotIn('protest',values)

    def test_both_prompts_merge_category(self):
        for city in ['mexico_city','belgrade']:
            prompt=city_prompt(city)
            self.assertNotIn('looting, protest,',prompt)
            self.assertIn('no separate protest, riot, strike or blockade',prompt)

    def test_legacy_alias_validates_and_compares_as_mass_event(self):
        mention={'event_type':'protest','event_date':'2026-11-17','started_at':None,'ongoing':None,
                 'place_text':'Santa Fe','quote':'manifestación en Santa Fe',
                 'date_evidence':'17 de noviembre de 2026','time_evidence':None}
        result=validate_mentions({'status':'extracted','mentions':[mention]},'El 17 de noviembre de 2026 hubo manifestación en Santa Fe')
        self.assertEqual(result['mentions'][0]['event_type'],'mass_event')
        self.assertEqual(mention['event_type'],'protest')
        self.assertFalse(differences({'mentions':[mention]},{'mentions':[dict(mention,event_type='mass_event')]}))
