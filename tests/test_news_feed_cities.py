import unittest
from datetime import date
from pipelines.news_feed_aggregation.validation import date_supported, publication_day, validate_mentions
from pipelines.news_feed_aggregation.extract import city_prompt
from pipelines.news_feed_aggregation.cities import CITIES, layer_root


class CityTests(unittest.TestCase):
    def test_city_dates_and_dst(self):
        self.assertTrue(date_supported(date(2026,11,17), '17. novembra 2026.', None, 'belgrade'))
        self.assertTrue(date_supported(date(2026,11,17), '17. новембра 2026.', None, 'belgrade'))
        self.assertTrue(date_supported(date(2026,11,17), '17.11.2026.', None, 'belgrade'))
        self.assertEqual(publication_day('2026-07-01T23:30:00Z', 'belgrade'), date(2026,7,2))
        self.assertFalse(date_supported(date(2026,11,17), '17 de noviembre 2026', None, 'belgrade'))

    def test_serbian_arrest_evidence(self):
        text='У Београду је 17. новембра 2026. ухапшен осумњичени.'
        mention={'event_type':'arrest','event_date':'2026-11-17','started_at':None,'ongoing':None,
                 'place_text':'Београду','quote':text,'date_evidence':'17. новембра 2026.','time_evidence':None}
        result=validate_mentions({'status':'extracted','mentions':[mention]},text,city='belgrade')
        self.assertEqual(len(result['mentions']),1)

    def test_prompts_and_paths_are_separate(self):
        self.assertIn('Europe/Belgrade',city_prompt('belgrade'))
        self.assertNotIn('America/Mexico_City',city_prompt('belgrade'))
        self.assertIn('America/Mexico_City',city_prompt('mexico_city'))
        self.assertNotEqual(layer_root('silver','belgrade'),layer_root('silver','mexico_city'))
