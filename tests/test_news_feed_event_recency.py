import unittest
from pipelines.news_feed_aggregation.validation import validate_mentions


class EventRecencyTests(unittest.TestCase):
    def check(self, evidence, ref='2026-11-26', city='mexico_city'):
        mention = dict(event_type='mass_event', event_date=None, started_at=None,
            ongoing=None, place_text='Centro', quote='Centro',
            date_evidence=evidence, time_evidence=None)
        return validate_mentions(dict(status='extracted', mentions=[mention]),
            'Evento Centro: ' + evidence, reference_date=ref, city=city)

    def test_year_month_without_day(self):
        for evidence, city in [('septiembre de 2026','mexico_city'), ('septembar 2026','belgrade')]:
            result = self.check(evidence, city=city)
            self.assertEqual(len(result['mentions']), 1)
            item = result['mentions'][0]
            self.assertEqual(item['date_precision'], 'month')
            self.assertIsNone(item['event_day'])
            self.assertIsNone(item['event_date'])

    def test_cutoff_month_and_old_month(self):
        self.assertTrue(self.check('noviembre de 2025')['mentions'])
        result = self.check('octubre de 2025')
        self.assertIn('event_older_than_12_months', result['rejected_mentions'][0]['reason_codes'])
        self.assertFalse(self.check('septiembre de 2007')['mentions'])

    def test_exact_cutoff_and_unknown_year(self):
        self.assertTrue(self.check('26 de noviembre de 2025')['mentions'])
        self.assertFalse(self.check('25 de noviembre de 2025')['mentions'])
        result = self.check('noviembre')
        self.assertIn('event_recency_unverifiable_without_year', result['rejected_mentions'][0]['reason_codes'])

    def test_leap_day_anchor(self):
        self.assertTrue(self.check('28 de febrero de 2023', ref='2024-02-29')['mentions'])
        self.assertFalse(self.check('27 de febrero de 2023', ref='2024-02-29')['mentions'])
