import unittest
from pipelines.news_feed_aggregation.validation import validate_mentions
from pipelines.news_feed_aggregation.compare_models import differences
from pipelines.news_feed_aggregation.event_dates import date_label


class PartialDateTests(unittest.TestCase):
    def check(self, evidence, *, city='mexico_city', published_date=None, **changes):
        mention = dict(event_type='mass_event', event_date=None, started_at=None,
                       ongoing=None, place_text='Centro', quote='Centro',
                       date_evidence=evidence, time_evidence=None)
        mention.update(changes)
        return validate_mentions({'status':'extracted', 'mentions':[mention]},
                                 'Evento: ' + evidence + ' Centro', city=city, published_date=published_date)

    def test_previous_calendar_month_uses_local_publication_date_without_inventing_day(self):
        for published, evidence, expected in [
            ('2026-11-12', 'el mes pasado', (2026, 10)),
            ('2026-01-12', 'el pasado mes', (2025, 12)),
            ('2026-02-01T03:00:00Z', 'el mes pasado', (2025, 12)),
        ]:
            with self.subTest(published=published):
                result = self.check(evidence, published_date=published)
                mention = result['mentions'][0]
                self.assertEqual((mention['event_year'], mention['event_month']), expected)
                self.assertEqual(mention['date_precision'], 'month')
                self.assertIsNone(mention['event_date'])
                self.assertIsNone(mention['event_day'])
                self.assertEqual(mention['date_evidence'], evidence)

    def test_previous_month_needs_publication_anchor_and_is_not_a_rolling_window(self):
        self.assertFalse(self.check('el mes pasado')['mentions'])
        self.assertFalse(self.check('durante el último mes', published_date='2026-11-12')['mentions'])
        self.assertFalse(self.check('el mes pasado', published_date='2026-11-12',
                                    event_month=9)['mentions'])

    def test_partial_precision_and_missing_components(self):
        for evidence, expected in [
            ('17 de noviembre', (None,11,17,'month_day')),
            ('noviembre de 2026', (2026,11,None,'month')),
            ('noviembre', (None,11,None,'month_only')),
            ('17. novembra', (None,11,17,'month_day')),
            ('новембар 2026', (2026,11,None,'month'))]:
            with self.subTest(evidence=evidence):
                result=self.check(evidence,city='belgrade' if '.' in evidence or 'нов' in evidence else 'mexico_city')
                m=result['mentions'][0]
                self.assertIsNone(m['event_date'])
                self.assertEqual(tuple(m[k] for k in ['event_year','event_month','event_day','date_precision']),expected)
                self.assertEqual(m['temporal_class'],'unknown')

    def test_no_month_invalid_day_and_ambiguous_dates_rejected(self):
        for evidence in ['este martes', '2026', '31 de febrero', 'noviembre y diciembre']:
            with self.subTest(evidence=evidence):
                self.assertFalse(self.check(evidence)['mentions'])

    def test_unknown_year_is_removed_from_legacy_full_date(self):
        m=self.check('17 de noviembre',event_date='2026-11-17',
                     started_at='2026-11-17T08:30:00-06:00')['mentions'][0]
        self.assertIsNone(m['event_date'])
        self.assertIsNone(m['started_at'])
        self.assertEqual(date_label(m),'????-11-17 (partial)')

    def test_downgrade_updates_explicit_components_and_preserves_original(self):
        m=self.check('el 14 de julio',event_date='2026-07-14',event_year=2026,
                     event_month=7,event_day=14,date_precision='day')['mentions'][0]
        self.assertIsNone(m['event_year'])
        self.assertIsNone(m['event_date'])
        self.assertEqual(m['date_precision'],'month_day')
        self.assertEqual(m['original_event_date'],'2026-07-14')
        self.assertEqual(m['original_date_components']['event_year'],2026)

    def test_known_component_conflict_is_not_hidden_by_downgrade(self):
        self.assertFalse(self.check('14 de julio',event_date='2026-07-14',
                                   event_month=8,event_year=2026,date_precision='day')['mentions'])

    def test_spanish_day_without_de_is_preserved(self):
        m=self.check('El 15 septiembre',event_date='2026-09-15',event_year=2026,
                     event_month=9,event_day=15,date_precision='day')['mentions'][0]
        self.assertEqual(m['event_day'],15)
        self.assertIsNone(m['event_year'])

    def test_conflicting_components_rejected(self):
        self.assertIsNone(self.check('17 de noviembre',event_year=2026)['mentions'][0]['event_year'])
        self.assertFalse(self.check('17 de noviembre',event_month=12)['mentions'])
        self.assertFalse(self.check('17 de noviembre',event_date='2026-11-18')['mentions'])

    def test_partial_dates_are_compared(self):
        left=self.check('noviembre')['mentions'][0]
        right=self.check('diciembre')['mentions'][0]
        diff=differences({'mentions':[left]},{'mentions':[right]})
        self.assertEqual(diff[0]['changed_fields'],['event_month'])

    def test_full_date_gets_components_for_legacy_response(self):
        m=self.check('17 de noviembre de 2026',event_date='2026-11-17')['mentions'][0]
        self.assertEqual(m['date_precision'],'day')
        self.assertEqual(m['event_year'],2026)

    def test_new_schema_fields_validate_together(self):
        m=self.check('noviembre de 2026',event_year=2026,event_month=11,
                     event_day=None,date_precision='month')['mentions'][0]
        self.assertIsNone(m['event_date'])
        normalized=self.check('noviembre',event_year=None,event_month=11,
                              event_day=1,date_precision='day')['mentions'][0]
        self.assertIsNone(normalized['event_day'])
        self.assertEqual(normalized['date_precision'],'month_only')
