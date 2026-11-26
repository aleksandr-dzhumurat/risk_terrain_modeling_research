import unittest
from pipelines.news_feed_aggregation.validation import validate_mentions
from pipelines.news_feed_aggregation.event_geography import outside_city_place


class BatchFollowupTests(unittest.TestCase):
    def check(self, evidence, day, *, status='extracted', place='Santa Fe', year=None):
        m=dict(event_type='mass_event',event_date=None,event_year=year,event_month=11,
               event_day=day,date_precision='month_day' if year is None else 'day',
               started_at=None,ongoing=None,place_text=place,quote='marcha en '+place,
               date_evidence=evidence,time_evidence=None)
        return validate_mentions({'status':status,'mentions':[m],'relevance_reason':None},
                                 'Evento: '+evidence+'. marcha en '+place)

    def test_range_start_and_interior_are_supported_without_inventing_year(self):
        for day in [13,14,15]:
            m=self.check('del 13 al 15 de noviembre',day)['mentions'][0]
            self.assertEqual(m['event_day'],day)
            self.assertIsNone(m['event_year'])
        self.assertFalse(self.check('del 13 al 15 de noviembre',16)['mentions'])

    def test_coordinated_days_do_not_imply_every_intermediate_day(self):
        for day in [14,16]:
            self.assertTrue(self.check('sábado 14 y lunes 16 de noviembre',day)['mentions'])
        self.assertFalse(self.check('sábado 14 y lunes 16 de noviembre',15)['mentions'])

    def test_explicit_range_year_supports_full_date(self):
        m=self.check('del 13 al 15 de noviembre de 2026',13,year=2026)['mentions'][0]
        self.assertEqual(m['event_date'],'2026-11-13')

    def test_inconsistent_status_does_not_bypass_mention_validation(self):
        result=self.check('13 de noviembre',13,status='insufficient_evidence')
        self.assertEqual(len(result['mentions']),1)
        self.assertEqual(result['original_status'],'insufficient_evidence')
        self.assertTrue(result['envelope_warnings'])
        result=self.check('sin fecha',13,status='insufficient_evidence')
        self.assertFalse(result['mentions'])
        self.assertTrue(result['rejected_mentions'])

    def test_outside_city_is_not_inferred_from_article_or_street_names(self):
        result=self.check('13 de noviembre',13,place='Ecatepec')
        self.assertIn('place_outside_city',result['rejected_mentions'][0]['reason_codes'])
        for place in ['avenida Michoacán, colonia Hipódromo', 'calle Ecatepec', 'Santa Fe']:
            self.assertFalse(outside_city_place(place,'mexico_city'))
        self.assertTrue(outside_city_place('Novi Sad','belgrade'))

    def test_not_relevant_with_mentions_is_not_silently_reclassified(self):
        with self.assertRaisesRegex(ValueError,'status_contradicts_mentions'):
            self.check('13 de noviembre',13,status='not_relevant')

    def test_no_api_date_components_are_normalized_from_evidence(self):
        result=self.check('13 de noviembre',13,year=2026)
        m=result['mentions'][0]
        self.assertIsNone(m['event_year'])
        self.assertEqual(m['date_precision'],'month_day')
        self.assertEqual(m['original_date_components']['event_year'],2026)
