import unittest

from pipelines.news_feed_aggregation.event_dates import partial_date
from pipelines.news_feed_aggregation.validation import validate_mentions
from pipelines.news_feed_aggregation.source_quality import review_reasons, source_quality


class RecallFixTests(unittest.TestCase):
    def test_three_day_list_preserves_first_day_and_excludes_unlisted_days(self):
        for day in [5,6,7]:
            parts=partial_date('shows: 5, 6 y 7 de noviembre','mexico_city',day)
            self.assertEqual(parts['event_day'],day)
            self.assertIsNone(parts['event_year'])
        self.assertIsNone(partial_date('5, 7 y 9 de noviembre','mexico_city',6))

    def test_repeated_month_range_and_invalid_boundaries(self):
        parts=partial_date('arrancó desde el pasado 3 de octubre y podrá visitarse hasta el 25 de octubre',
                           'mexico_city',3)
        self.assertEqual(parts['event_day'],3)
        self.assertIsNone(partial_date('3 de octubre hasta el 25 de noviembre','mexico_city',3))
        self.assertIsNone(partial_date('30 de febrero al 31 de febrero','mexico_city',30))

    def test_only_added_outer_quotes_are_removed(self):
        m=dict(event_type='mass_event',event_date=None,event_year=None,event_month=11,event_day=12,
               date_precision='month_day',started_at=None,ongoing=None,place_text='Centro Cultural Carranza',
               quote='Jueves 12 de noviembre a las 18:00 horas en el Centro Cultural Carranza',
               date_evidence='“Jueves 12 de noviembre a las 18:00 horas en el Centro Cultural Carranza”',
               time_evidence='“a las 18:00 horas”')
        text='Mariachitón | '+m['quote']
        v=validate_mentions({'status':'extracted','mentions':[m]},text)
        clean=v['mentions'][0]
        self.assertEqual(clean['date_evidence'],m['quote'])
        self.assertEqual(clean['original_date_evidence'],m['date_evidence'])
        self.assertEqual(m['date_evidence'][0],'“')
        bad=dict(m,date_evidence='“Jueves 12 ... en el Centro Cultural Carranza”')
        v=validate_mentions({'status':'extracted','mentions':[bad]},text)
        self.assertIn('date_evidence_not_in_source',v['rejected_mentions'][0]['reason_codes'])

    def test_programme_and_partial_calendar_are_flagged(self):
        text=('Programa completo de conciertos del festival.\n'
              'Concierto | Miércoles 11 de noviembre en Plaza\n'
              'Festival | Jueves 12 de noviembre en Teatro\n'
              'Concierto | Viernes 13 de noviembre en Centro')
        quality=source_quality(text,'https://example.org/news')
        self.assertEqual(quality['content_kind'],'event_calendar')
        row=dict(source_content_kind='event_calendar',status='extracted',mentions=[{}],
                 rejected_mentions=[{}],calendar_items_hint=3)
        self.assertIn('event_calendar_mentions_rejected',review_reasons(row,text,'mexico_city'))
        row['rejected_mentions']=[]
        self.assertIn('event_calendar_possible_omissions',review_reasons(row,text,'mexico_city'))

    def test_short_blockade_classification_gets_review_without_synthetic_events(self):
        row={'status':'not_relevant','mentions':[]}
        reasons=review_reasons(row,'Hoy 4 de septiembre hay un bloqueo en la zona centro de CDMX','mexico_city')
        self.assertIn('dated_local_incident_classified_not_relevant',reasons)
        self.assertEqual(row['mentions'],[])
        self.assertFalse(review_reasons(row,'Hay un bloqueo en Guadalajara','mexico_city'))
