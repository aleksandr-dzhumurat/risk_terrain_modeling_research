import unittest
from pipelines.news_feed_aggregation.extract import page_failure_kind
from pipelines.news_feed_aggregation.validation import validate_mentions


class ErrorReviewTests(unittest.TestCase):
    def check(self, kind, quote):
        mention=dict(event_type=kind,event_date='2026-07-14',started_at=None,ongoing=None,
                     place_text='Iztapalapa',quote=quote,date_evidence='14 de julio de 2026',time_evidence=None)
        return validate_mentions({'status':'extracted','mentions':[mention]},
                                 'El 14 de julio de 2026 en Iztapalapa: '+quote)

    def test_spanish_arrest_variants(self):
        for quote in ['La aprehensión ocurrió en Iztapalapa', 'lo habían aprehendido',
                      'reaprehendieron a Juan', 'la fiscalía aprehendió al sospechoso']:
            with self.subTest(quote=quote):
                self.assertEqual(len(self.check('arrest',quote)['mentions']),1)

    def test_spanish_gunfire_variants(self):
        for quote in ['resultó herido de bala', 'abriera fuego contra los comensales',
                      'abrió fuego', 'sicarios acribillan a dos personas']:
            with self.subTest(quote=quote):
                self.assertEqual(len(self.check('shooting',quote)['mentions']),1)
        self.assertFalse(self.check('shooting','hallaron dos cuerpos')['mentions'])
        self.assertFalse(self.check('arrest','investigaron al sospechoso')['mentions'])

    def test_failure_categories_keep_partial_success_and_policy_separate(self):
        self.assertEqual(page_failure_kind({'status':'extracted','mentions':[{}],
                                          'rejected_mentions':[{}]}),'validation_partial')
        self.assertEqual(page_failure_kind({'status':'error','rejected_mentions':[{}]}),'validation_only')
        for row in [{'reason':'LLMError','provider_code':'content_filter','http_status':400},
                    {'reason':'IncompleteGeneration','finish_reason':'content_filter'}]:
            self.assertEqual(page_failure_kind(row),'content_filter')
        self.assertEqual(page_failure_kind({'reason':'LLMError','http_status':500}),'technical')
