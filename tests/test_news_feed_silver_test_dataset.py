import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pipelines.news_feed_aggregation.silver_test_dataset import literal_fields, score_extraction


class ExtractionAgreementTest(unittest.TestCase):
    def test_normalization_and_literal_differences(self):
        def fields(value):
            return literal_fields({'mentions': [{'place_text': value}]})

        self.assertEqual(fields('Café Roma'), fields('Cafe\u0301\n\tRoma'))
        for value in ('café Roma', 'Cafe Roma', 'Café Romas', 'Café Rоma'):
            with self.subTest(value=value):
                self.assertNotEqual(fields('Café Roma'), fields(value))

    def test_matching_ignores_grouping_but_respects_article_field_and_count(self):
        def write(path, key, cases):
            path.write_text(''.join(json.dumps({'case_id': case, key: {'mentions': mentions}}) + '\n'
                                    for case, mentions in cases.items()), encoding='utf-8')

        with TemporaryDirectory() as folder:
            ref, pred = Path(folder) / 'ref.jsonl', Path(folder) / 'pred.jsonl'
            write(ref, 'expected', {
                'a': [{'place_text': 'Roma', 'event_type': 'arrest'},
                      {'place_text': 'Centro', 'event_type': 'robbery'}],
                'b': [{'place_text': 'Reforma'}],
            })
            regrouped = [{'place_text': 'Roma', 'event_type': 'robbery'},
                         {'place_text': 'Centro', 'event_type': 'arrest'}]
            write(pred, 'prediction', {'a': regrouped, 'b': [{'place_text': 'Reforma'}]})
            self.assertEqual(score_extraction(ref, pred)['overall']['f1'], 1)
            write(pred, 'prediction', {'a': regrouped + [{'place_text': 'Reforma'},
                                                        {'place_text': 'Roma'}, {'quote': 'Roma'}]})
            result = score_extraction(ref, pred)
            self.assertEqual(result['overall']['matched'], 4)
            self.assertEqual(result['overall']['predicted'], 7)
            self.assertEqual(result['overall']['reference'], 5)
            self.assertEqual(result['missing_prediction_cases'], 1)
