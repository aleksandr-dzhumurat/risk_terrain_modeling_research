import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock
from pipelines.news_feed_aggregation.cities import CITIES
from unittest.mock import patch

from pipelines.news_feed_aggregation.extract import extract_latest, load_latest, validate
from pipelines.news_feed_aggregation.errors import LLMError


class ExtractionTests(unittest.TestCase):
    def make_run(self, root, name, finished, status='complete'):
        folder = root / name
        (folder / 'shooting').mkdir(parents=True)
        (folder / 'manifest.json').write_text(json.dumps({
            'status': status, 'finished_at': finished,
            'queries': [{'query_id': 'shooting', 'status': 'complete'}]}))
        row = {'rank': 1, 'result': {'url': 'https://example.org/news',
                                   'content': 'Source text', 'raw_content': None}}
        (folder / 'shooting/results.jsonl').write_text(json.dumps(row) + '\n' + json.dumps(dict(row, rank=2)) + '\n')
        return folder

    def test_latest_pinned_and_dedup(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_run(root, 'zzz_old', '2026-11-20T00:00:00+00:00')
            selected = self.make_run(root, 'aaa_new', '2026-11-24T00:00:00+00:00')
            self.make_run(root, 'partial', '2026-11-25T00:00:00+00:00', 'partial')
            folder, hashes, pages = load_latest(root)
            self.assertEqual(folder, selected.resolve())
            self.assertEqual(len(pages), 1)
            self.assertEqual(len(pages[0]['references']), 2)
            self.assertIn('shooting/results.jsonl', hashes)

    def test_empty_extraction_saved_and_no_bronze_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self.make_run(root / 'bronze', 'new', '2026-11-24T00:00:00+00:00')
            before = {str(p): p.read_bytes() for p in folder.rglob('*') if p.is_file()}
            client = Mock(model='fixture')
            client.chat.return_value = {'text': '{"status":"not_relevant","mentions":[]}',
                                        'model': 'fixture', 'usage': {}, 'response_id': 'fixture', 'finish_reason': 'stop'}
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(extract_latest(client, root / 'bronze', root / 'silver'), 0)
            client.chat.assert_called_once()
            self.assertTrue(client.chat.call_args.kwargs['json_object'])
            self.assertEqual(before, {str(p): p.read_bytes() for p in folder.rglob('*') if p.is_file()})
            manifest = next((root / 'silver').glob('*/manifest.json'))
            self.assertEqual(json.loads(manifest.read_text())['status'], 'complete')

    def test_invented_quote_rejected(self):
        value = {'status': 'extracted', 'mentions': [{
            'event_type': 'shooting', 'event_date': '2026-11-23', 'started_at': None,
            'ongoing': None, 'place_text': 'Centro', 'quote': 'invented evidence'}]}
        result = validate(value, 'Centro: source text')
        self.assertEqual(result['status'], 'error')
        self.assertIn('quote_not_in_editorial_text', result['rejected_mentions'][0]['reason_codes'])

    def test_force_reprocesses_without_overwriting_complete_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_run(root / 'bronze', 'new', '2026-11-24T00:00:00+00:00')
            client = Mock(model='fixture')
            client.chat.return_value = {'text': '{"status":"not_relevant","mentions":[]}',
                'model': 'fixture', 'usage': {}, 'response_id': 'fixture', 'finish_reason': 'stop'}
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(extract_latest(client, root / 'bronze', root / 'silver'), 0)
                first = next((root / 'silver').glob('*'))
                original = {p.name: p.read_bytes() for p in first.iterdir()}
                self.assertEqual(extract_latest(client, root / 'bronze', root / 'silver'), 0)
                self.assertEqual(client.chat.call_count, 1)
                self.assertEqual(extract_latest(client, root / 'bronze', root / 'silver', force=True), 0)
            self.assertEqual(client.chat.call_count, 2)
            self.assertEqual(len(list((root / 'silver').glob('*'))), 2)
            self.assertEqual(original, {p.name: p.read_bytes() for p in first.iterdir()})

    def test_content_filter_is_saved_and_next_page_is_processed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self.make_run(root / 'bronze', 'new', '2026-11-24T00:00:00+00:00')
            path = folder / 'shooting/results.jsonl'
            row = json.loads(path.read_text().splitlines()[0])
            row['result']['url'] = 'https://example.org/second'
            with path.open('a') as f:
                f.write(json.dumps(row) + '\n')
            client = Mock(model='fixture')
            client.chat.side_effect = [LLMError('Blocked', status_code=400, provider_code='content_filter'),
                {'text': '{"status":"not_relevant","mentions":[]}', 'model': 'fixture',
                 'usage': {}, 'response_id': 'fixture', 'finish_reason': 'stop'}]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(extract_latest(client, root / 'bronze', root / 'silver'), 1)
            self.assertEqual(client.chat.call_count, 2)
            manifest = json.loads(next((root / 'silver').glob('*/manifest.json')).read_text())
            self.assertEqual(manifest['status'], 'partial')
            self.assertEqual(manifest['n_pages_processed'], 2)

    def test_partial_page_keeps_valid_mention_and_rejection_details(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = self.make_run(root / 'bronze', 'new', '2026-11-24T00:00:00+00:00')
            path = folder / 'shooting/results.jsonl'
            row = json.loads(path.read_text().splitlines()[0])
            text = 'El 17 de noviembre de 2026 hubo balacera en Santa Fe'
            row['result']['content'] = text
            path.write_text(json.dumps(row) + '\n')
            mention = {'event_type': 'shooting', 'event_date': '2026-11-17', 'started_at': None,
                'ongoing': None, 'place_text': 'Santa Fe', 'quote': 'balacera en Santa Fe',
                'date_evidence': text, 'time_evidence': None}
            client = Mock(model='fixture')
            client.chat.return_value = {'text': json.dumps({'status': 'extracted',
                'mentions': [mention, dict(mention, event_date=None, date_evidence='sin fecha')] }), 'model': 'fixture',
                'usage': {'total_tokens': 10}, 'response_id': 'fixture', 'finish_reason': 'stop'}
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(extract_latest(client, root / 'bronze', root / 'silver'), 1)
            run = next((root / 'silver').iterdir())
            manifest = json.loads((run / 'manifest.json').read_text())
            self.assertEqual(manifest['n_mentions'], 1)
            self.assertEqual(manifest['n_rejected_mentions'], 1)
            page = next(p for p in run.glob('*.json') if p.name not in {'run.json','manifest.json'} and not p.name.endswith('.response.json'))
            data = json.loads(page.read_text())
            self.assertEqual(data['status'], 'extracted')
            self.assertEqual(data['validation_status'], 'partial')
            self.assertEqual(data['usage']['total_tokens'], 10)

    def test_silver_mass_event_exclusion_and_config_change(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            folder = self.make_run(root / 'bronze', 'new', '2026-11-24T00:00:00+00:00')
            path = folder / 'shooting/results.jsonl'
            row = json.loads(path.read_text().splitlines()[0])
            date = '17 de noviembre de 2026'
            row['result']['content'] = f'El {date} hubo concierto y balacera en Santa Fe.'
            path.write_text(json.dumps(row) + '\n')
            mention = {'event_type': 'mass_event', 'event_date': '2026-11-17', 'started_at': None,
                'ongoing': None, 'place_text': 'Santa Fe', 'quote': 'concierto',
                'date_evidence': date, 'time_evidence': None}
            shooting = dict(mention, event_type='shooting', quote='balacera')
            client = Mock(model='fixture')
            client.chat.return_value = {'text': json.dumps({'status': 'extracted',
                'mentions': [mention, shooting]}), 'model': 'fixture', 'usage': {},
                'response_id': 'fixture', 'finish_reason': 'stop'}
            result = {}
            self.assertEqual(extract_latest(client, root / 'bronze', root / 'silver', result_out=result), 0)
            first = result['path']
            output = json.loads((first / 'mentions.jsonl').read_text())
            self.assertEqual((output['event_type'], output['source_mention_index']), ('shooting', 1))
            manifest = json.loads((first / 'manifest.json').read_text())
            self.assertEqual(manifest['excluded_event_type_counts'], {'mass_event': 1})
            self.assertEqual(manifest['n_rejected_mentions'], 0)
            with patch.dict(CITIES['mexico_city'], silver_excluded_event_types=[]):
                self.assertEqual(extract_latest(client, root / 'bronze', root / 'silver', result_out=result), 0)
            self.assertNotEqual(result['path'], first)
            self.assertEqual(len((result['path'] / 'mentions.jsonl').read_text().splitlines()), 2)
            client.chat.assert_called_once()

    def test_only_excluded_events_are_not_validation_errors(self):
        result = validate({'status': 'extracted', 'mentions': [{'event_type': 'blockade'}]},
                          'text', excluded_event_types=['mass_event'])
        self.assertEqual(result['status'], 'not_relevant')
        self.assertEqual(result['excluded_event_type_counts'], {'mass_event': 1})
        self.assertFalse(result['mentions'] or result['rejected_mentions'])

    def test_cdmx_writes_undated_and_yearless_incidents_to_silver(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            folder = self.make_run(root / 'bronze', 'new', '2026-11-24T00:00:00+00:00')
            path = folder / 'shooting/results.jsonl'
            row = json.loads(path.read_text().splitlines()[0])
            row['result']['content'] = ('Hubo una balacera en la calle Telecomunicaciones. '
                                        'El 17 de noviembre hubo una balacera en Santa Fe.')
            path.write_text(json.dumps(row) + '\n')
            missing = {'event_type': 'shooting', 'event_date': None, 'started_at': None,
                       'ongoing': None, 'place_text': 'calle Telecomunicaciones',
                       'quote': 'Hubo una balacera en la calle Telecomunicaciones',
                       'date_evidence': None, 'date_precision': 'unknown', 'time_evidence': None}
            partial = dict(missing, place_text='Santa Fe', quote='hubo una balacera en Santa Fe',
                           date_evidence='17 de noviembre', date_precision='month_day')
            client = Mock(model='fixture')
            client.chat.return_value = {'text': json.dumps({'status': 'extracted',
                'mentions': [missing, partial]}), 'model': 'fixture', 'usage': {},
                'response_id': 'fixture', 'finish_reason': 'stop'}
            result = {}
            self.assertEqual(extract_latest(client, root / 'bronze', root / 'silver', result_out=result), 0)
            undated, yearless = [json.loads(line) for line in
                                (result['path'] / 'mentions.jsonl').read_text().splitlines()]
            self.assertEqual(undated['date_precision'], 'unknown')
            self.assertIsNone(undated['event_date'])
            self.assertIsNone(undated['event_month'])
            self.assertEqual(undated['temporal_class'], 'unknown')
            self.assertEqual(yearless['date_precision'], 'month_day')
            self.assertEqual((yearless['event_month'], yearless['event_day']), (11, 17))
            self.assertIsNone(yearless['event_year'])
            self.assertIn('event_recency_unverifiable_without_year', yearless['validation_warnings'])

    def test_cdmx_undated_policy_still_checks_geography_and_known_old_events(self):
        text = 'Hubo una balacera en Santa Fe el 17 de noviembre de 2023.'
        mention = {'event_type': 'shooting', 'event_date': None, 'started_at': None,
                   'ongoing': None, 'place_text': 'Lugar inventado', 'quote': text,
                   'date_evidence': None}
        for value, reason in [(mention, 'place_text_not_in_editorial_text'),
                              (dict(mention, place_text='Santa Fe', event_date='2023-11-17',
                                    date_evidence='17 de noviembre de 2023'), 'event_older_than_12_months')]:
            with self.subTest(reason=reason):
                result = validate({'status': 'extracted', 'mentions': [value]}, text,
                                  reference_date='2026-11-24')
                self.assertFalse(result['mentions'])
                self.assertIn(reason, result['rejected_mentions'][0]['reason_codes'])


if __name__ == '__main__':
    unittest.main()
