import contextlib
import io
import unittest
import tempfile
import json
import shlex
from pathlib import Path
from unittest.mock import patch
from pipelines.news_feed_aggregation.silver_batch import extract_all, extract_single
from pipelines.news_feed_aggregation.errors import LLMError


class BatchTests(unittest.TestCase):
    def test_single_run_prints_ready_command_with_real_manifest(self):
        def fake(client, bronze_root, silver_root, **kwargs):
            folder = silver_root / 'single'
            folder.mkdir(parents=True)
            (folder / 'mentions.jsonl').write_text('')
            (folder / 'manifest.json').write_text(json.dumps({'city': 'belgrade',
                'bronze_run_id': 'bronze-one', 'status': 'partial', 'n_mentions': 0,
                'n_pages_processed': 1, 'n_pages_selected': 1}))
            kwargs['result_out'].update(path=folder, reused=False)
            return 1
        with tempfile.TemporaryDirectory(prefix='silver handoff ') as directory, patch(
            'pipelines.news_feed_aggregation.silver_batch.extract_latest', side_effect=fake):
            capture = io.StringIO()
            with contextlib.redirect_stdout(capture):
                code = extract_single(None, Path('bronze'), Path(directory) / 'silver/belgrade', city='belgrade')
            self.assertEqual(code, 1)
            command = next(line for line in capture.getvalue().splitlines() if line.startswith('uv run'))
            args = shlex.split(command)
            self.assertEqual(args[args.index('--city') + 1], 'belgrade')
            self.assertEqual(args[args.index('--provider') + 1], 'google')
            path = Path(args[args.index('--silver-batch-manifest') + 1])
            self.assertTrue(path.is_file())
            self.assertEqual(json.loads(path.read_text())['runs'][0]['silver_run_id'], 'single')

    def test_each_source_pinned_and_partial_does_not_stop_batch(self):
        def fake(client, bronze_root, silver_root, **kwargs):
            name = kwargs['bronze_run'].name
            folder = silver_root / name
            folder.mkdir(parents=True)
            (folder / 'mentions.jsonl').write_text('')
            (folder / 'manifest.json').write_text(json.dumps({'city': 'mexico_city',
                'bronze_run_id': name, 'status': 'partial' if name == 'a' else 'complete',
                'n_mentions': 0, 'n_pages_processed': 1, 'n_pages_selected': 1}))
            kwargs['result_out'].update(path=folder, reused=False)
            return int(name == 'a')
        with tempfile.TemporaryDirectory() as directory, patch('pipelines.news_feed_aggregation.silver_batch.selected_runs',return_value=[Path('a'),Path('b')]), patch('pipelines.news_feed_aggregation.silver_batch.extract_latest',side_effect=fake) as extract:
            root = Path(directory)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(extract_all(None,Path('bronze'),root / 'silver/mexico_city',city='mexico_city'),1)
            self.assertEqual(extract.call_args_list[0].kwargs['bronze_run'],Path('a'))
            self.assertEqual(extract.call_args_list[1].kwargs['bronze_run'],Path('b'))
            batch = json.loads(next(root.glob('silver_batches/mexico_city/*/manifest.json')).read_text())
            self.assertEqual(batch['status'], 'complete')
            self.assertEqual(batch['n_partial_runs'], 1)
            self.assertEqual(batch['n_finalized_runs'], 2)

    def test_provider_failure_stops_remaining_sources(self):
        with tempfile.TemporaryDirectory() as directory, patch('pipelines.news_feed_aggregation.silver_batch.selected_runs',return_value=[Path('a'),Path('b')]), patch('pipelines.news_feed_aggregation.silver_batch.extract_latest',side_effect=LLMError('fixture')) as extract:
            with contextlib.redirect_stdout(io.StringIO()),self.assertRaises(LLMError):
                extract_all(None,Path('bronze'),Path(directory) / 'silver/mexico_city',city='mexico_city')
            extract.assert_called_once()
            batch = json.loads(next(Path(directory).glob('silver_batches/mexico_city/*/manifest.json')).read_text())
            self.assertEqual(batch['status'], 'partial')
