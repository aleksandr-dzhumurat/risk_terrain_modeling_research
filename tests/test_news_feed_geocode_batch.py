import asyncio
import io
import json
import shlex
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import AsyncMock, patch

from pipelines.news_feed_aggregation.geocode_batch import main, process_runs, select_runs
from pipelines.news_feed_aggregation.geocode import geocode_mentions


class GeocodeBatchTests(unittest.TestCase):
    def test_dry_run_counts_input_rows_without_geocoding(self):
        with tempfile.TemporaryDirectory() as directory, patch(
            'pipelines.news_feed_aggregation.geocode_batch.process_runs') as process:
            root = Path(directory)
            for day, name, status, rows in [(1, 'first', 'partial', '{}\n\n{}\n'),
                                            (2, 'empty', 'complete', ''),
                                            (3, 'unfinished', 'running', '{}\n')]:
                folder = root / name
                folder.mkdir()
                (folder / 'mentions.jsonl').write_text(rows)
                (folder / 'manifest.json').write_text(json.dumps({
                    'city': 'mexico_city', 'status': status, 'n_mentions': 99,
                    'finished_at': f'2026-11-{day:02d}T10:00:00Z'}))
            output = io.StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(['--silver-root', str(root), '--out', str(root / 'gold'),
                                       '--provider', 'google', '--dry-run']), 0)
            process.assert_not_called()
            self.assertFalse((root / 'gold').exists())
            self.assertIn('first  partial  2 mentions', output.getvalue())
            self.assertIn('empty  complete  0 mentions', output.getvalue())
            self.assertNotIn('unfinished', output.getvalue())
            self.assertIn('Total Silver mentions selected for geocoding: 2', output.getvalue())

    def test_manifest_only_never_calls_provider_when_gold_missing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'silver'
            source.mkdir()
            (source / 'mentions.jsonl').write_text('')
            (source / 'manifest.json').write_text('{"status":"partial"}')
            with patch('pipelines.news_feed_aggregation.geoapify_api.forward_geocode_candidates') as api:
                with self.assertRaisesRegex(ValueError, 'No complete matching Gold'):
                    asyncio.run(geocode_mentions(source, {'status': 'partial'}, root / 'gold',
                        'mexico_city', provider='geoapify', reuse_only=True))
                api.assert_not_called()

    def test_selects_by_completion_time_and_ignores_unfinished(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, day, status in [('z_old', 1, 'complete'), ('a_new', 3, 'partial'),
                                      ('b_middle', 2, 'complete'), ('unfinished', 4, 'running')]:
                folder = root / name
                folder.mkdir()
                (folder / 'mentions.jsonl').write_text('')
                (folder / 'manifest.json').write_text(json.dumps({
                    'city': 'mexico_city', 'status': status,
                    'finished_at': f'2026-11-{day:02d}T10:00:00Z'}))
            self.assertEqual([p.name for p, _ in select_runs(root, 'mexico_city', 2)],
                             ['b_middle', 'a_new'])
            (root / 'a_new/run.json').write_text('{"prompt_version":"city_mentions_v19"}')
            self.assertEqual([p.name for p, _ in select_runs(root, 'mexico_city', 12,
                prompt_version='city_mentions_v19')], ['a_new'])
            with self.assertRaises(ValueError):
                select_runs(root, 'belgrade', 2)

    def test_stops_after_partial_gold(self):
        runs = [(Path(str(i)), {}) for i in range(3)]
        async def fake(source, manifest, out, city, **kwargs):
            partial = source.name == '1'
            kwargs['result_out'].update(path=out / source.name, reused=False,
                manifest={'status': 'partial' if partial else 'complete',
                          'counts': {'error' if partial else 'geocoded': 1}, 'input': {}})
            return int(partial)
        with tempfile.TemporaryDirectory() as directory, patch(
            'pipelines.news_feed_aggregation.geocode_batch.geocode_mentions',
            new_callable=AsyncMock, side_effect=fake) as geocode:
            root = Path(directory)
            code = asyncio.run(process_runs(runs, root / 'gold/mexico_city', 'mexico_city'))
            batch = json.loads(next(root.glob('gold_batches/mexico_city/*/manifest.json')).read_text())
            self.assertEqual(batch['status'], 'partial')
            self.assertEqual([r['status'] for r in batch['runs']], ['complete', 'partial', 'pending'])
            self.assertEqual(batch['counts'], {'geocoded': 1, 'error': 1})
        self.assertEqual(code, 1)
        self.assertEqual(geocode.await_count, 2)

    def test_records_reused_gold_and_exception(self):
        async def fake(source, manifest, out, city, **kwargs):
            if source.name == '1':
                raise ValueError('sensitive error text')
            kwargs['result_out'].update(path=out / 'existing', reused=True,
                manifest={'status': 'complete', 'counts': {'geocoded': 4}, 'input': {'source_run': '0'}})
            return 0
        with tempfile.TemporaryDirectory() as directory, patch(
            'pipelines.news_feed_aggregation.geocode_batch.geocode_mentions', side_effect=fake):
            root = Path(directory)
            with self.assertRaises(ValueError):
                asyncio.run(process_runs([(Path('0'), {}), (Path('1'), {})],
                    root / 'gold/mexico_city', 'mexico_city'))
            raw = next(root.glob('gold_batches/mexico_city/*/manifest.json')).read_text()
            self.assertNotIn('sensitive', raw)
            batch = json.loads(raw)
            self.assertTrue(batch['runs'][0]['reused'])
            self.assertEqual(batch['runs'][0]['gold_run_id'], 'existing')
            self.assertEqual(batch['runs'][1]['status'], 'error')

    def test_completed_batch(self):
        async def fake(source, manifest, out, city, **kwargs):
            kwargs['result_out'].update(path=out / source.name, reused=True,
                manifest={'status': 'complete', 'counts': {'geocoded': 1, 'needs_review': 1}, 'input': {}})
            return 0
        with tempfile.TemporaryDirectory() as directory, patch(
            'pipelines.news_feed_aggregation.geocode_batch.geocode_mentions', side_effect=fake):
            root = Path(directory)
            with redirect_stdout(io.StringIO()) as output:
                self.assertEqual(asyncio.run(process_runs([(Path('0'), {}), (Path('1'), {})],
                    root / 'gold/mexico_city', 'mexico_city')), 0)
            manifest = next(root.glob('gold_batches/mexico_city/*/manifest.json')).resolve()
            batch = json.loads(manifest.read_text())
            self.assertEqual(batch['status'], 'complete')
            self.assertEqual(batch['n_completed_runs'], 2)
            self.assertEqual(batch['n_processed_mentions'], 4)
            command = shlex.split(output.getvalue().splitlines()[-1])
            self.assertEqual(command[:4], ['uv', 'run', '-m',
                'pipelines.news_feed_aggregation.webapp.build_news_interactive'])
            self.assertEqual(command[command.index('--batch-manifest') + 1], str(manifest))
            self.assertNotIn('--source-quotes', command)
            self.assertEqual(command[command.index('--out') + 1], str(root.resolve() / 'maps'
                / 'mexico_city' / f'{batch["batch_id"]}_interactive_en'))


if __name__ == '__main__':
    unittest.main()
