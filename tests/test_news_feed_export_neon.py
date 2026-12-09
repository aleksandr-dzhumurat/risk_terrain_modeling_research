import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from pipelines.news_feed_aggregation.bronze_batch_manifest import load_batch
from pipelines.news_feed_aggregation.export_neon import export_runs
from pipelines.news_feed_aggregation.extract import load_latest


class NeonExportTest(unittest.TestCase):
    def fixture(self, *, bad_hash=False, n_results=1):
        files = {
            'run.json': {'city': 'mexico_city'},
            'manifest.json': {'status': 'complete', 'queries': [
                {'query_id': 'robbery', 'status': 'complete', 'n_results': n_results},
                {'query_id': 'assault', 'status': 'complete', 'n_results': 0},
            ]},
        }
        artifacts = []
        for path, value in files.items():
            raw = json.dumps(value).encode()
            artifacts.append(('daily_1', path, 'bad' if bad_hash else hashlib.sha256(raw).hexdigest(), raw))
        payload = {'url': 'https://example.org/article', 'raw_content': 'Texto de la noticia'}
        conn = Mock()
        conn.execute.side_effect = [None, None, Mock(fetchall=Mock(return_value=[('daily_1',)])),
                                    artifacts, [('daily_1', 'robbery', 1, payload['url'], None, payload)]]
        return conn

    def test_export_is_accepted_by_local_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, manifest = export_runs(self.fixture(), 'mexico_city', Path(tmp))
            (run,) = load_batch(path, 'mexico_city')
            _, _, pages = load_latest(None, bronze_run=run)
            self.assertEqual([p['url'] for p in pages], ['https://example.org/article'])
            self.assertEqual(manifest['n_publications'], 1)
            self.assertEqual((run / 'assault/results.jsonl').read_bytes(), b'')

    def test_invalid_export_publishes_nothing(self):
        for fixture, error in [(self.fixture(bad_hash=True), 'checksum mismatch'),
                               (self.fixture(n_results=2), 'row count differs')]:
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, error):
                    export_runs(fixture, 'mexico_city', Path(tmp))
                self.assertEqual(list(Path(tmp).iterdir()), [])
