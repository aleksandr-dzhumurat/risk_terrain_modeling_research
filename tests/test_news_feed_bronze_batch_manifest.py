import contextlib
from datetime import date
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from pipelines.news_feed_aggregation.bronze_batch_manifest import publish, load_batch
from pipelines.news_feed_aggregation.backfill import main


class BronzeBatchTests(unittest.TestCase):
    def test_pinned_set_and_changed_input(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp) / 'bronze' / 'mexico_city'
            runs = []
            for name in ['a', 'b']:
                folder = root / name
                folder.mkdir(parents=True)
                (folder / 'run.json').write_text(json.dumps({'city': 'mexico_city'}))
                (folder / 'manifest.json').write_text('{"status":"complete"}')
                (folder / 'results.jsonl').write_text('original')
                runs.append(folder)
            manifest = publish(root, 'mexico_city', runs, date(2026,9,1), date(2026,9,15))
            self.assertEqual(load_batch(manifest, 'mexico_city'), [p.resolve() for p in runs])
            with self.assertRaises(ValueError):
                load_batch(manifest, 'belgrade')
            (runs[0] / 'results.jsonl').write_text('changed')
            with self.assertRaises(ValueError):
                load_batch(manifest, 'mexico_city')

    def test_manifest_only_never_calls_provider_when_missing(self):
        with TemporaryDirectory() as tmp, patch('pipelines.news_feed_aggregation.backfill.collect_main') as collect:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    main(['--out',tmp,'--manifest-only'])
            collect.assert_not_called()
