import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from pipelines.news_feed_aggregation.silver_batch_manifest import BatchManifest, load_batch, reconstruct


class SilverBatchManifestTests(unittest.TestCase):
    def snapshot(self, root, name, bronze, day, prompt='v19'):
        folder = root / name
        folder.mkdir(parents=True)
        (folder / 'manifest.json').write_text(json.dumps({'city': 'mexico_city',
            'status': 'partial', 'bronze_run_id': bronze, 'n_mentions': 0,
            'n_pages_processed': 1, 'n_pages_selected': 1,
            'finished_at': f'2026-11-{day:02d}T00:00:00Z'}))
        (folder / 'mentions.jsonl').write_text('')
        (folder / 'run.json').write_text(json.dumps({'prompt_version': prompt}))
        return folder

    def test_pinned_membership_and_hashes(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory) / 'silver/mexico_city'
            folder = self.snapshot(root, 'one', 'bronze-a', 1)
            batch = BatchManifest(root, 'mexico_city', ['bronze-a'])
            batch.record(0, folder)
            with self.assertRaises(ValueError):
                load_batch(batch.path, 'mexico_city')
            batch.finish(True)
            self.snapshot(root, 'later', 'bronze-b', 2)
            self.assertEqual([p.name for p, _ in load_batch(batch.path, 'mexico_city')], ['one'])
            with self.assertRaises(ValueError):
                load_batch(batch.path, 'belgrade')
            (folder / 'mentions.jsonl').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'changed'):
                load_batch(batch.path, 'mexico_city')

    def test_reconstruction_deduplicates_and_respects_anchor_config(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory) / 'silver/mexico_city'
            self.snapshot(root, 'old', 'bronze-a', 1)
            self.snapshot(root, 'new', 'bronze-a', 2)
            anchor = self.snapshot(root, 'anchor', 'bronze-b', 3)
            self.snapshot(root, 'wrong-prompt', 'bronze-c', 2, prompt='v18')
            self.snapshot(root, 'later', 'bronze-a', 4)
            path = reconstruct(anchor / 'manifest.json', root, 'mexico_city')
            self.assertEqual([p.name for p, _ in load_batch(path, 'mexico_city')], ['new', 'anchor'])
            self.assertTrue(json.loads(path.read_text())['reconstructed'])
