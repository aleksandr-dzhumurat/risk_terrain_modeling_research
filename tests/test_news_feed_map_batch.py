import json
import tempfile
import unittest
from pathlib import Path

from pipelines.news_feed_aggregation.generate_map import load_gold_batch


class MapBatchTests(unittest.TestCase):
    def test_union_and_reject_changed_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runs = []
            for name in ['one', 'two']:
                folder = root / name
                folder.mkdir()
                places = folder / 'places.jsonl'
                places.write_text('{"status":"geocoded"}\n')
                manifest = folder / 'manifest.json'
                manifest.write_text(json.dumps({'city': 'mexico_city', 'status': 'complete',
                    'input': {'source_run': name}, 'counts': {'geocoded': 1}, 'n_processed': 1}))
                runs.append({'gold_manifest': str(manifest), 'places_jsonl': str(places), 'input': {'source_run': name}})
            batch = root / 'manifest.json'
            batch.write_text(json.dumps({'layer': 'gold_batch', 'city': 'mexico_city', 'status': 'complete', 'runs': runs}))
            _, rows = load_gold_batch(batch, 'mexico_city')
            self.assertEqual([r['source_gold_run_id'] for r in rows], ['one', 'two'])
            with self.assertRaises(ValueError):
                load_gold_batch(batch, 'belgrade')
            (root / 'two/places.jsonl').write_text('')
            with self.assertRaisesRegex(ValueError, 'counts'):
                load_gold_batch(batch, 'mexico_city')
