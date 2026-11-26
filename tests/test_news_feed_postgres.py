import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from pipelines.news_feed_aggregation.postgres import (
    import_plan, load_latest_bronze, parse_timestamp, publication_rows, snapshot,
)


class SnapshotTests(unittest.TestCase):
    def test_latest_postgres_bronze_deduplicates_publications(self):
        config = {'city': 'mexico_city', 'started_at': '2026-11-25T09:00:00Z'}
        manifest = {'status': 'complete', 'queries': [
            {'query_id': key, 'status': 'complete', 'n_results': 1}
            for key in ('a', 'b')
        ]}
        url = 'https://example.com/news'
        driver = MagicMock()
        conn = driver.connect.return_value.__enter__.return_value
        conn.execute.return_value.fetchall.return_value = [
            ('daily', manifest, config, 'a', 1, {'url': url, 'content': 'Snippet'}),
            ('daily', manifest, config, 'b', 1, {'url': url, 'raw_content': 'Full article'}),
        ]
        with patch.dict('sys.modules', {'psycopg': driver}):
            with patch.dict('os.environ', {'NEWS_DATABASE_URL': 'postgresql://unused'}):
                source, hashes, pages = load_latest_bronze('mexico_city')
        self.assertEqual(source.name, 'daily')
        self.assertIn('b/results.jsonl', hashes)
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0]['text'], 'Full article')
        self.assertEqual(len(pages[0]['references']), 2)

    def test_latest_duplicate_selected_and_dependent_silver_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            for name,time in [('old','10:00:00'),('new','11:00:00')]:
                p=base/'bronze'/'mexico_city'/name;p.mkdir(parents=True)
                config={'city':'mexico_city','run_id':name,'started_at':f'2026-11-25T{time}Z',
                        'requested_window':{'start_date':'2026-11-10','end_date':'2026-11-17'},
                        'max_results':20,'query_ids':['a']}
                (p/'run.json').write_text(json.dumps(config))
                (p/'manifest.json').write_text('{"status":"complete"}')
            p=base/'silver'/'mexico_city'/'derived_old';p.mkdir(parents=True)
            (p/'run.json').write_text('{"bronze_run_id":"old"}')
            (p/'manifest.json').write_text('{"status":"complete"}')
            plan,skipped=import_plan('mexico_city',base)
            self.assertEqual([p.name for _,p in plan],['new'])
            self.assertEqual({p.name for _,p,_ in skipped},{'old','derived_old'})

    def test_publication_dates_source_and_legacy_ingestion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);query=root/'shooting';query.mkdir()
            (query/'attempt_01.json').write_text(json.dumps({'status_code':200,'finished_at':'2026-11-24T09:00:00Z'}))
            occurrence={'rank':1,'query_id':'shooting','result':{'url':'https://www.Example.com/news',
                'published_date':'Mon, 23 Nov 2026 12:03:03 GMT'}}
            (query/'results.jsonl').write_text(json.dumps(occurrence)+'\n')
            row=list(publication_rows(root,{'finished_at':'2026-11-24T10:00:00Z'}))[0]
            self.assertEqual(row[3],'example.com')
            self.assertIsNone(row[4])
            self.assertEqual(row[5].isoformat(),'2026-11-23T12:03:03+00:00')
            self.assertEqual(row[7].hour,9)
            self.assertEqual(row[8],'response_finished_at')
            occurrence['ingested_at']='2026-11-24T09:01:00Z'
            (query/'results.jsonl').write_text(json.dumps(occurrence)+'\n')
            row=list(publication_rows(root,{}))[0]
            self.assertEqual(row[7].minute,1)
            self.assertEqual(row[8],'recorded')

    def test_missing_timezone_is_not_invented(self):
        self.assertIsNone(parse_timestamp('2026-11-24'))
        self.assertIsNone(parse_timestamp('2026-11-24T10:00:00'))
        self.assertIsNone(parse_timestamp('invalid'))

    def test_digest_covers_bytes_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'manifest.json').write_text(json.dumps({'status':'complete'}))
            (root/'run.json').write_text('{}')
            (root/'response.bin').write_bytes(b'\x00\xff')
            first = snapshot(root)[3]
            self.assertEqual(first,snapshot(root)[3])
            (root/'response.bin').rename(root/'renamed.bin')
            self.assertNotEqual(first,snapshot(root)[3])
            first = snapshot(root)[3]
            (root/'renamed.bin').write_bytes(b'changed')
            self.assertNotEqual(first,snapshot(root)[3])

    def test_unfinished_snapshot_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'manifest.json').write_text('{"status":"running"}')
            with self.assertRaises(ValueError):
                snapshot(root)
