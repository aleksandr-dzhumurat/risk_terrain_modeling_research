import contextlib
import io
import json
import tempfile
import unittest
from argparse import Namespace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from pipelines.news_feed_aggregation.collect import collect, latest_complete_run


class CollectionScheduleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.now = datetime(2026, 11, 24, 12, tzinfo=UTC)

    def run_folder(self, name, finished, status='complete'):
        folder = self.root / name
        folder.mkdir()
        (folder / 'manifest.json').write_text(json.dumps({
            'status': status, 'finished_at': finished.isoformat()}))
        return folder

    def test_latest_by_completion_not_name_or_mtime(self):
        self.assertIsNone(latest_complete_run(self.root))
        old = self.run_folder('zzz', self.now - timedelta(days=8))
        recent = self.run_folder('aaa', self.now - timedelta(hours=1))
        (old / 'manifest.json').touch()
        self.run_folder('newer_partial', self.now, 'partial')
        (self.root / 'unfinished').mkdir()
        self.assertEqual(latest_complete_run(self.root)[1], recent)

    def test_matching_window_skips_but_other_window_is_allowed(self):
        from pipelines.news_feed_aggregation.collect import skip_matching_collection
        folder = self.run_folder('recent', self.now)
        fingerprint = {'city': 'belgrade', 'start_date': '2026-05-19', 'end_date': '2026-05-26'}
        (folder/'run.json').write_text(json.dumps({'collection_fingerprint': fingerprint}))
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(skip_matching_collection(self.root, fingerprint))
        self.assertFalse(skip_matching_collection(self.root, dict(fingerprint, end_date='2026-05-27')))
        (folder/'manifest.json').write_text(json.dumps({'status':'partial'}))
        self.assertFalse(skip_matching_collection(self.root, fingerprint))

    def test_date_window_and_local_default(self):
        from pipelines.news_feed_aggregation.collect import requested_window
        window = requested_window(7, '2026-05-26', 'Europe/Belgrade', self.now)
        self.assertEqual(window['start_date'], '2026-05-19')
        self.assertEqual(window['end_date'], '2026-05-26')
        window = requested_window(1, None, 'America/Mexico_City', datetime(2026,11,24,1,tzinfo=UTC))
        self.assertEqual(window['end_date'], '2026-11-23')
        for depth, day in [(0,'2026-05-26'),(-1,'2026-05-26'),(7,'2026-02-30'),(7,'20260526')]:
            with self.assertRaises(ValueError):
                requested_window(depth,day,'Europe/Belgrade',self.now)

    def test_collector_sends_explicit_dates_without_relative_week(self):
        from pipelines.news_feed_aggregation import collect as module
        config_path = self.root/'queries.json'
        config_path.write_text(json.dumps({'city':'belgrade','timezone':'Europe/Belgrade',
                                          'queries':[{'id':'test','query':'Beograd'}]}))
        args = Namespace(out=self.root/'bronze', config=config_path, depth=7, date='2026-05-26',
                         query_id=None,max_results=20,attempts=1,timeout=30)
        with patch.dict(module.os.environ, {'TAVILY_API_KEY':'fixture'}), patch.object(module,'fetch',return_value=({'results':[]},None)) as fetch:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(collect(args),0)
                self.assertEqual(collect(args),0)
            fetch.assert_called_once()
            payload=fetch.call_args.args[1]
            self.assertEqual(payload['start_date'],'2026-05-19')
            self.assertEqual(payload['end_date'],'2026-05-26')
            self.assertNotIn('time_range',payload)

    def test_corrupt_completed_manifest_fails_closed(self):
        f = self.run_folder('bad', self.now) / 'manifest.json'
        f.write_text('{"status":"complete","finished_at":"broken"}')
        with self.assertRaisesRegex(ValueError, 'Invalid Bronze manifest'):
            latest_complete_run(self.root)


if __name__ == '__main__':
    unittest.main()
