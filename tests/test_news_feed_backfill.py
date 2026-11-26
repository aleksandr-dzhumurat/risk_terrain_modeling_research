import contextlib
import io
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from pipelines.news_feed_aggregation.backfill import main, weekly_windows


class BackfillTests(unittest.TestCase):
    def test_contiguous_windows_cover_september_first(self):
        windows=list(weekly_windows(date(2026,9,1),date(2026,11,17)))
        self.assertEqual(len(windows),11)
        self.assertEqual(windows[0],(date(2026,11,10),date(2026,11,17)))
        self.assertEqual(windows[-1][0],date(2026,9,1))
        self.assertTrue(all((end-start).days==7 for start,end in windows))
        for newer,older in zip(windows,windows[1:]):
            self.assertEqual(newer[0],older[1])

    def test_last_window_never_goes_before_since(self):
        windows=list(weekly_windows(date(2026,9,2),date(2026,9,10)))
        self.assertEqual((windows[-1][1]-windows[-1][0]).days,1)

    def test_skips_existing_and_stops_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp, patch('pipelines.news_feed_aggregation.backfill.find_matching',side_effect=[Path(tmp)/'existing',None]) as scan, patch('pipelines.news_feed_aggregation.backfill.collect_main',return_value=1) as collect:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['--out',tmp]),1)
            self.assertEqual(scan.call_count,2)
            collect.assert_called_once()
            command=collect.call_args.args[0]
            self.assertEqual(command[command.index('--date')+1],'2026-11-10')

    def test_dry_run_never_collects(self):
        with tempfile.TemporaryDirectory() as tmp, patch('pipelines.news_feed_aggregation.backfill.collect_main') as collect:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(['--out',tmp,'--dry-run']),0)
            collect.assert_not_called()
