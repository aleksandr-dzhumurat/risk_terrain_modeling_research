import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pipelines.news_feed_aggregation.silver_summary import summarize, load_rows, publish


class SilverSummaryTests(unittest.TestCase):
    def test_page_query_membership_and_outcomes(self):
        def row(category, status='not_relevant', mentions=(), **kwargs):
            return dict(page_id='x', status=status, mentions=list(mentions),
                        bronze_references=[{'file': category + '/results.jsonl'}] * 2, **kwargs)
        rows = [row('assault', 'extracted', [{'event_type': 'robbery'}]),
                row('assault', 'extracted', [{'event_type': 'mass_event'}]),
                row('assault', 'error'),
                row('assault', source_quality='incomplete'),
                row('assault', rejected_mentions=[{'reason': 'invalid'}]),
                row('assault', 'extracted', [{'event_type': 'assault'}],
                    rejected_mentions=[{'reason': 'invalid'}]),
                row('protest_blockade', 'extracted', [{'event_type': 'mass_event'}])]
        result = summarize(rows, ['rape'])
        self.assertEqual(result['assault'], dict(pages=6, extracted=2,
            not_confirmed=1, unresolved=3, accepted_mentions=2))
        self.assertEqual(result['rape']['pages'], 0)
        self.assertEqual(result['protest_blockade']['extracted'], 1)

    def test_saved_summary_excludes_metadata(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'page.json').write_text(json.dumps(dict(page_id='p',
                bronze_references=[{'file': 'homicide/results.jsonl'}],
                status='not_relevant', mentions=[])))
            (folder / 'run.json').write_text('{}')
            summary = publish(folder, load_rows(folder))
            self.assertEqual(json.loads((folder / 'category_summary.json').read_text()), summary)
            self.assertEqual(len(load_rows(folder)), 1)
            self.assertEqual(summary['homicide']['not_confirmed'], 1)
