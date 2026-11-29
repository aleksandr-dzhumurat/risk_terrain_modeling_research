import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from pipelines.news_feed_aggregation.webapp.build_news_interactive import build


class InteractiveNewsTests(unittest.TestCase):
    def test_exclusions_and_safe_english_payload(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            manifest=root/'manifest.json';manifest.write_text('{}')
            basemap=root/'base.json';basemap.write_text(json.dumps(dict(bbox=[-100,19,-99,20],elements=[])))
            translations=root/'en.json';translations.write_text(json.dumps({'q':'Reported assault. </script>'}))
            districts = root/'districts.json'
            districts.write_text(json.dumps({'source': 'fixture', 'districts': [{'rings': [
                [[-100,19],[-99,19],[-99,20],[-100,20],[-100,19]]]}]}))
            source=dict(status='geocoded',event_type='assault',quote='q',
                selected=dict(representative_point=[-99.5,19.5],name='Place',precision='district'),
                event_date=None,event_year=2026,event_month=4,url='https://example.org',page_id='p')
            rows=[source,dict(source,event_type='mass_event'),dict(source,status='needs_review')]
            with patch('pipelines.news_feed_aggregation.webapp.build_news_interactive.load_gold_batch',return_value=({},rows)), contextlib.redirect_stdout(io.StringIO()):
                output=build(manifest,basemap,translations,root/'out', district_path=districts)
            summary=json.loads(output.with_name('summary.json').read_text())
            self.assertEqual(summary['n_displayed_mentions'],1)
            self.assertEqual(summary['precision_counts'], {'district': 1})
            self.assertEqual(summary['excluded_geocoded'],1)
            self.assertEqual(summary['n_administrative_districts'], 1)
            self.assertEqual(summary['n_heatmap_crime_mentions'], 1)
            self.assertNotIn('Reported assault. </script>',output.read_text())
            translations.write_text('{}')
            with patch('pipelines.news_feed_aggregation.webapp.build_news_interactive.load_gold_batch',return_value=({},rows)):
                with self.assertRaisesRegex(ValueError,'Missing reviewed English'):
                    build(manifest,basemap,translations,root/'missing', district_path=districts)

            rows = [dict(source, quote='Una cita </script>'), dict(source, quote='Otra cita',
                selected=dict(source['selected'], precision='neighbourhood'))]
            with patch('pipelines.news_feed_aggregation.webapp.build_news_interactive.load_gold_batch',return_value=({},rows)), contextlib.redirect_stdout(io.StringIO()):
                output = build(manifest,basemap,root/'nonexistent.json',root/'source',
                               source_quotes=True, district_path=districts)
            summary = json.loads(output.with_name('summary.json').read_text())
            self.assertEqual(summary['precision_counts'], {'district': 1, 'neighbourhood': 1})
            self.assertEqual(summary['n_unique_locations'], 1)
            self.assertIn('Una cita', output.read_text())
            self.assertNotIn('Una cita </script>', output.read_text())
