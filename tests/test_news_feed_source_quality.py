import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pipelines.news_feed_aggregation.cities import CITIES
from pipelines.news_feed_aggregation.extract import extract_latest
from pipelines.news_feed_aggregation.source_quality import source_quality


FEED = 'Personaliza ESPN\nSitios de ESPN\nTITULARES\nLo más destacado\nFavoritos\nFantasía'
CALENDAR = ('Agenda de eventos para el fin de semana en CDMX.\n'
            '1. Feria del libro del Zócalo el 9 de octubre.\n'
            '2. Concierto en Los Pinos el 10 de octubre.\n'
            '3. Festival y concierto en Chapultepec el 11 de octubre.')


class SourceQualityTests(unittest.TestCase):
    def test_feed_gate_does_not_block_sports_transcript_or_actual_fixture(self):
        url='https://www.espn.com/watch/player/_/id/123'
        self.assertEqual(source_quality(FEED,url)['reason'],'generic_sports_feed')
        self.assertEqual(source_quality(FEED+'\nTranscripción: partido en CDMX',url)['status'],'usable')
        self.assertEqual(source_quality('Partido en el Estadio Banorte el 9 de octubre',url)['status'],'usable')
        self.assertEqual(source_quality(FEED,'https://example.org/news')['status'],'usable')

    def test_boilerplate_is_not_confused_with_article_containing_summary_notice(self):
        text=('Resumen y análisis automáticos realizados con Inteligencia Artificial\n'
              '¿Fue útil este resumen? Desarrollado por SACS IA')
        self.assertEqual(source_quality(text,'https://example.org')['reason'],'summary_boilerplate_only')
        self.assertEqual(source_quality(text+'\n'+'Actual editorial article. '*20,
                                      'https://example.org')['status'],'usable')

    def run_pipeline(self,text,url):
        tmp=tempfile.TemporaryDirectory();self.addCleanup(tmp.cleanup)
        root=Path(tmp.name);bronze=root/'bronze'/'run';(bronze/'mass_event').mkdir(parents=True)
        (bronze/'manifest.json').write_text(json.dumps({'status':'complete',
            'finished_at':'2026-11-25T00:00:00Z','queries':[{'query_id':'mass_event','status':'complete'}]}))
        (bronze/'mass_event'/'results.jsonl').write_text(json.dumps({'rank':1,'result':{'url':url,'content':text}})+'\n')
        client=Mock(model='fixture')
        client.chat.return_value=dict(text=json.dumps({'status':'not_relevant','mentions':[],
            'relevance_reason':'non_event_content'}),model='fixture',usage={},response_id=None,finish_reason='stop')
        with contextlib.redirect_stdout(io.StringIO()):
            code=extract_latest(client,root/'bronze',root/'silver')
        run=next((root/'silver').iterdir())
        return code,client,json.loads((run/'manifest.json').read_text()),[json.loads(l) for l in (run/'events.jsonl').read_text().splitlines()]

    def test_unusable_text_skips_llm_and_is_logged_as_invalid_page(self):
        code,client,manifest,events=self.run_pipeline(FEED,'https://www.espn.com/watch/player/_/id/123')
        client.chat.assert_not_called()
        self.assertEqual(code,1)
        self.assertEqual(manifest['n_llm_skipped'],1)
        self.assertEqual(manifest['failure_kind'],'source_incomplete')
        self.assertEqual(manifest['outcome_counts'], {'invalid_page': 1})
        self.assertEqual(manifest['n_mentions'], 0)
        self.assertEqual(events[0]['status'],'invalid_page')
        self.assertIsNone(events[0]['relevance_reason'])
        self.assertEqual(events[0]['source_quality_reason'],'generic_sports_feed')

    def test_other_unusable_pages_also_skip_llm(self):
        for text, reason in [('', 'no_source_text'),
                             ('Resumen y análisis automáticos realizados con Inteligencia Artificial. '
                              'Desarrollado por SACS IA', 'summary_boilerplate_only')]:
            with self.subTest(reason=reason):
                _, client, manifest, events = self.run_pipeline(text, 'https://example.org/news')
                client.chat.assert_not_called()
                self.assertEqual(manifest['outcome_counts'], {'invalid_page': 1})
                self.assertEqual(events[0]['source_quality_reason'], reason)

    def test_calendar_not_relevant_requires_review_without_inventing_mentions(self):
        with patch.dict(CITIES['mexico_city'], silver_excluded_event_types=[]):
            code,client,manifest,events=self.run_pipeline(CALENDAR,'https://example.org/eventos')
        client.chat.assert_called_once()
        self.assertEqual(code,1)
        self.assertEqual(manifest['n_review_required'],1)
        self.assertEqual(manifest['failure_kind'],'review_required')
        self.assertEqual(manifest['n_mentions'],0)
        self.assertTrue(events[0]['review_required'])
        self.assertEqual(events[0]['source_content_kind'],'event_calendar')

    def test_calendar_does_not_require_review_when_mass_events_are_excluded(self):
        code,_,manifest,events=self.run_pipeline(CALENDAR,'https://example.org/eventos')
        self.assertEqual(code,0)
        self.assertEqual(manifest['n_mentions'],0)
        self.assertFalse(events[0]['review_required'])
