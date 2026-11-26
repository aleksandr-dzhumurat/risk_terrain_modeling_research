import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pipelines.news_feed_aggregation.validation import editorial_text, validate_mentions
from pipelines.news_feed_aggregation.extract import extract_latest
from pipelines.news_feed_aggregation.enrich import enrich_page
from pipelines.news_feed_aggregation.llm import LLMClient


class MarkdownRecoveryTests(unittest.TestCase):
    def test_visible_markdown_and_script_removal(self):
        text='El **17 de noviembre de 2026** hubo bloqueo en [Santa Fe](https://example.org).\n\n<script>invented event</script>\n\n## Comments\nReader evidence'
        plain=editorial_text(text)
        self.assertIn('17 de noviembre de 2026',plain)
        self.assertIn('Santa Fe',plain)
        self.assertNotIn('https://example.org',plain)
        self.assertNotIn('invented event',plain)
        self.assertNotIn('Reader evidence',plain)
        mention={'event_type':'blockade','event_date':'2026-11-17','started_at':None,'ongoing':None,
                 'place_text':'Santa Fe','quote':'hubo bloqueo en Santa Fe',
                 'date_evidence':'17 de noviembre de 2026','time_evidence':None}
        result=validate_mentions({'status':'extracted','mentions':[mention]},text)
        self.assertEqual(len(result['mentions']),1)

    def test_quote_window_retains_late_support(self):
        quote=' '.join(['testigo']*60)+' dispararon contra el vehículo en Santa Fe'
        text='El 17 de noviembre de 2026 '+quote
        mention={'event_type':'shooting','event_date':'2026-11-17','started_at':None,'ongoing':None,
                 'place_text':'Santa Fe','quote':quote,'date_evidence':'17 de noviembre de 2026','time_evidence':None}
        result=validate_mentions({'status':'extracted','mentions':[mention]},text)
        clean=result['mentions'][0]
        self.assertIn('dispararon',clean['quote'])
        self.assertLessEqual(len(clean['quote'].split()),50)
        self.assertEqual(clean['original_quote'],quote)

    def make_source(self, root):
        path=root/'bronze'/'run';(path/'test').mkdir(parents=True)
        (path/'manifest.json').write_text(json.dumps({'status':'complete','finished_at':'2026-11-25T00:00:00Z','queries':[{'query_id':'test','status':'complete'}]}))
        (path/'test'/'results.jsonl').write_text(json.dumps({'rank':1,'result':{'url':'https://example.org/news','raw_content':'El **bloqueo** en Santa Fe'}})+'\n')

    def test_incomplete_response_persisted_and_usage_counted(self):
        for finish in ['content_filter','length']:
            with self.subTest(finish=finish),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);self.make_source(root)
                client=Mock(model='fixture')
                client.chat.return_value={'text':'{"status":','finish_reason':finish,'model':'fixture','response_id':'id',
                                          'usage':{'prompt_tokens':12,'completion_tokens':3,'total_tokens':15}}
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(extract_latest(client,root/'bronze',root/'silver'),1)
                run=next((root/'silver').iterdir())
                response=next(p for p in run.glob('*.response.json') if '.chunk' not in p.name)
                self.assertEqual(json.loads(response.read_text())['finish_reason'],finish)
                manifest=json.loads((run/'manifest.json').read_text())
                self.assertEqual(manifest['new_llm_usage']['total_tokens'],15)
                event=json.loads((run/'events.jsonl').read_text())
                self.assertEqual(event['finish_reason'],finish)

    def test_revalidate_only_has_no_paid_calls(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.make_source(root)
            client=Mock(model='fixture')
            client.chat.return_value={'text':'{"status":"insufficient_evidence","mentions":[]}',
                'finish_reason':'stop','model':'fixture','response_id':'id','usage':{'total_tokens':1}}
            with contextlib.redirect_stdout(io.StringIO()):
                extract_latest(client,root/'bronze',root/'silver')
                client.chat.side_effect=AssertionError('paid call')
                # Force a validation-version mismatch while keeping cached source and response.
                with patch('pipelines.news_feed_aggregation.extract.VALIDATION_VERSION','test_new'):
                    self.assertEqual(extract_latest(client,root/'bronze',root/'silver',revalidate_only=True),0)
            self.assertEqual(client.chat.call_count,1)

    def test_enrichment_offline_miss_never_requests(self):
        with tempfile.TemporaryDirectory() as tmp,patch('requests.Session') as session:
            _,record=enrich_page({'url':'https://example.org/news','text':'test'},Path(tmp),offline=True)
            self.assertEqual(record['status'],'not_cached')
            session.assert_not_called()

    def test_empty_filtered_output_preserves_finish_reason(self):
        with patch.dict('os.environ',{'OPENAI_API_KEY':'fixture'},clear=True):
            client=LLMClient()
            with patch.object(client,'_request',return_value={'choices':[{'message':{'content':None},'finish_reason':'content_filter'}],
                                                            'usage':{'total_tokens':10}}):
                result=client._chat([{'role':'user','content':'test'}])
                self.assertEqual(result['finish_reason'],'content_filter')
                self.assertEqual(result['usage']['total_tokens'],10)
            client.close()
