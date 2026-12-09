import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pipelines.news_feed_aggregation.enrich import public_url, canonical_url, enrich_page, apply_enrichment
from pipelines.news_feed_aggregation.extract import extract_latest, generate_response
from pipelines.news_feed_aggregation.llm import LLMClient
from pipelines.news_feed_aggregation.extraction_schema import SCHEMA
from pipelines.news_feed_aggregation.validation import validate_mentions


def answer(status='not_relevant'):
    return {'text':json.dumps({'status':status,'mentions':[]}), 'model':'fixture','usage':{'prompt_tokens':10},
            'response_id':'fixture','finish_reason':'stop'}


class FixTests(unittest.TestCase):
    def test_extract_date_cannot_replace_search_date(self):
        page={'published_date':'2026-09-08T13:44:59Z','published_date_source':'tavily_search'}
        record={'status':'ok','canonical_url':'https://example.org/article',
                'article':{'raw_content':'Este martes hubo un bloqueo.',
                           'published_date':'2026-11-25T01:51:59Z'}}
        result=apply_enrichment(page,record)
        self.assertEqual(result['published_date'],page['published_date'])
        self.assertEqual(result['published_date_source'],'tavily_search')
        self.assertEqual(result['extract_published_date_raw'],record['article']['published_date'])
        self.assertNotIn('extract_published_date_raw',page)

    def test_date_evidence_normalizes_typography_but_not_ellipsis_or_year(self):
        text='Este 17 de noviembre hubo bloqueo en Santa Fe.'
        mention={'event_type':'blockade','event_date':'2026-11-17','started_at':None,'ongoing':None,
                 'place_text':'Santa Fe','quote':'bloqueo en Santa Fe',
                 'date_evidence':'este 17 de noviembre','time_evidence':None}
        envelope={'status':'extracted','mentions':[mention]}
        accepted=validate_mentions(envelope,text,published_date='2026-11-18T12:00:00Z')
        self.assertEqual(len(accepted['mentions']),1)
        rejected=validate_mentions(envelope,text)
        self.assertEqual(len(rejected['mentions']),1)
        self.assertIsNone(rejected['mentions'][0]['event_date'])
        self.assertIsNone(rejected['mentions'][0]['event_year'])
        self.assertEqual(rejected['mentions'][0]['date_precision'],'month_day')
        mention['date_evidence']='Este 17...de noviembre'
        rejected=validate_mentions(envelope,text,published_date='2026-11-18T12:00:00Z')
        self.assertIn('date_evidence_not_in_source',rejected['rejected_mentions'][0]['reason_codes'])

    def test_safe_google_url_unwrapping(self):
        self.assertEqual(canonical_url('https://www.google.com/url?q=https%3A%2F%2Fexample.org%2Farticle'),'https://example.org/article')
        for url in ['http://example.org','https://127.0.0.1','https://[::1]','https://host.local','https://user:pass@example.org','https://example.org:8888']:
            self.assertFalse(public_url(url))

    def test_enrichment_cache_and_publication_provenance(self):
        page={'url':'https://example.org/article','text':'snippet','text_kind':'content'}
        response=Mock(status_code=200)
        response.json.return_value={'results':[{'url':page['url'],'raw_content':'Full editorial text',
                                              'published_date':'2026-11-17T12:00:00Z'}],'usage':{'credits':1}}
        with tempfile.TemporaryDirectory() as tmp,patch.dict('os.environ',{'TAVILY_API_KEY':'secret'}),patch('pipelines.news_feed_aggregation.enrich.requests.Session') as session:
            session.return_value.__enter__.return_value.post.return_value=response
            first, record=enrich_page(page,Path(tmp))
            second, cached=enrich_page(page,Path(tmp))
            self.assertEqual(first,second)
            self.assertEqual(first['text_kind'],'tavily_extract')
            self.assertIsNone(first.get('published_date'))
            self.assertEqual(first['extract_published_date_raw'],'2026-11-17T12:00:00Z')
            self.assertFalse(first['extract_published_date_trusted'])
            self.assertFalse(record['cache_hit']);self.assertTrue(cached['cache_hit'])
            session.return_value.__enter__.return_value.post.assert_called_once()

    def test_silver_only_enriches_nonempty_search_snippets(self):
        pages = [
            {'url': 'https://example.org/snippet', 'text_kind': 'content', 'text': 'News snippet',
             'published_date': '2026-11-25T00:00:00Z'},
            {'url': 'https://example.org/body', 'text_kind': 'raw_content', 'text': 'Full article body'},
            {'url': 'https://example.org/empty', 'text_kind': 'content', 'text': ' '},
        ]
        for page in pages:
            page.update(references=[], reference_date='2026-11-25T00:00:00Z')
        client = Mock(model='fixture')
        client.chat.return_value = answer()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()), \
                patch('pipelines.news_feed_aggregation.extract.enrich_page',
                      return_value=(pages[0], {'status': 'ok'})) as enrich:
            root = Path(tmp)
            extract_latest(client, root, root / 'silver', enrich_pages=True,
                           bronze_snapshot=(root / 'bronze', {}, pages))
        enrich.assert_called_once()
        self.assertEqual(enrich.call_args.args[0]['url'], pages[0]['url'])

    def test_schema_is_sent_without_paid_retry(self):
        with patch.dict('os.environ',{'OPENAI_API_KEY':'fixture'},clear=True):
            client=LLMClient()
            body={'choices':[{'message':{'content':'{"status":"not_relevant","mentions":[]}'},'finish_reason':'stop'}]}
            with patch.object(client,'_request',return_value=body) as request:
                client._chat([{'role':'user','content':'JSON'}],response_schema=SCHEMA)
                fmt=request.call_args.kwargs['json']['response_format']
                self.assertEqual(fmt['type'],'json_schema');self.assertTrue(fmt['json_schema']['strict'])
            client.close()

    def test_long_text_chunking_preserves_whole_source(self):
        client=Mock(model='fixture');client.chat.return_value=answer()
        text='a'*65000
        with tempfile.TemporaryDirectory() as tmp:
            result=generate_response(client,'prompt',{'source_text':text},'json_schema',Path(tmp),'page')
            chunks=[json.loads(call.args[0][1]['content'])['source_text'] for call in client.chat.call_args_list]
            self.assertEqual(len(chunks),3)
            self.assertEqual(len(chunks[0])+len(chunks[1][1500:])+len(chunks[2][1500:]),len(text))
            self.assertEqual(result['usage']['prompt_tokens'],30)

    def test_partial_restart_reuses_successful_page(self):
        from pipelines.news_feed_aggregation.errors import LLMError
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bronze=root/'bronze'/'run';(bronze/'test').mkdir(parents=True)
            (bronze/'manifest.json').write_text(json.dumps({'status':'complete','finished_at':'2026-11-25T00:00:00Z','queries':[{'query_id':'test','status':'complete'}]}))
            (bronze/'test'/'results.jsonl').write_text('\n'.join(json.dumps({'rank':i,'result':{'url':f'https://example.org/{i}','content':'news'}}) for i in [1,2]))
            client=Mock(model='fixture');client.chat.side_effect=[answer(),LLMError('filter',status_code=400,provider_code='content_filter')]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(extract_latest(client,root/'bronze',root/'silver'),1)
                client.chat.side_effect=None;client.chat.return_value=answer()
                self.assertEqual(extract_latest(client,root/'bronze',root/'silver'),0)
            self.assertEqual(client.chat.call_count,3)
            manifests=[json.loads(p.read_text()) for p in (root/'silver').glob('*/manifest.json')]
            complete=next(m for m in manifests if m['status']=='complete')
            self.assertEqual(complete['n_response_reused'],1)
            self.assertEqual(complete['new_llm_usage']['prompt_tokens'],10)
