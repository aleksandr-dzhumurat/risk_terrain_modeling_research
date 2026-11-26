import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from pipelines.news_feed_aggregation.extract import extract_latest
from pipelines.news_feed_aggregation import observability as obs
from pipelines.news_feed_aggregation.compare_models import select_runs


class LabelTests(unittest.TestCase):
    def test_labels_persist_and_do_not_invalidate_page_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);bronze=root/'bronze'/'run';(bronze/'test').mkdir(parents=True)
            (bronze/'manifest.json').write_text(json.dumps({'status':'complete','finished_at':'2026-11-25T00:00:00Z','queries':[{'query_id':'test','status':'complete'}]}))
            (bronze/'test'/'results.jsonl').write_text(json.dumps({'rank':1,'result':{'url':'https://example.org/news','content':'source'}})+'\n')
            client=Mock(model='mini')
            client.chat.return_value={'text':'{"status":"not_relevant","mentions":[]}', 'model':'actual-mini',
                                      'response_id':'fixture','usage':{},'finish_reason':'stop'}
            with contextlib.redirect_stdout(io.StringIO()):
                extract_latest(client,root/'bronze',root/'silver')
                extract_latest(client,root/'bronze',root/'silver',comparison_id='case-1',model_variant='baseline')
                extract_latest(client,root/'bronze',root/'silver',comparison_id='case-1',model_variant='baseline')
            self.assertEqual(client.chat.call_count,1)
            self.assertEqual(len(list((root/'silver').iterdir())),2)
            run=next(p.parent for p in (root/'silver').glob('*/run.json') if json.loads(p.read_text()).get('comparison_id'))
            for name in ['run.json','manifest.json']:
                data=json.loads((run/name).read_text())
                self.assertEqual(data['comparison_id'],'case-1');self.assertEqual(data['model_variant'],'baseline')
            self.assertEqual(json.loads((run/'manifest.json').read_text())['n_response_reused'],1)
            selected=select_runs(root/'silver',city='mexico_city',comparison_id='case-1',variant='baseline')
            self.assertEqual(len(selected),1)
            self.assertFalse(select_runs(root/'silver',city='mexico_city',comparison_id='other'))

    @unittest.skipUnless(importlib.util.find_spec('langsmith'),'optional SDK unavailable')
    def test_langsmith_labels_are_on_root_and_children_and_reset(self):
        trees=[]
        def tree(**kwargs):
            trees.append(kwargs);return Mock(id=str(len(trees)))
        @obs.observe('silver.fixture')
        def run(*,comparison_id=None,model_variant=None):
            with obs.span('child'):
                pass
            return 0
        with patch.dict(os.environ,{'LANGSMITH_TRACING':'true','LANGSMITH_API_KEY':'fixture'},clear=True),patch.object(obs,'_client',Mock()),patch('langsmith.run_trees.RunTree',side_effect=tree):
            run(comparison_id='case-1',model_variant='baseline')
            run()
        for record in trees[:2]:
            self.assertEqual(record['extra']['metadata']['comparison_id'],'case-1')
            self.assertEqual(record['extra']['metadata']['model_variant'],'baseline')
            self.assertIn('comparison_id:case-1',record['tags'])
        self.assertNotIn('comparison_id',trees[2]['extra']['metadata'])
