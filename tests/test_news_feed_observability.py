import json
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from pipelines.news_feed_aggregation import observability as obs
from pipelines.news_feed_aggregation.llm import LLMClient


class ObservabilityTests(unittest.TestCase):
    def test_disabled_does_not_import_sdk(self):
        import builtins
        original = builtins.__import__
        def guarded(name, *args, **kwargs):
            if name.startswith('langsmith'):
                raise AssertionError('SDK imported while tracing disabled')
            return original(name, *args, **kwargs)
        with patch.dict(os.environ, {}, clear=True), patch('builtins.__import__', side_effect=guarded):
            obs.configure()
            with obs.span('disabled') as trace:
                self.assertIsNone(trace.id)

    @unittest.skipUnless(importlib.util.find_spec('langsmith'), 'optional observability extra not installed')
    def test_enabled_trace_hierarchy_usage_and_content_policy(self):
        env = {'LANGSMITH_TRACING': 'YeS', 'LANGSMITH_API_KEY': 'fake-tracing-key',
               'OPENAI_API_KEY': 'fake-llm-key', 'LANGSMITH_PROJECT': 'fixture'}
        trees = []
        def make_tree(**kwargs):
            tree = Mock(id=f'id-{len(trees)}')
            trees.append((kwargs, tree))
            return tree
        response = {'text': 'private answer', 'model': 'actual-model', 'finish_reason': 'stop',
                    'usage': {'prompt_tokens': 10, 'completion_tokens': 2, 'total_tokens': 12}, 'response_id': 'fixture'}
        with patch.dict(os.environ, env, clear=True), patch.object(obs, '_client', Mock()), \
                patch('langsmith.run_trees.RunTree', side_effect=make_tree):
            c = LLMClient()
            try:
                with patch.object(c, '_chat', return_value=response):
                    with obs.span('root'):
                        result = c.chat([{'role': 'user', 'content': 'private news'}])
                self.assertEqual(result['trace_id'], 'id-1')
                self.assertIs(trees[1][0]['parent_run'], trees[0][1])
                self.assertNotIn('private news', repr(trees[1][0]))
                outputs = trees[1][1].end.call_args.kwargs['outputs']
                self.assertNotIn('private answer', repr(outputs))
                self.assertEqual(outputs['usage_metadata']['total_tokens'], 12)
                trees[1][1].add_metadata.assert_called_with({'ls_model_name': 'actual-model'})
                trees[1][1].post.assert_called_once()
                trees[1][1].patch.assert_called_once()
            finally:
                c.close()

    @unittest.skipUnless(importlib.util.find_spec('langsmith'), 'optional observability extra not installed')
    def test_errors_keep_only_exception_type_and_reraise(self):
        with patch.dict(os.environ, {'LANGSMITH_TRACING': 'on', 'LANGSMITH_API_KEY': 'fake'}, clear=True), \
                patch.object(obs, '_client', Mock()), patch('langsmith.run_trees.RunTree') as constructor:
            with self.assertRaises(ValueError):
                with obs.span('failed'):
                    raise ValueError('secret error message')
            self.assertEqual(constructor.return_value.end.call_args.kwargs['error'], 'ValueError')

    def test_missing_key_rejected_before_network(self):
        with patch.dict(os.environ, {'LANGSMITH_TRACING': '1'}, clear=True):
            with self.assertRaisesRegex(ValueError, 'LANGSMITH_API_KEY'):
                obs.configure()

    def test_explicit_cost_with_cached_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'prices.json'
            path.write_text(json.dumps({'fixture': {'input_per_million': 2,
                'cached_input_per_million': 1, 'output_per_million': 4}}))
            with patch.dict(os.environ, {'LANGSMITH_MODEL_PRICES_FILE': str(path)}, clear=True):
                usage = obs.usage_metadata({'prompt_tokens': 100, 'completion_tokens': 10,
                    'prompt_tokens_details': {'cached_tokens': 20}}, 'fixture')
                self.assertAlmostEqual(usage['total_cost'], .00022)
