import os
import unittest
from unittest.mock import patch

from pipelines.news_feed_aggregation.llm import LLMClient, LLMError


class LLMConfigTests(unittest.TestCase):
    def test_filtered_error_is_safe_and_structured(self):
        env = {'OPENAI_API_KEY': 'fixture'}
        with patch.dict(os.environ, env, clear=True):
            client = LLMClient()
            try:
                response = unittest.mock.Mock(status_code=400)
                response.json.return_value = {'error': {'code': 'content_filter', 'param': 'prompt',
                    'message': 'Content policy filter: private news text fixture'}}
                with patch.object(client.session, 'request', return_value=response):
                    with self.assertRaises(LLMError) as caught:
                        client._chat([{'role': 'user', 'content': 'fixture'}])
                self.assertEqual(caught.exception.provider_code, 'content_filter')
                self.assertNotIn('private news', str(caught.exception))
            finally:
                client.close()

    def test_low_resource_and_cli_precedence(self):
        env = {'OPENAI_API_KEY': 'fixture', 'OPENAI_API_BASE': 'https://fixture.services.ai.azure.com/openai/v1',
               'AZURE_OPENAI_LOW_RESORCE_DEPLOYMENT': 'gpt-4.1-mini',
               'AZURE_OPENAI_DEPLOYMENT': 'expensive'}
        with patch.dict(os.environ, env, clear=True):
            for kwargs, expected in [({}, 'gpt-4.1-mini'), ({'model': 'openai/custom'}, 'custom'),
                                     ({'deployment': 'explicit', 'model': 'other'}, 'explicit')]:
                client = LLMClient(**kwargs)
                try:
                    self.assertEqual(client.model, expected)
                finally:
                    client.close()

    def test_legacy_fallback(self):
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'fixture', 'AZURE_OPENAI_DEPLOYMENT': 'legacy'}, clear=True):
            client = LLMClient()
            try:
                self.assertEqual(client.model, 'legacy')
            finally:
                client.close()
