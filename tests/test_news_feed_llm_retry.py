import unittest
from unittest.mock import Mock, patch

import requests

from pipelines.news_feed_aggregation.llm import LLMClient
from pipelines.news_feed_aggregation.errors import LLMError


class LLMRetryTests(unittest.TestCase):
    def response(self, status, code=None):
        return Mock(status_code=status, json=Mock(return_value=(
            {'ok': True} if status == 200 else {'error': {'code': code}})))

    def client(self):
        with patch.dict('os.environ', {'OPENAI_API_KEY': 'fixture'}, clear=True):
            client = LLMClient()
        self.addCleanup(client.close)
        return client

    @patch('pipelines.news_feed_aggregation.llm.time.sleep')
    def test_transient_errors_recover_with_exponential_delay(self, sleep):
        client = self.client()
        with patch.object(client.session, 'request', side_effect=[
                self.response(500, 'service_unavailable_error'),
                self.response(503), self.response(200)]) as request:
            self.assertEqual(client._request('POST', '/chat/completions', json={'model': 'fixture'}), {'ok': True})
            self.assertEqual(request.call_count, 3)
            self.assertEqual(sleep.call_args_list, [unittest.mock.call(1), unittest.mock.call(2)])
            self.assertEqual(request.call_args_list[0], request.call_args_list[2])

    @patch('pipelines.news_feed_aggregation.llm.time.sleep')
    def test_retry_exhaustion_preserves_provider_error(self, sleep):
        client = self.client()
        with patch.object(client.session, 'request', return_value=self.response(500, 'service_unavailable_error')) as request:
            with self.assertRaises(LLMError) as raised:
                client._request('POST', '/chat/completions')
            self.assertEqual(request.call_count, 3)
            self.assertEqual(sleep.call_count, 2)
            self.assertEqual(raised.exception.status_code, 500)
            self.assertEqual(raised.exception.provider_code, 'service_unavailable_error')

    @patch('pipelines.news_feed_aggregation.llm.time.sleep')
    def test_configuration_and_content_filter_are_not_retried(self, sleep):
        client = self.client()
        for status, code in [(400, 'content_filter'), (401, None), (404, 'DeploymentNotFound'), (400, 'unsupported_parameter')]:
            with self.subTest(status=status, code=code), patch.object(
                    client.session, 'request', return_value=self.response(status, code)) as request:
                with self.assertRaises(LLMError):
                    client._request('POST', '/chat/completions')
                request.assert_called_once()
        sleep.assert_not_called()

    @patch('pipelines.news_feed_aggregation.llm.time.sleep')
    def test_transport_and_rate_limit_retry(self, sleep):
        client = self.client()
        with patch.object(client.session, 'request', side_effect=[
                requests.Timeout(), self.response(429), self.response(200)]) as request:
            self.assertEqual(client._request('POST', '/chat/completions'), {'ok': True})
            self.assertEqual(request.call_count, 3)
