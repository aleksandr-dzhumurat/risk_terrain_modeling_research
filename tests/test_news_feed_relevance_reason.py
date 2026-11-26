import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from pipelines.news_feed_aggregation.validation import validate_mentions, RELEVANCE_REASONS
from pipelines.news_feed_aggregation.extract import generate_response
from pipelines.news_feed_aggregation.extraction_schema import SCHEMA


class RelevanceReasonTests(unittest.TestCase):
    def test_reasons_survive_validation(self):
        for reason in RELEVANCE_REASONS:
            result = validate_mentions({'status':'not_relevant','mentions':[],
                                        'relevance_reason':reason}, 'Source')
            self.assertEqual(result['relevance_reason'], reason)

    def test_invalid_reason_or_incompatible_status_rejected(self):
        for status, reason in [('not_relevant','invented'),
                               ('insufficient_evidence','outside_city'),
                               ('not_relevant',[])]:
            with self.subTest(status=status, reason=reason), self.assertRaises(ValueError):
                validate_mentions({'status':status,'mentions':[],
                                   'relevance_reason':reason}, 'Source')

    def test_legacy_does_not_invent_reason(self):
        result = validate_mentions({'status':'not_relevant','mentions':[]}, 'Source')
        self.assertIsNone(result['relevance_reason'])
        self.assertIn('relevance_reason',SCHEMA['required'])

    def test_insufficient_evidence_has_its_own_reason(self):
        self.assertIn('insufficient_evidence_reason', SCHEMA['required'])
        payload = {'status': 'insufficient_evidence', 'mentions': [],
                   'insufficient_evidence_reason': 'missing_event_location'}
        result = validate_mentions(payload, 'Source')
        self.assertEqual(result['insufficient_evidence_reason'], 'missing_event_location')
        self.assertIsNone(result['relevance_reason'])
        with self.assertRaisesRegex(ValueError, 'invalid_insufficient_evidence_reason'):
            validate_mentions(dict(payload, status='not_relevant'), 'Source')
        self.assertIsNone(validate_mentions({'status': 'insufficient_evidence', 'mentions': []},
                                            'Source')['insufficient_evidence_reason'])

    def test_chunked_response_combines_different_evidence_gaps(self):
        client = Mock()
        client.chat.side_effect = [dict(text=json.dumps({'status': 'insufficient_evidence',
            'mentions': [], 'insufficient_evidence_reason': reason}), model='fixture', usage={},
            response_id=None, finish_reason='stop') for reason in
            ['missing_event_location', 'source_text_incomplete', 'missing_event_location']]
        with tempfile.TemporaryDirectory() as tmp:
            result = generate_response(client, 'prompt', {'source_text': 'x'*65000},
                                       'json_schema', Path(tmp), 'page')
        self.assertEqual(json.loads(result['text'])['insufficient_evidence_reason'], 'multiple_or_unclear')

    def test_chunked_response_keeps_or_combines_reasons(self):
        for reasons, expected in [(['outside_city']*3,'outside_city'),
                                  (['outside_city','non_event_content','outside_city'],'other_not_relevant')]:
            responses = [dict(text=json.dumps({'status':'not_relevant','mentions':[],
                          'relevance_reason':reason}), model='fixture', usage={},
                          response_id=None, finish_reason='stop') for reason in reasons]
            client = Mock()
            client.chat.side_effect=responses
            with tempfile.TemporaryDirectory() as tmp:
                result=generate_response(client,'prompt',{'source_text':'x'*65000},
                                         'json_schema',Path(tmp),'page')
            self.assertEqual(json.loads(result['text'])['relevance_reason'],expected)
