import asyncio
import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from pipelines.news_feed_aggregation import google_api
from pipelines.news_feed_aggregation.geocode import CITIES, classify, geocode_mentions, latest_silver


def feature(name='Santa Fe', identity='fixture', kind='neighborhood', coords=None, country='MX'):
    return {'type': 'Feature', 'geometry': {'type': 'Point', 'coordinates': coords or [-99.26, 19.36]},
            'properties': {'mapbox_id': identity, 'feature_type': kind, 'name': name,
                           'context': {'country': {'country_code': country}}}}


class GeocodeTests(unittest.IsolatedAsyncioTestCase):
    async def test_google_country_bounds_and_viewport(self):
        def handle(request):
            self.assertEqual(request.url.params['components'], 'country:mx')
            self.assertIn('bounds', request.url.params)
            return httpx.Response(200, json={'status': 'OK', 'results': [{
                'place_id': 'google-fixture', 'types': ['neighborhood', 'political'],
                'address_components': [{'long_name': 'Santa Fe', 'types': ['neighborhood']},
                    {'long_name': 'Mexico', 'short_name': 'MX', 'types': ['country']}],
                'geometry': {'location': {'lng': -99.26, 'lat': 19.36}, 'viewport': {
                    'southwest': {'lng': -99.3, 'lat': 19.3}, 'northeast': {'lng': -99.2, 'lat': 19.4}}}}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            result = await google_api.forward_geocode_candidates('Santa Fe', city='CDMX',
                country_code='mx', bbox=CITIES['mexico_city']['bbox'], language='es',
                google_api_key='secret', client=client)
        selected = classify(result['response'], 'Santa Fe', CITIES['mexico_city'])['selected']
        self.assertEqual(selected['provider_id'], 'google-fixture')
        self.assertEqual(selected['extent_role'], 'viewport')
        self.assertEqual(selected['bbox'], [-99.3, 19.3, -99.2, 19.4])

    async def test_google_quota_error_is_sanitized(self):
        def handle(request):
            return httpx.Response(200, json={'status': 'OVER_QUERY_LIMIT', 'error_message': 'secret'})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            result = await google_api.forward_geocode_candidates('Santa Fe', city='CDMX',
                country_code='mx', bbox=CITIES['mexico_city']['bbox'], language='es',
                google_api_key='secret', client=client)
        self.assertEqual(result['error'], 'OVER_QUERY_LIMIT')
        self.assertNotIn('secret', str(result))

    async def test_duplicate_places_only_call_google_once_and_cache_skip(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {'GOOGLE_MAPS_API_KEY': 'fixture-secret'}):
            root = Path(tmp); source = root / 'silver'; source.mkdir()
            manifest = {'status': 'partial', 'finished_at': '2026-11-24T18:00:00+00:00'}
            (source / 'manifest.json').write_text(json.dumps(manifest))
            raw = '\n'.join(json.dumps({'place_text': 'Santa Fe', 'page_id': f'p{i}', 'mention_index': 0,
                                       'event_type': 'blockade', 'event_date': '2026-11-17', 'quote': 'fixture quote'}) for i in range(2))
            (source / 'mentions.jsonl').write_text(raw)
            result = {'status': 'ok', 'response': {'features': [feature()]}}
            with patch.object(google_api, 'forward_geocode_candidates', new=AsyncMock(return_value=result)) as api:
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(await geocode_mentions(source, manifest, root / 'geo', 'mexico_city'), 0)
                    self.assertEqual(await geocode_mentions(source, manifest, root / 'geo', 'mexico_city'), 0)
                api.assert_awaited_once()
            out = next((root / 'geo').iterdir())
            rows = [json.loads(x) for x in (out / 'places.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertTrue(all(x['status'] == 'geocoded' for x in rows))
            self.assertTrue(all(x['event_type'] == 'mass_event' and x['quote'] == 'fixture quote' for x in rows))
            self.assertEqual(json.loads((out / 'manifest.json').read_text())['layer'], 'gold')
            self.assertEqual((source / 'mentions.jsonl').read_text(), raw)
            self.assertNotIn('fixture-secret', ''.join(p.read_text() for p in out.iterdir()))


class PlaceSelectionTests(unittest.TestCase):
    def test_area_center_is_not_event_location(self):
        result = classify({'features': [feature()]}, 'Santa Fe', CITIES['mexico_city'])
        self.assertEqual(result['selected']['precision'], 'neighbourhood')
        self.assertIn('representative_point', result['selected'])
        self.assertFalse(result['selected']['administrative_membership_verified'])

    def test_ambiguous_coarse_foreign_and_wrong_area(self):
        result = classify({'features': [feature(), feature(identity='other', coords=[-99.25,19.35])]}, 'Santa Fe', CITIES['mexico_city'])
        self.assertEqual(result['status'], 'ambiguous')
        result = classify({'features': [feature(kind='place')]}, 'Santa Fe', CITIES['mexico_city'])
        self.assertEqual(result['status'], 'needs_review')
        for f in [feature(country='US'), feature(coords=[0,0]), feature(name='Unrelated')]:
            self.assertNotEqual(classify({'features':[f]}, 'Santa Fe', CITIES['mexico_city'])['status'], 'geocoded')

    def test_latest_finalized_partial_is_usable_instead_of_older_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for name, status, time in [('old','complete','10:00'),('new','partial','11:00')]:
                p=root/name;p.mkdir()
                (p/'manifest.json').write_text(json.dumps({'status':status,'finished_at':f'2026-11-24T{time}:00+00:00'}))
                (p/'mentions.jsonl').write_text('')
            (root/'unfinished').mkdir()
            self.assertEqual(latest_silver(root)[0].name, 'new')
