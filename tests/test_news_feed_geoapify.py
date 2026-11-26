import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import httpx

from pipelines.news_feed_aggregation.geoapify_api import forward_geocode_candidates
from pipelines.news_feed_aggregation.geocode import classify, geocode_mentions
from pipelines.news_feed_aggregation.geocode_batch import select_runs


class GeoapifyTests(unittest.IsolatedAsyncioTestCase):
    async def test_gold_provider_fingerprint_and_skip(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'silver'
            source.mkdir()
            manifest = {'city': 'mexico_city', 'status': 'partial'}
            (source / 'manifest.json').write_text(json.dumps(manifest))
            (source / 'mentions.jsonl').write_text(json.dumps({'place_text': 'Iztapalapa',
                'event_type': 'mass_event', 'event_date': None, 'event_month': 11}) + '\n')
            with patch.dict('os.environ', {'GEOAPIFY_TOKEN': 'test-key'}), patch(
                'pipelines.news_feed_aggregation.geoapify_api.forward_geocode_candidates',
                new_callable=AsyncMock, return_value={'status': 'ok', 'response': {'features': []}}) as api:
                self.assertEqual(await geocode_mentions(source, manifest, root / 'gold',
                    'mexico_city', provider='geoapify'), 0)
                self.assertEqual(await geocode_mentions(source, manifest, root / 'gold',
                    'mexico_city', provider='geoapify'), 0)
                self.assertEqual(api.await_count, 1)
            gold = next((root / 'gold').iterdir())
            payload = json.loads((gold / 'places.jsonl').read_text())
            self.assertEqual(payload['geocoder'], 'geoapify_geocoding')
            self.assertEqual(payload['event_month'], 11)
            self.assertEqual(json.loads((gold / 'manifest.json').read_text())['input']['geocoder_version'],
                     'geoapify_geocoding_gold_v8')

    async def test_filters_normalization_and_no_secret_persisted(self):
        def handler(request):
            self.assertEqual(request.url.params['filter'], 'countrycode:mx|rect:-100,18,-98,21')
            return httpx.Response(200, json={'features': [{
                'geometry': {'type': 'Point', 'coordinates': [-99.1, 19.4]},
                'properties': {'place_id': 'district-1', 'name': 'Iztapalapa',
                               'country_code': 'mx', 'result_type': 'district',
                               'rank': {'confidence': .95},
                               'datasource': {'attribution': '© OpenStreetMap contributors'}}}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with patch('pipelines.news_feed_aggregation.geoapify_api.asyncio.sleep', new_callable=AsyncMock):
                result = await forward_geocode_candidates('Iztapalapa', city='Ciudad de México',
                    country_code='MX', bbox=[-100, 18, -98, 21], language='es',
                    geoapify_token='secret-test-key', client=client)
        self.assertNotIn('secret-test-key', json.dumps(result))
        classified = classify(result['response'], 'Iztapalapa', {'bbox': [-100, 18, -98, 21], 'country_code': 'mx'})
        self.assertEqual(classified['status'], 'geocoded')
        self.assertIn('datasource', classified['selected'])
        result['response']['features'][0]['properties']['match_code']['confidence'] = 'low'
        self.assertEqual(classify(result['response'], 'Iztapalapa',
            {'bbox': [-100, 18, -98, 21], 'country_code': 'mx'})['status'], 'needs_review')

    async def test_retries_and_safe_error(self):
        requests = []
        def handler(request):
            requests.append(request)
            return httpx.Response(503, text='sensitive provider message')
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with patch('pipelines.news_feed_aggregation.geoapify_api.asyncio.sleep', new_callable=AsyncMock):
                result = await forward_geocode_candidates('x', city='x', country_code='mx',
                    bbox=[-100, 18, -98, 21], language='es', geoapify_token='secret', client=client)
        self.assertEqual(len(requests), 3)
        self.assertEqual(result['http_status'], 503)
        self.assertNotIn('sensitive', json.dumps(result))

    def test_manifest_pins_batch_cutoff(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for day in range(1, 5):
                folder = root / str(day)
                folder.mkdir()
                (folder / 'mentions.jsonl').write_text('')
                (folder / 'manifest.json').write_text(json.dumps({'city': 'mexico_city',
                    'status': 'partial', 'finished_at': f'2026-11-0{day}T00:00:00Z'}))
            self.assertEqual([p.name for p, _ in select_runs(root, 'mexico_city', 2,
                root / '3/manifest.json')], ['2', '3'])


class GeoapifyStrategyTests(unittest.IsolatedAsyncioTestCase):
    async def test_wrong_type_fallback_and_dedup(self):
        calls=[]
        def feature(kind,name,identifier):
            return dict(geometry=dict(type='Point',coordinates=[-99.1,19.4]),
                properties=dict(place_id=identifier,name=name,country_code='mx',result_type=kind,
                                rank=dict(confidence=.95,confidence_street_level=.95)))
        def handler(request):
            q=request.url.params;calls.append(dict(q))
            self.assertEqual(q['filter'],'countrycode:mx|rect:-100,18,-98,21')
            if len(calls)==1:
                self.assertEqual(q['type'],'street');self.assertEqual(q['street'],'Calzada Ermita')
                self.assertNotIn('text',q)
                return httpx.Response(200,json=dict(features=[feature('city','Ciudad de México','city')]))
            return httpx.Response(200,json=dict(features=[feature('street','Calzada Ermita','street')]*2))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with patch('pipelines.news_feed_aggregation.geoapify_api.asyncio.sleep',new_callable=AsyncMock):
                result=await forward_geocode_candidates('Calzada Ermita, colonia Ejemplo',city='Ciudad de México',country_code='mx',bbox=[-100,18,-98,21],language='es',geoapify_token='private-key',client=client,
                    plan=dict(kind='street',name='Calzada Ermita',poi=False))
        self.assertEqual(len(calls),2)
        self.assertEqual(len(result['response']['features']),2)
        self.assertFalse(result['response']['features'][0]['properties']['type_compatible'])
        self.assertNotIn('private-key',json.dumps(result))
        row=classify(result['response'],'Calzada Ermita',dict(bbox=[-100,18,-98,21],country_code='mx'),
                     dict(place_name='Calzada Ermita',place_type='street',location_relation='at'))
        self.assertEqual(row['status'],'geocoded')
        self.assertEqual(row['selected']['provider_id'],'street')

    def test_structured_address_and_locality(self):
        from pipelines.news_feed_aggregation.geoapify_api import query_strategies,compatible_type
        strategies=query_strategies('número 1110 de la avenida Tamaulipas, Álvaro Obregón','Ciudad de México','mx',
            dict(kind='address',name='unidad Infonavit',poi=False))
        q=strategies[0][1]
        self.assertEqual(q['housenumber'],'1110')
        self.assertEqual(q['street'],'avenida Tamaulipas')
        self.assertNotIn('text',q)
        q=query_strategies('Cuauhtémoc, Cuauhtémoc','Ciudad de México','mx',dict(kind='district',name='Cuauhtémoc'))[0][1]
        self.assertEqual(q['type'],'locality')
        self.assertEqual(q['text'].count('Cuauhtémoc'),1)
        self.assertFalse(compatible_type('district','street'))
        self.assertFalse(compatible_type('intersection','street'))

    async def test_bounded_fallback_keeps_low_precision(self):
        calls=[]
        def handler(request):
            calls.append(request)
            return httpx.Response(200,json=dict(features=[dict(geometry=dict(type='Point',coordinates=[-99.1,19.4]),
                properties=dict(place_id='city',name='Ciudad de México',country_code='mx',result_type='city',rank=dict(confidence=1)))]))
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with patch('pipelines.news_feed_aggregation.geoapify_api.asyncio.sleep',new_callable=AsyncMock):
                result=await forward_geocode_candidates('Ermita, Colonia X',city='Ciudad de México',country_code='mx',bbox=[-100,18,-98,21],language='es',geoapify_token='test',client=client,plan=dict(kind='street',name='Ermita'))
        self.assertEqual(len(calls),3)
        self.assertEqual(len(result['response']['features']),1)
        self.assertFalse(result['response']['features'][0]['properties']['type_compatible'])
