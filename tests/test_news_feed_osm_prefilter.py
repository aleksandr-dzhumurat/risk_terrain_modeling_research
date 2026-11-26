import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest
from pipelines.news_feed_aggregation.osm_prefilter import OSMIndex, VERSION, name_key
from pipelines.news_feed_aggregation.cities import CITIES


class OSMPreSearchTests(unittest.TestCase):
    def index(self,folder,features):
        p=folder/'index.sqlite';conn=sqlite3.connect(p)
        conn.executescript('CREATE TABLE metadata(payload TEXT); CREATE TABLE features(id TEXT,name TEXT,kind TEXT,geometry TEXT,nodes TEXT,tags TEXT); CREATE TABLE names(key TEXT,id TEXT);')
        conn.execute('INSERT INTO metadata VALUES (?)',(json.dumps(dict(version=VERSION,city='mexico_city',bbox=CITIES['mexico_city']['bbox'])),))
        for f in features:
            conn.execute('INSERT INTO features VALUES(?,?,?,?,?,?)',(f['id'],f['name'],f['kind'],json.dumps(f['geometry']),json.dumps(f.get('nodes',[])),json.dumps(f.get('tags',{}))))
            conn.execute('INSERT INTO names VALUES(?,?)',(name_key(f['name']),f['id']))
        conn.commit();conn.close();return OSMIndex(p,'mexico_city')

    def street(self,id,name,nodes):
        return dict(id=id,name=name,kind='street',nodes=nodes,geometry=dict(type='LineString',coordinates=[[n[1],n[2]] for n in nodes]))

    def test_crossing_requires_shared_node(self):
        with TemporaryDirectory() as tmp:
            a=self.street('a','Calle Cruz Verde',[[1,-99.2,19.3],[2,-99.19,19.31]])
            b=self.street('b','Cruz Blanca',[[2,-99.19,19.31],[3,-99.18,19.3]])
            idx=self.index(Path(tmp),[a,b]);plan=dict(kind='intersection',name='Cruz Verde y Cruz Blanca',query='Cruz Verde y Cruz Blanca')
            hint=idx.hint(plan)
            self.assertTrue(hint['applied'])
            self.assertEqual(hint['center'],[-99.19,19.31])
        with TemporaryDirectory() as tmp:
            b['nodes'][0][0]=99
            self.assertFalse(self.index(Path(tmp),[a,b]).hint(plan)['applied'])

    def test_ambiguous_disconnected_streets_not_used(self):
        with TemporaryDirectory() as tmp:
            features=[self.street('a','Ermita',[[1,-99.2,19.3],[2,-99.19,19.31]]),self.street('b','Ermita',[[3,-99.1,19.3],[4,-99.09,19.31]])]
            result=self.index(Path(tmp),features).hint(dict(kind='street',name='Ermita',query='Ermita'))
            self.assertFalse(result['applied']);self.assertEqual(result['reason'],'disconnected_roads')

    def test_no_guessed_district_and_no_park_substitution(self):
        with TemporaryDirectory() as tmp:
            f=dict(id='p',name='Bosque',kind='poi',geometry=dict(type='Point',coordinates=[-99.2,19.3]),tags=dict(amenity='food_court'))
            idx=self.index(Path(tmp),[f]);plan=dict(kind='park',name='Bosque',query='Bosque')
            self.assertFalse(idx.hint(plan)['applied'])
            self.assertFalse(idx.hint(dict(kind='poi',name='Bosque',query='Bosque'),dict(district='Unknown district'))['applied'])

    def test_city_mismatch_and_mutation(self):
        with TemporaryDirectory() as tmp:
            idx=self.index(Path(tmp),[])
            with self.assertRaises(ValueError):OSMIndex(idx.path,'belgrade')
            with idx.path.open('ab') as f:f.write(b'changed')
            with self.assertRaises(ValueError):idx.find('anything')


class OSMGoogleIntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_hint_is_pinned_and_passed_without_changing_silver(self):
        from types import SimpleNamespace
        from unittest.mock import AsyncMock,patch
        from pipelines.news_feed_aggregation.geocode import geocode_mentions
        with TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'silver';source.mkdir()
            manifest=dict(city='mexico_city',status='complete')
            (source/'manifest.json').write_text(json.dumps(manifest))
            mention=dict(place_text='Museo Prueba',event_type='arrest',geo_entity=dict(place_name='Museo Prueba',place_type='museum',location_relation='at'))
            (source/'mentions.jsonl').write_text(json.dumps(mention)+'\n')
            hint=dict(version=VERSION,applied=True,query='Museo Prueba, Contexto OSM',center=[-99.2,19.3],bbox=[-99.21,19.29,-99.19,19.31])
            index=SimpleNamespace(meta=dict(version=VERSION),sha256='index-digest',hint=lambda *args:dict(hint))
            feature=dict(geometry=dict(type='Point',coordinates=[-99.2,19.3]),properties=dict(provider_id='p',name='Museo Prueba',feature_type='poi',context=dict(country=dict(country_code='mx')),match_code=dict(confidence='not_provided')))
            api=AsyncMock(return_value=dict(status='ok',response=dict(features=[feature])))
            with patch.dict('os.environ',{'GOOGLE_MAPS_API_KEY':'test'}),patch('pipelines.news_feed_aggregation.osm_prefilter.load_index',return_value=index),patch('pipelines.news_feed_aggregation.google_api.search_place_candidates',api):
                await geocode_mentions(source,manifest,root/'gold','mexico_city',provider='google',osm_index=root/'index.sqlite')
            self.assertEqual(api.await_count,1)
            self.assertEqual(api.call_args.args[0],hint['query'])
            self.assertEqual(api.call_args.kwargs['bias_radius'],1500)
            folder=next((root/'gold').iterdir())
            result=json.loads((folder/'places.jsonl').read_text())
            self.assertEqual(result['place_text'],mention['place_text'])
            self.assertTrue(result['osm_prefilter']['google_point_in_hint_bounds'])
            cfg=json.loads((folder/'manifest.json').read_text())
            self.assertEqual(cfg['input']['osm_prefilter']['index_sha256'],'index-digest')
