import csv
import json
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pyarrow.parquet as pq
import requests
from shapely.geometry import box, mapping

from pipelines.mexico_city import ckan, etl
from pipelines.mexico_city.audit import audit
from pipelines.mexico_city.gold import build as gold
from pipelines.mexico_city.silver import parse_clock, parse_day, silver
from pipelines.mexico_city.sources import bronze, canonical, download, parse_csv
from pipelines.mexico_city.versions import digest, publish, read_json, verify, write_json
from research.mexico_city.dataset import build as dataset, ewm, load_arrays, occurrence_history
from research.mexico_city.evaluation import metrics, paired
from research.mexico_city.main import compare, train


class MexicoCityTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_capture_full_csv_with_schema_drift_and_malformed(self):
        raw = self.root / 'x.csv'
        raw.write_text('fecha_inicio;nuevo\r\n2020-01-01;"a\nb"\r\nshort\r\n2020-01-02;café\r\n', encoding='utf-8-sig')
        table = self.root / 'x.parquet'
        out = parse_csv(raw, table, encoding='utf-8-sig', delimiter=';')
        self.assertEqual((out['parsed'], out['malformed']), (2, 1))
        parsed = pq.read_table(table).to_pylist()
        self.assertEqual([r['_cdmx_row'] for r in parsed], [1, 3])
        self.assertEqual([r['nuevo'] for r in parsed], ['a\nb', 'café'])
        self.assertIn('"row": 2', table.with_suffix('.errors.jsonl').read_text())
        raw.write_text('x;y\n"unterminated\n')
        self.assertTrue(parse_csv(raw, self.root / 'bad.parquet', encoding='utf-8', delimiter=';')['fatal'])

    def test_canonical_and_offline_guard(self):
        spec = {'resources': [{'role': 'crime', 'representation': 'annual', 'year': 2020, 'id': 'fgj',
                               'url': 'https://example.org/source', 'sha256': 'a'*64}]}
        with patch('pipelines.mexico_city.sources.requests.Session') as session:
            with self.assertRaisesRegex(ValueError, 'Network access is off'):
                bronze(spec, self.root / 'b')
            path = self.root / 'plan.json'
            write_json(path, spec)
            etl.main(['--stage', 'bronze', '--snapshot-id', 'b', '--plan', str(path), '--allow-download', '--dry-run'])
            session.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'not both'):
            canonical([*spec['resources'], dict(spec['resources'][0], representation='cumulative', id='also')])

    def test_datastore_response_change_and_truncation(self):
        base = 'https://example.invalid'
        fields = [{ 'id': '_id'}, {'id': 'new_column'}]
        one, two = ({'_id': i, 'new_column': str(i)} for i in (2, 9))
        docs = [(dict(total=2, fields=fields, records=[r]), b'') for r in (one, two)]
        with patch.object(ckan, 'action', side_effect=docs):
            self.assertEqual([batch[1][0]['_id'] for batch in ckan.datastore(None, base, 'a', 1)], [2, 9])
        with patch.object(ckan, 'action', side_effect=[docs[0], (dict(total=3, fields=fields, records=[two]), b'')]):
            with self.assertRaisesRegex(ValueError, 'changed'):
                list(ckan.datastore(None, base, 'a', 1))
        with patch.object(ckan, 'action', return_value=(dict(total=2, fields=fields, records=[]), b'')):
            with self.assertRaisesRegex(ValueError, 'Truncated'):
                list(ckan.datastore(None, base, 'a', 1))
        response = Mock(content=b'{"success":false,"error":{}}')
        with self.assertRaisesRegex(ValueError, 'CKAN action failed'):
            ckan.action(Mock(**{'get.return_value': response}), base, 'package_show')

    def test_http_retry_ungated_range_never_used(self):
        def response(chunks):
            r = Mock(status_code=200, url='https://example.invalid/raw', headers={'Content-Length': '3'})
            r.iter_content.return_value = iter(chunks)
            ctx = Mock()
            ctx.__enter__ = Mock(return_value=r)
            ctx.__exit__ = Mock(return_value=False)
            return ctx

        target = self.root / 'raw'
        client = Mock()
        client.get.side_effect = [requests.ConnectionError(), response([b'x']), response([b'xyz'])]
        with patch('pipelines.mexico_city.sources.time.sleep'):
            self.assertEqual(download(client, 'https://example.invalid/raw', target)['bytes'], 3)
        self.assertEqual(target.read_bytes(), b'xyz')
        self.assertTrue(all('Range' not in ca.kwargs['headers'] for ca in client.get.call_args_list))
        self.assertFalse(target.with_suffix('.part').exists())

    def test_versions_and_dates(self):
        folder = self.root / 'bad'
        with self.assertRaises(RuntimeError), publish(folder, 'gold', {}) as tmp:
            (tmp / 'item').write_text('hello')
            raise RuntimeError('stop')
        self.assertFalse(folder.exists())
        with publish(folder, 'gold', {}) as tmp:
            (tmp / 'item').write_text('hello')
        with self.assertRaises(FileExistsError), publish(folder, 'gold', {}):
            pass
        (folder / 'item').write_text('tampered')
        with self.assertRaisesRegex(ValueError, 'checksums'):
            verify(folder)
        self.assertEqual(parse_day('01/02/2020', '%d/%m/%Y')[0], date(2020, 2, 1))
        self.assertEqual(parse_day('01/02/2020', '%Y-%m-%d')[1], 'invalid')
        self.assertEqual(parse_clock(date(2022, 10, 30), '01:30:00', '%H:%M:%S')[1], 'ambiguous')
        self.assertEqual(parse_clock(date(2022, 4, 3), '02:30:00', '%H:%M:%S')[1], 'nonexistent')
        self.assertEqual(parse_clock(date(2023, 4, 2), '02:30:00', '%H:%M:%S')[1], 'valid')
        self.assertEqual(parse_clock(date(2023, 4, 2), '', '%H:%M:%S')[1], 'date_only')

    def fixture(self):
        raw = self.root / 'fgj.csv'
        start = date(2020, 1, 1)
        with raw.open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['fecha_inicio', 'fecha_hecho', 'delito', 'alcaldia_hecho', 'alcaldia_catalogo', 'longitud', 'latitud', 'new'])
            for i in range(104):
                d = start + timedelta(days=i)
                if i % 5 != 0:
                    w.writerow([d, d-timedelta(days=2), 'ROBO', 'A', 'B', -99.15, 19.43, 'kept'])
            for _ in range(2):
                w.writerow([start, start, 'ROBO', 'B', 'B', -99.1, 19.43, 'same twice'])
            w.writerow([start, start, 'ROBO', 'A', 'A', 19.43, -99.15, 'suspected swapped'])
            w.writerow([start, start, 'ROBO', 'A', 'A', -99.6, 19.4, 'out of CDMX'])
        boundary = self.root / 'boundary.geojson'
        write_json(boundary, dict(type='FeatureCollection', features=[
            dict(type='Feature', properties=dict(code=c, name=c), geometry=mapping(box(x, 19.41, xx, 19.46)))
            for c, x, xx in [('A', -99.18, -99.125), ('B', -99.125, -99.08)]]))
        crime = dict(id='fgj', role='crime', representation='annual', year=2020,
                     path=raw.name, date_formats={'open': '%Y-%m-%d', 'event': '%Y-%m-%d'})
        b = self.root / 'bronze'
        bronze(dict(resources=[crime, dict(id='boundary', role='boundaries', path=boundary.name),
                               dict(crime, id='comparison', role='comparison', compare_fields=['delito', 'new'])]), b, base=self.root)
        dates = [str(start + timedelta(days=i)) for i in (0, 48, 76, 104)]
        plan = dict(fixture_only=True, fixture_district_count=2,
                    boundary=dict(crs='EPSG:4326', code_field='code', name_field='name'),
                    approved_bronze_sha256=verify(b, 'bronze')[1], approved_row_unit='public_fgj_record', approval_note='synthetic',
                    crime_mapping={'Robo': 'theft'}, unmapped='exclude', approved_h3={'h3_8': 'synthetic only'},
                    start=dates[0], end=dates[3], train_end=dates[1], calendar=dict(version='fixture', source='fixture', holidays=[]),
                    coverage_evidence='synthetic date coverage', covered_intervals=[[dates[0], dates[3]]])
        return b, plan, dates

    def test_offline_bronze_to_h3_osm_validation_and_city_smoke(self):
        b, plan, dates = self.fixture()
        a = self.root / 'audit'
        audit(b, a, plan)
        self.assertEqual(read_json(a / 'qc.json')['fgj']['rows_in_identical_groups'], 2)
        self.assertEqual(read_json(a / 'representation_comparisons.json')[0]['only_canonical'], 0)
        s = self.root / 'silver'
        silver(b, s, plan, plan_sha256='fixture')
        loc = pq.read_table(s / 'record_geography.parquet').to_pylist()
        self.assertEqual([p['point_status'] for p in loc[-2:]], ['suspected_swapped', 'outside_cdmx'])
        self.assertTrue(loc[0]['point_catalog_conflict'])
        gd = self.root / 'district'
        gold(s, gd)
        self.assertEqual(np.load(gd / 'crime_total.npy')[0].tolist(), [2, 2])
        self.assertEqual(np.load(gd / 'static_features.npy').shape, (2, 0))
        g = self.root / 'h3'
        poi = self.root / 'pois.geojson'
        point = dict(type='Feature', properties=dict(osm_type='node', osm_id=1, tags={'shop': 'yes', 'amenity': 'cafe'}),
                     geometry=dict(type='Point', coordinates=[-99.15, 19.43]))
        write_json(poi, dict(type='FeatureCollection', features=[point, point, dict(point, properties=dict(point['properties'], osm_type='way'))]))
        metadata = dict(sha256=digest(poi), license='ODbL-1.0', source_url='fixture', attribution='fixture', state_date='2019-01-01',
                        mode='historical', format='osm_poi_geojson', crs='EPSG:4326', buffer_m=1000)
        with self.assertRaisesRegex(ValueError, 'must predate'):
            gold(s, g, support='h3_8', osm_source=poi, osm_plan=dict(metadata, state_date='2021-01-01'))
        self.assertFalse(g.exists())
        gold(s, g, support='h3_8', osm_source=poi, osm_plan=metadata)
        self.assertEqual(len(pq.read_table(g / 'osm_pois.parquet')), 2)
        d = self.root / 'dataset'
        protocol = dict(gold_manifest_sha256=verify(g)[1], status='frozen', approval_note='fixture', window=7,
                        target_clock='investigation_open_day', support='h3_8', start=dates[0], train_end=dates[1],
                        validation_end=dates[2], end=dates[3])
        dataset(g, d, protocol)
        panel = load_arrays(d)
        self.assertEqual(panel.total[0].sum(), 2)
        self.assertGreater(len(panel.area), 2)
        self.assertAlmostEqual(panel.area.sum(), load_area(gd), delta=0.1)
        config = dict(method='gru', width=4, epochs=1, batch_days=2, osm=True, graph='physical')
        bad = self.root / 'test'
        with self.assertRaisesRegex(ValueError, 'predeclared'):
            train(d, bad, config, 'fixture', confirm_test=True)
        x, y = self.root / 'run', self.root / 'baseline'
        train(d, x, config, 'fixture')
        train(d, y, dict(method='ewm'), 'fixture')
        self.assertTrue((x / 'model.pt').is_file())
        self.assertEqual(len(compare(x, y)), 2)
        self.assertEqual(verify(x)[0]['evaluation'], 'validation')
        self.assertEqual(metrics(np.ones((2, 2)), np.zeros((2, 2)), np.array([4, 9]))['5%']['pai'], None)
        self.assertEqual(paired(np.ones((2, 2)), np.ones((2, 2)), np.ones((2, 2)), np.array([4, 9]), block=1, resamples=4)['delta'], 0)

    def test_asof_and_ewm_are_causal(self):
        from research.mexico_city.dataset import Panel
        ts = date(2020, 2, 20)
        start = ts - timedelta(days=3)
        past = dict(event_day=start, open_day=ts-timedelta(days=1), node=0, count=3)
        future = dict(past, open_day=ts, count=99)
        self.assertEqual(occurrence_history([past, future], ts, start, 3, 1).ravel().tolist(), [3, 0, 0])
        args = (None, None, np.array([True, True, False, True]), None, np.array([0, 0, 1, 1]), None)
        x = Panel(np.array([[1], [100], [0], [99]]), *args)
        y = Panel(np.array([[1], [10], [0], [10]]), *args)
        self.assertEqual(ewm(x)[1, 0], ewm(y)[1, 0])
        self.assertTrue(np.isnan(ewm(x)[3, 0]))
        self.assertEqual(x.eligible(1, 1).tolist(), [])


def load_area(path):
    return sum(pq.read_table(path / 'node_index.parquet')['area_km2'].to_pylist())
