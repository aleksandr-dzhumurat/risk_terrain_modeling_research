import argparse
import datetime as dt
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import polars as pl
from shapely.geometry import box, mapping

from pipelines.chicago.etl import prepare_crime_events, run_gold, run_poi, run_silver
from pipelines.chicago.versions import activate, build_version, check_crime_reload, current_version, digest, hashes, validate_snapshot, write_json


class VersionTests(unittest.TestCase):
    def args(self, root, version='v1'):
        return argparse.Namespace(out=str(root), version=version, silver_version=None,
            start=dt.date(2023, 1, 1), end=dt.date(2023, 1, 4))

    def seed_bronze(self, root):
        features = [{"type": "Feature", "properties": {"area_num_1": str(i), "community": f"Area {i}"},
                     "geometry": mapping(box(-87.9+i*.001,41.8,-87.9+(i+1)*.001,41.801))} for i in range(1,78)]
        write_json(root/'bronze/boundaries/community_areas.json', {'type':'FeatureCollection','features':features})
        crime = {'id':'12','date':'2023-01-02T17:34:00.000','primary_type':'THEFT', 'description':'OVER $500',
                 'domestic':False,'arrest':True,'community_area':'1','latitude':'41.8005','longitude':'-87.8985',
                 'iucr':'0820','block':'001XX TEST ST','location_description':'STREET','case_number':'XX12'}
        write_json(root/'bronze/crimes/2023-01.json',[crime])
        write_json(root/'bronze/trips/rideshare-2023.json',[{'day':'2023-01-01','o':'1','d':'2','trips':'20'}])
        # Outside the requested Gold interval: must be filtered, not indexed into its OD tensor.
        write_json(root/'bronze/trips/taxi-2024.json',[{'day':'2024-01-01','o':'1','d':'2','trips':'10'}])
        write_json(root/'bronze/osm/poi.geojson',{'type':'FeatureCollection','features':[
            {'type':'Feature','properties':{'osm_type':'node','osm_id':1,'amenity':'cafe'},
             'geometry':{'type':'Point','coordinates':[-87.8985,41.8005]}}]})

    def test_full_silver_gold_lineage_pin_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.seed_bronze(root)
            # Existing data must survive the first migration as a legacy version.
            (root/'silver').mkdir();pl.DataFrame({'original':[1]}).write_parquet(root/'silver/old.parquet')
            (root/'gold').mkdir();pl.DataFrame({'original':[2]}).write_parquet(root/'gold/old.parquet')
            run_silver(self.args(root,'s1'))
            self.assertTrue((root/'silver').is_symlink())
            self.assertEqual(current_version(root,'silver'),'s1')
            legacy=list((root/'versions/silver').glob('legacy-*'))
            self.assertEqual(len(legacy),1)
            self.assertTrue((legacy[0]/'data/old.parquet').exists())
            events=pl.read_parquet(root/'silver/crime_events.parquet')
            self.assertEqual(events['iucr'][0],'0820')
            self.assertEqual(events['event_datetime'][0].hour,17)
            self.assertTrue(events['coordinates_available'][0])
            run_gold(self.args(root,'g1'))
            manifest=validate_snapshot(root/'versions/gold/g1')
            self.assertEqual(manifest['silver_version'],'s1')
            repo = Path(__file__).resolve().parents[1]
            self.assertEqual(manifest['code_sha256'], {
                f'pipelines/chicago/{name}.py': digest(repo / f'pipelines/chicago/{name}.py')
                for name in ('versions', 'etl', 'constants', 'socrata', 'io')
            })
            gold_hashes=hashes(root/'gold')
            table=pl.read_parquet(root/'gold/model_table.parquet')
            self.assertEqual(table.height,3*77)
            self.assertTrue(np.isnan(table['taxi_pickups_lag1'].to_numpy()).all())
            # A POI refresh creates another Silver snapshot, not an in-place mutation.
            old_silver=hashes(root/'versions/silver/s1/data')
            run_poi(self.args(root,'s2'))
            self.assertEqual(old_silver,hashes(root/'versions/silver/s1/data'))
            self.assertEqual(current_version(root,'silver'),'s2')
            self.assertEqual(gold_hashes,hashes(root/'gold'))
            args=self.args(root,'g2');args.silver_version='s1'
            run_gold(args)
            self.assertEqual(validate_snapshot(root/'versions/gold/g2')['silver_version'],'s1')
            activate(root,'gold','g1')
            self.assertEqual(current_version(root,'gold'),'g1')
            self.assertEqual(gold_hashes,hashes(root/'gold'))

    def test_failed_build_keeps_active_version_and_unlocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.seed_bronze(root)
            run_silver(self.args(root,'good'))
            old=hashes(root/'silver')
            def failing(args):
                d=Path(args.out)/'silver';d.mkdir();pl.DataFrame({'broken':[1]}).write_parquet(d/'partial.parquet')
                raise RuntimeError('test failure')
            with self.assertRaisesRegex(RuntimeError,'test failure'):
                build_version(self.args(root,'bad'),'silver',failing)
            self.assertEqual(current_version(root,'silver'),'good')
            self.assertEqual(old,hashes(root/'silver'))
            self.assertFalse((root/'.layers.lock').exists())
            self.assertFalse((root/'versions/silver/bad').exists())

    def test_source_changes_abort_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.seed_bronze(root)
            def mutation(args):
                d=Path(args.out)/'silver';d.mkdir();pl.DataFrame({'x':[1]}).write_parquet(d/'x.parquet')
                write_json(root/'bronze/crimes/2023-01.json',[])
            with self.assertRaisesRegex(RuntimeError,'inputs changed'):
                build_version(self.args(root),'silver',mutation)
            self.assertFalse((root/'silver').exists())

    def test_existing_versions_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.seed_bronze(root);run_silver(self.args(root))
            with self.assertRaisesRegex(ValueError,'already exists'):
                run_silver(self.args(root))

    def test_incomplete_reload_blocks_silver(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.seed_bronze(root)
            write_json(root/'metadata/crimes_reload/run/manifest.json',{'status':'running'})
            with self.assertRaisesRegex(ValueError,'finish/resume'):
                run_silver(self.args(root))
            self.assertFalse((root/'silver').exists())

    def test_corrupted_snapshot_cannot_be_activated(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);self.seed_bronze(root);run_silver(self.args(root))
            (root/'versions/silver/v1/data/crime_events.parquet').write_bytes(b'corrupt')
            with self.assertRaisesRegex(ValueError,'files changed'):
                activate(root,'silver','v1')

    def test_old_bronze_keeps_typed_null_spatial_fields(self):
        raw=pl.DataFrame({'id':['1'],'date':['2023-01-01T01:00:00.000'],'community_area':['1'],
                          'primary_type':['THEFT'],'description':['X'],'domestic':[False],'arrest':[False]})
        events=prepare_crime_events(raw)
        self.assertEqual(events.schema['latitude'],pl.Float64)
        self.assertIsNone(events['latitude'][0])
        self.assertFalse(events['coordinates_available'][0])
        self.assertEqual(events['event_datetime'][0].hour,1)


if __name__=='__main__':
    unittest.main()
