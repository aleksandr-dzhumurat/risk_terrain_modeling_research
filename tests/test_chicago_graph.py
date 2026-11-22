"""Regression tests for spatial identity, temporal leakage and holdout isolation."""
import datetime as dt
import unittest

import numpy as np
import polars as pl
from shapely.geometry import box, mapping

from pipelines.chicago.etl import assign_pois, causal_feats
from research.chicago.graph import adjacency, feature_names, metric, od_windows, prepare, rewire_od, validate_grid


def boundary(area, geom):
    return {"type": "Feature", "properties": {"area_num_1": str(area)}, "geometry": mapping(geom)}


class GraphTests(unittest.TestCase):
    def test_poi_uses_polygon_id_not_order_and_deduplicates(self):
        # Polygon order and IDs intentionally differ. Outside POI must be discarded.
        borders = {"features": [boundary(32, box(0, 0, 1, 1)), boundary(8, box(1, 0, 2, 1))]}
        def poi(oid, x, y):
            return {"properties": {"osm_type": "node", "osm_id": oid, "amenity": "cafe"},
                    "geometry": {"type": "Point", "coordinates": [x, y]}}
        p = poi(1, .5, .5)
        result = assign_pois(borders, {"features": [p, p, poi(2, 1.5, .5), poi(3, 9, 9)]})
        self.assertEqual(result["area"].to_list(), [32, 8])
        self.assertEqual(result.height, 2)

    def test_adjacency_shared_border_not_corner(self):
        borders = {"features": [boundary(8, box(0, 0, 1, 1)), boundary(32, box(1, 0, 2, 1)),
                                  boundary(77, box(2, 1, 3, 2))]}
        a = adjacency(borders)
        self.assertEqual(set(a.select("src_area_id", "dst_area_id").iter_rows()), {(8, 32), (32, 8)})

    def test_current_and_future_values_cannot_affect_past_features(self):
        x = np.arange(80, dtype=float).reshape(40, 2)
        x[:3, 1] = np.nan
        changed = x.copy()
        changed[20:] = 999999
        f, g = causal_feats(x), causal_feats(changed)
        for name in f:
            np.testing.assert_allclose(f[name][:21], g[name][:21], equal_nan=True, err_msg=name)
        self.assertTrue(np.isnan(f["lag1"][0]).all())
        self.assertTrue(np.isnan(f["ewm30_past"][:4, 1]).all())

    def test_hidden_history_and_future_do_not_fit_preprocessing(self):
        names = ["crime_count_lag1", "taxi_pickups_lag1", "poi_shop"]
        x = np.random.default_rng(1).normal(size=(8, 77, 3))
        x[:4, :, 1] = np.nan  # source unavailable in train
        masks = {"train": np.arange(8) < 4}
        z, seen, norm = prepare(x, names, masks, hidden=[5])
        changed = x.copy()
        changed[:, 5, 0] = 1e9
        changed[4:, :, 1] = 1e12
        zz, _, norm2 = prepare(changed, names, masks, hidden=[5])
        self.assertFalse(seen[5])
        self.assertEqual(norm, norm2)
        np.testing.assert_array_equal(z[:, 5, 0], zz[:, 5, 0])
        np.testing.assert_array_equal(z[:4], zz[:4])
        self.assertTrue((z[:, 5, 3] == 1).all())  # explicit crime missing flag
        clean, _, clean_norm = prepare(x, names, masks, hidden=[5], no_poi=True)
        self.assertEqual(clean.shape[-1], 4)
        self.assertNotIn("poi_shop", clean_norm["features"])

    def test_territorial_metric_uses_actual_area_not_number_of_areas(self):
        p = np.array([[9., 1., 0.]])
        y = np.array([[5., 3., 2.]])
        m = metric(p, y, np.array([6., 2., 2.]), budget=.05)
        self.assertAlmostEqual(m["hit"], .5)
        self.assertAlmostEqual(m["selected_share"], .6)
        self.assertAlmostEqual(m["pai"], .5 / .6)

    def test_grid_rejects_duplicate_keys(self):
        day = dt.date(2023, 1, 1)
        areas = pl.DataFrame({"area": range(1, 78)})
        mt = pl.DataFrame({"area": [1] * 77, "day": [day] * 77, "split": ["train"] * 77})
        with self.assertRaisesRegex(ValueError, "one row"):
            validate_grid(mt, areas)

    def test_feature_whitelist_rejects_observed_values(self):
        with self.assertRaisesRegex(ValueError, "missing Gold"):
            feature_names(pl.DataFrame({"target_crime_count": [1], "rideshare_pickups": [5]}))

    def test_od_window_excludes_forecast_day_and_preserves_missing_source(self):
        days = [dt.date(2023, 1, 1) + dt.timedelta(days=i) for i in range(3)]
        od = pl.DataFrame({"day": days, "source": ["rideshare"] * 3, "origin": [1]*3,
                           "destination": [2]*3, "trips": [20, 30, 999999]})
        rides = pl.DataFrame({"day": days, "source": ["rideshare"] * 3})
        e, f = od_windows(od, rides, days)
        self.assertEqual(e["asof_day"].to_list(), days[1:])
        self.assertEqual(e["flow_28d"].to_list(), [20., 50.])
        self.assertTrue(np.isnan(f["od_taxi_out_sum28_past"]).all())
        self.assertTrue(np.isnan(f["od_rideshare_out_sum28_past"][0]).all())

    def test_od_rewire_preserves_each_nodes_degrees_in_both_windows(self):
        weights = np.zeros((2, 77, 77), dtype=np.float32)
        for a in range(77):
            for offset in (1, 2, 3):
                weights[1, a, (a+offset) % 77] = offset + 1
                if offset != 3:
                    weights[0, a, (a+offset) % 77] = offset
        rewired, swaps = rewire_od(weights, np.random.default_rng(123))
        self.assertGreater(swaps, 0)
        self.assertFalse(np.array_equal(weights, rewired))
        for axis in (1, 2):
            np.testing.assert_array_equal((weights > 0).sum(axis), (rewired > 0).sum(axis))
        self.assertTrue((np.diagonal(rewired, axis1=1, axis2=2) == 0).all())


if __name__ == "__main__":
    unittest.main()
