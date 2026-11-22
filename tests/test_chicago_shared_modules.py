"""Regression checks for the extracted Chicago metric and Parquet contracts."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import polars as pl

from research.chicago.evaluation import budget_select, day_hits, evaluate, paired_delta
from research.chicago.prediction_io import save_hex_predictions


class ChicagoEvaluationTests(unittest.TestCase):
    def test_area_budget_keeps_crossing_cell_and_breaks_ties_by_index(self):
        np.testing.assert_array_equal(
            budget_select(np.array([1., 1., np.nan, 0.]), np.array([3., 4., 2., 1.]), .5),
            [True, True, False, False],
        )

    def test_metrics_ignore_empty_days_in_selected_share(self):
        pred = np.array([[2., 1.], [1., 2.]])
        y = np.array([[2., 2.], [0., 0.]])
        area = np.array([2., 8.])
        hits, share = day_hits(pred, y, area, .05)
        np.testing.assert_array_equal(hits, [2., 0.])
        np.testing.assert_array_equal(share, [.2, 0.])
        self.assertEqual(evaluate(pred, y, area)['pai@5%'], 2.5)
        self.assertEqual(paired_delta(pred, pred, y, area, resamples=10),
                         {'delta': 0., 'ci95': [0., 0.]})


class ChicagoPredictionIOTests(unittest.TestCase):
    def test_hex_predictions_keep_legacy_keys_order_and_dtypes(self):
        days = pl.DataFrame({'day_index': [8, 2, 4], 'day': ['d8', 'd2', 'd4']})
        hexes = pl.DataFrame({'hex_index': [1, 0], 'h3_cell': ['b', 'a'], 'area': [4, 7]})
        with TemporaryDirectory() as tmp:
            output = Path(tmp) / 'predictions.parquet'
            save_hex_predictions(output, days, hexes, np.array([2, 8]),
                                 np.array([[1, 2], [3, 4]], dtype=np.int64),
                                 np.array([[.25, .5], [.75, 1.]], dtype=np.float32))
            result = pl.read_parquet(output)
        self.assertEqual(result.columns, ['day_index', 'day', 'hex_index', 'h3_cell', 'area', 'y', 'pred'])
        self.assertEqual(result.dtypes[-2:], [pl.Int64, pl.Float32])
        self.assertEqual(result.rows(), [(2, 'd2', 0, 'a', 7, 1, .25), (2, 'd2', 1, 'b', 4, 2, .5),
                                         (8, 'd8', 0, 'a', 7, 3, .75), (8, 'd8', 1, 'b', 4, 4, 1.)])

    def test_legacy_entry_points_reexport_shared_functions(self):
        from pipelines.chicago import etl as chicago
        from research.chicago import geo as chicago_geo
        from research.chicago import common

        self.assertIs(chicago.budget_select, budget_select)
        self.assertIs(chicago.day_hits, day_hits)
        self.assertIs(chicago_geo._save_hex_preds, save_hex_predictions)
        self.assertIs(common.evaluate, evaluate)
        self.assertIs(common.paired_delta, paired_delta)
