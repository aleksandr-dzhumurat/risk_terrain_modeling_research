import unittest
from unittest.mock import patch

import numpy as np

from research.chicago import h3_categories as cat
from research.chicago.common import evaluate


class H3CategoryTests(unittest.TestCase):
    def test_train_only_mapping_and_conservation(self):
        x = np.zeros((4, 2, 3), dtype=np.int32)
        x[:2, :, 0] = 1
        x[2:, :, 1] = 20
        x[..., 2] = 1
        with patch.object(cat, "THRESHOLDS", (4, 2, 2)):
            y, labels = cat.collapse(x, ["kept", "only_future", "other"], np.arange(2))
        self.assertEqual(labels, ["kept", "other"])
        np.testing.assert_array_equal(y.sum(-1), x.sum(-1))
        np.testing.assert_array_equal(y[..., 1], x[..., 1:].sum(-1))

    def test_ewm_ignores_earlier_and_target_days(self):
        y = np.array([1000, 2, 3, 1000], dtype=np.int32).reshape(4, 1, 1)
        a = 2 ** (-1 / 30)
        np.testing.assert_allclose(cat.bounded_ewm(y, np.array([3]), window=2), (3 + 2*a)/(1+a))

    def test_macro_excludes_pool_and_matches_individual_pai(self):
        y = np.zeros((3, 20, 3), dtype=np.int32)
        y[0, 2, 0] = 4
        y[1, 3, 1] = 1
        y[2, 0, 1] = 2
        area = np.ones(20)
        pred = y.astype(np.float32)
        pred[2, 1, 1] = 3
        expected = np.mean([evaluate(pred[..., c], y[..., c], area)["pai@5%"] for c in range(2)])
        self.assertAlmostEqual(cat.macro_pai(pred, y, area), expected, places=3)
        self.assertEqual(cat.macro_delta(pred, pred, y, area, resamples=50), {"delta": 0., "ci95": [0., 0.]})
