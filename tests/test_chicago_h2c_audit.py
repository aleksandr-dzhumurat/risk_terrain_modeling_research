import unittest

import numpy as np
import polars as pl

from research.chicago.h2c_audit import count_grid, prior_cumsum


class H2cAuditTests(unittest.TestCase):
    def test_strictly_prior_including_warmup(self):
        x = np.array([[1, 0], [2, 1], [4, 0], [999, 1]])
        np.testing.assert_array_equal(prior_cumsum(x, 2), [[0, 0], [1, 0], [3, 1], [6, 1]])
        np.testing.assert_array_equal(prior_cumsum(x > 0, 2), [[0, 0], [1, 0], [2, 1], [2, 1]])

    def test_grid_rejects_duplicate_keys(self):
        f = pl.DataFrame({"day": [0, 0], "trips": [2, 3]})
        with self.assertRaises(ValueError):
            count_grid(f, ("day",), (2,))
