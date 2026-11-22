from types import SimpleNamespace
import unittest

import numpy as np

from research.chicago.h3_h2 import poi_views


class H3POITests(unittest.TestCase):
    def test_only_poi_columns_change(self):
        wd = SimpleNamespace(static=np.arange(8, dtype=np.float32).reshape(4, 2), n_static=2, dyn=object())
        counts = np.arange(20).reshape(4, 5)
        counts[:, 4] = 0
        v = poi_views(wd, counts)
        for w in v.values():
            self.assertEqual(w.n_static, 7)
            self.assertIs(w.dyn, wd.dyn)
            np.testing.assert_array_equal(w.static[:, :2], wd.static)
        self.assertEqual(wd.n_static, 2)
        np.testing.assert_array_equal(v["no_poi"].static[:, 2:], 0)
        np.testing.assert_allclose(v["poi"].static[:, 2:].mean(0), 0, atol=1e-7)
        np.testing.assert_array_equal(v["poi"].static[:, -1], 0)
        with self.assertRaises(ValueError):
            poi_views(wd, -np.ones_like(counts))
