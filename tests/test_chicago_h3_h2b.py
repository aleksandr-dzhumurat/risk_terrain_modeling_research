from types import SimpleNamespace
import unittest

import numpy as np

from research.chicago.h3_h2b import context_views


class H3CommunityContextTests(unittest.TestCase):
    def test_join_and_permutation_only_change_context_slots(self):
        wd = SimpleNamespace(static=np.ones((4, 7), np.float32), n_static=7, dyn=object())
        hex_areas = np.array([8, 3, 8, 4])
        area_ids = np.array([4, 8, 6, 3])
        z = np.arange(8, dtype=np.float32).reshape(4, 2)
        views, perm = context_views(wd, hex_areas, area_ids, z)
        self.assertEqual(set(perm), set(perm.values()))
        self.assertTrue(all(k != v for k, v in perm.items()))
        self.assertEqual(context_views(wd, hex_areas, area_ids, z)[1], perm)
        for view in views.values():
            self.assertIs(view.dyn, wd.dyn)
            self.assertEqual(view.n_static, 9)
            np.testing.assert_array_equal(view.static[:, :7], wd.static)
        np.testing.assert_array_equal(views["hafusion"].static[:, 7:], z[[1, 3, 1, 0]])
        np.testing.assert_array_equal(views["zero_context"].static[:, 7:], 0)
        by_id = dict(zip(area_ids, z))
        np.testing.assert_array_equal(views["shuffled_context"].static[:, 7:], [by_id[perm[k]] for k in hex_areas])
        with self.assertRaises(ValueError):
            context_views(wd, np.array([99, 3, 8, 4]), area_ids, z)
