import unittest

import numpy as np
import torch

from research.chicago.h3_spatial import H3SAGE, WINDOW, history_features, neighbor_mean, shuffled_adj, support, torch_support


class H3SpatialTests(unittest.TestCase):
    def test_features_strictly_past_and_limited_to_window(self):
        x = np.arange(90, dtype=np.float32).reshape(45, 2)
        t = 40
        x2 = x.copy()
        x2[np.r_[:t-WINDOW, t:len(x)]] = 999
        a, b = history_features(x), history_features(x2)
        for k in a:
            np.testing.assert_array_equal(a[k][t-WINDOW], b[k][t-WINDOW])
        np.testing.assert_array_equal(a["lag1"][t-WINDOW], x[t-1])
        np.testing.assert_array_equal(a["lag28"][t-WINDOW], x[t-28])

    def test_support_and_rewire(self):
        adj = np.zeros((10, 10), np.float32)
        i = np.arange(9)
        adj[i, (i+1) % 9] = adj[(i+1) % 9, i] = 1
        shuffled = shuffled_adj(adj)
        self.assertFalse(np.array_equal(adj, shuffled))
        np.testing.assert_array_equal(shuffled, shuffled.T)
        np.testing.assert_array_equal(shuffled.sum(0), adj.sum(0))
        np.testing.assert_array_equal(shuffled.diagonal(), 0)
        x = np.arange(20).reshape(2, 10)
        p = neighbor_mean(x, support(adj), isolate_self=True)
        np.testing.assert_array_equal(p[:, 0], (x[:, 8] + x[:, 1]) / 2)
        np.testing.assert_array_equal(p[:, 9], x[:, 9])

    def test_sparse_forward_parity_and_grad(self):
        model = H3SAGE(2, 2, 3, hidden=4)
        x, s, c = torch.rand(2, 5, 3, 2), torch.rand(3, 2), torch.rand(2, 3)
        identity = torch_support(support(np.eye(3)), torch.device("cpu"))
        torch.testing.assert_close(model(x, s, c, identity), model(x, s, c))
        adj = torch_support(support(np.ones((3, 3)) - np.eye(3)), torch.device("cpu"))
        p = model(x, s, c, adj)
        self.assertEqual(p.shape, (2, 3))
        p.mean().backward()
        self.assertTrue(all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters()))
