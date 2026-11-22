import unittest

import numpy as np
import torch

from research.chicago.h3_category_graph import GraphCatGRU
from research.chicago.h3_h1 import operators
from research.chicago.models.stage_c import MultiCatGRU


class H3CategoryGraphTests(unittest.TestCase):
    def test_identity_matches_category_gru_and_edges_allow_gradients(self):
        torch.manual_seed(0)
        adj = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]], dtype=np.float32)
        graphs, _ = operators(adj, adj, torch.device("cpu"))
        base = MultiCatGRU(2, 2, 1, n_categories=3)
        model = GraphCatGRU(2, 2, 1, n_categories=3)
        model.load_state_dict(base.state_dict())
        x, static, cal = torch.randn(2, 4, 3, 2), torch.randn(3, 2), torch.randn(2, 1)
        self_pred = model(x, static, cal, graphs=graphs["self"]["supports"][0])
        h3_pred = model(x, static, cal, graphs=graphs["h3"]["supports"][0])
        torch.testing.assert_close(self_pred, base(x, static, cal), atol=0, rtol=0)
        torch.testing.assert_close(h3_pred[:, 2], self_pred[:, 2])
        self.assertFalse(torch.allclose(h3_pred[:, :2], self_pred[:, :2]))
        h3_pred.mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
