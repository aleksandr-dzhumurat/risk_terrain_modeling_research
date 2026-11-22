import unittest

import numpy as np
import torch

from research.chicago.h3_h1 import BUILDERS, operators
from research.chicago.models.graphs import graph_mm


class H3H1Tests(unittest.TestCase):
    def test_sparse_orientation(self):
        s = torch.tensor([[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]])
        x = torch.arange(12, dtype=torch.float32).reshape(2, 3, 2)
        torch.testing.assert_close(graph_mm(s.to_sparse(), x), x[:, [1, 2, 0]])

    def test_sparse_dense_parity_and_all_parameters_used(self):
        a = np.zeros((5, 5), np.float32)
        a[0, 1] = a[1, 0] = a[1, 2] = a[2, 1] = 1
        g, _ = operators(a, a, torch.device("cpu"))
        g = g["h3"]
        dense = {"laplacian": g["laplacian"].to_dense(), "supports": tuple(x.to_dense() for x in g["supports"])}
        x, static, cal = torch.rand(2, 4, 5, 2), torch.rand(5, 2), torch.rand(2, 3)
        for name, build in BUILDERS.items():
            with self.subTest(model=name):
                model = build(2, 2, 3, hidden=16)
                y = model(x, static, cal, graphs=g)
                torch.testing.assert_close(y, model(x, static, cal, graphs=dense))
                y.mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
