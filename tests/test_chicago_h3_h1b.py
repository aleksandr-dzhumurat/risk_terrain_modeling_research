import unittest

import torch

from research.chicago.h3_h1b import BUILDERS, TopKGraph, learned_message


class H3LearnedGraphTests(unittest.TestCase):
    def test_chunking_and_dense_message_parity(self):
        for kind in ("wave", "mtgnn"):
            torch.manual_seed(7)
            model = TopKGraph(17, kind, k=4, chunk=3)
            src, w = model()
            model.chunk = 17
            src2, w2 = model()
            torch.testing.assert_close(src, src2)
            torch.testing.assert_close(w, w2)
            self.assertFalse(bool((src == torch.arange(17)[:, None]).any()))
            torch.testing.assert_close(w.sum(1), torch.ones(17))
            x = torch.randn(2, 17, 6)
            dense = torch.zeros(17, 17).scatter(1, src, w)
            torch.testing.assert_close(learned_message(x, src, w), torch.einsum("ij,bjf->bif", dense, x))

    def test_learned_support_receives_gradient(self):
        for name, build in BUILDERS.items():
            with self.subTest(architecture=name):
                torch.manual_seed(5)
                m = build(2, 2, 3, hidden=16, learn=True, n_nodes=20)
                y = m(torch.rand(2, 7, 20, 2), torch.rand(20, 2), torch.rand(2, 3))
                self.assertEqual(y.shape, (2, 20))
                y.mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
                self.assertGreater(m.graph_learner.a.grad.abs().sum().item(), 0.)
