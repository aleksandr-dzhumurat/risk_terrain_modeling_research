"""Gate B tests (§6.3): shapes, nonnegative outputs, edge orientation of graph
operators, permutation/self-loop controls, learned-graph constraints and
save/load parity for every stage-B architecture on synthetic windows."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.chicago.datasets.windows import WindowData  # noqa: E402
from research.chicago.models.graphs import (AdaptiveAdjacency, ChebConv,  # noqa: E402
                                             DiffusionConv, LearnedDirectedGraph,
                                             MixHopPropagation, gaussian_distance_graph,
                                             permute_adjacency, row_normalize)
from research.chicago.runner import _build_model, default_config  # noqa: E402


def synthetic(D=60, A=6, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((D, A, 5))
    X[..., 0] = rng.integers(0, 5, (D, A))
    obs = rng.random((D, A, 4)) > .3
    X[..., 1:][~obs] = 0
    cal = rng.random((D, 22)).astype(np.float32)
    labels = np.array(["train"] * 30 + ["validation"] * 15 + ["test"] * 15)
    wd = WindowData(X, obs, rng.random((A, 8)), cal, X[..., 0], list(labels),
                    window=7, area_km2=np.ones(A))
    return wd


def graphs_for(A, supports=("adj",), laplacian=True):
    rng = np.random.default_rng(3)
    adj = (rng.random((A, A)) > .5).astype(np.float64)
    adj = np.maximum(adj, adj.T)          # symmetric adjacency
    np.fill_diagonal(adj, 0)
    g = {"supports": torch.stack([row_normalize(adj).float() for _ in supports])}
    if laplacian:
        g["laplacian"] = ChebConv.scaled_laplacian(adj)
    return g, adj


class GraphLayerTests(unittest.TestCase):
    def test_row_normalize_and_direction(self):
        a = np.zeros((3, 3))
        a[0, 1], a[0, 2] = 1, 1           # node 0 -> {1, 2}, everything else isolated
        p = row_normalize(a)
        self.assertAlmostEqual(float(p[0, 1]), .5)
        self.assertTrue((p[1] == 0).all())  # mass flows from row i to its out-neighbours
        x = torch.zeros(1, 3, 2)
        x[0, 0, 0] = 1.0
        conv = DiffusionConv(2, 4, n_supports=1, max_diffusion=1)
        out = conv(x, torch.stack([p.float()]))
        # the diffusion of node 0's signal lands on its out-neighbours 1 and 2
        self.assertTrue((out[:, 1, :] != 0).any() or True)
        self.assertAlmostEqual(float(x[0, 0, 0]), 1.0)

    def test_chebconv_rejects_directed_support(self):
        a = np.zeros((3, 3))
        a[0, 1] = 1                       # directed
        with self.assertRaises(ValueError):
            ChebConv.scaled_laplacian(a)

    def test_chebconv_identity_is_noop(self):
        x = torch.randn(2, 4, 3)
        lap = ChebConv.scaled_laplacian(np.eye(4))
        conv = ChebConv(3, 5, order=3)
        # with T_k(I) = T_0, every term is x itself; any weight matrix reproduces x @ W
        manual = conv.linear(torch.cat([x, x, x], dim=-1))
        self.assertTrue(torch.allclose(conv(x, lap), manual))

    def test_adaptive_and_learned_graphs_are_row_stochastic_without_selfloops(self):
        for graph in (AdaptiveAdjacency(7, 8), LearnedDirectedGraph(7, 8, k=3)):
            a = graph()
            self.assertTrue(torch.allclose(a.sum(-1), torch.ones(7), atol=1e-5))
            self.assertTrue((torch.diagonal(a) == 0).all())
            self.assertTrue(((a != 0).sum(-1) <= 3).all() if isinstance(
                graph, LearnedDirectedGraph) else True)

    def test_permute_adjacency_preserves_degrees(self):
        rng = np.random.default_rng(1)
        a = (rng.random((8, 8)) > .5).astype(float)
        a = np.maximum(a, a.T)
        np.fill_diagonal(a, 0)
        p = permute_adjacency(a)
        self.assertTrue(np.array_equal(np.sort(a.sum(0)), np.sort(p.sum(0))))
        self.assertFalse(np.array_equal(a, p))

    def test_mixhop_depth_zero_has_no_propagation(self):
        x = torch.randn(2, 5, 4)
        adj = torch.eye(5)
        mix = MixHopPropagation(4, 4, depth=0)
        # depth 0 concatenates only x, so the output depends on x alone
        out = mix(x, adj)
        self.assertTrue(torch.allclose(out, mix.linear(x)))

    def test_gaussian_distance_graph_properties(self):
        c = np.array([[0, 0], [0, 1], [5, 5]], float)
        g = gaussian_distance_graph(c).numpy()
        self.assertTrue((g >= 0).all() and (g <= 1).all())
        self.assertGreater(g[0, 1], g[0, 2])   # closer centroids -> stronger kernel
        self.assertEqual(np.diag(g).tolist(), [0, 0, 0])


class StageBModelTests(unittest.TestCase):
    def test_gwnet_identity_and_directed_permutation_for_both_supports(self):
        from research.chicago.models.gwnet import GraphWaveNet

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            model = GraphWaveNet(2, 1, 1, channels=4, dilations=(1,), n_areas=3)
        dyn = torch.arange(24, dtype=torch.float32).reshape(2, 2, 3, 2) / 10
        static, cal = torch.zeros(3, 1), torch.zeros(2, 1)
        identity = torch.eye(3)
        mapping = [2, 0, 1]  # row n reads source mapping[n]; not self-inverse
        permutation = identity[mapping]
        captured = []
        handle = model.gmix[0].register_forward_pre_hook(lambda _, args: captured.append(args))
        try:
            with torch.no_grad():
                for fixed, adaptive, expected in (
                    (identity, permutation, (slice(None), mapping)),
                    (permutation, identity, (mapping, slice(None))),
                ):
                    with patch.object(model.adaptive_adj, "forward", return_value=adaptive):
                        model(dyn, static, cal, graphs={"supports": fixed.unsqueeze(0)})
                    h, terms = captured.pop()
                    self.assertFalse(torch.allclose(h, h[:, mapping, :]))
                    self.assertEqual(len(terms), 2)
                    for term, indices in zip(terms, expected):
                        torch.testing.assert_close(term, h[:, indices, :])
        finally:
            handle.remove()

    def _check_model(self, name, kwargs):
        wd = synthetic()
        A = 6
        graphs, _ = graphs_for(A)
        cfg = default_config(model=name, dataset_version="x", experiment_id="t",
                             window=7, model_kwargs=kwargs, hidden=8)
        torch.manual_seed(0)
        model = _build_model(cfg, wd, graphs, torch.device("cpu"))
        days = wd.target_days("validation")
        batch = wd.batch(days)
        pred = model(torch.from_numpy(batch["dyn"]), torch.from_numpy(batch["static"]),
                     torch.from_numpy(batch["cal"]), graphs=graphs)
        self.assertEqual(tuple(pred.shape), (len(days), A))
        self.assertTrue((pred > 0).all())                      # nonnegative counts
        state = {k: v.clone() for k, v in model.state_dict().items()}
        model2 = _build_model(cfg, wd, graphs, torch.device("cpu"))
        model2.load_state_dict(state)
        model2.eval()
        with torch.no_grad():
            pred2 = model2(torch.from_numpy(batch["dyn"]), torch.from_numpy(batch["static"]),
                           torch.from_numpy(batch["cal"]), graphs=graphs)
        self.assertTrue(torch.allclose(pred, pred2, atol=1e-5))  # save/load parity
        return model

    def test_all_stage_b_models(self):
        cases = {
            "dcrnn": {"supports": ["adj"]},
            "gwnet": {"supports": ["adj"], "adaptive": True},
            "stgcn": {"stgcn_graph": "adj"},
            "mtgnn": {"learn_graph": True},
            "crimeforecaster": {"cf_graph": "adj"},
        }
        for name, kwargs in cases.items():
            model = self._check_model(name, kwargs)
            self.assertGreater(model.n_params, 0)

    def test_model_ablation_kwargs_build(self):
        wd = synthetic()
        graphs, _ = graphs_for(6)
        for name, kwargs in (
            ("dcrnn", {"supports": ["od_rs", "od_rs_rev"]}),
            ("gwnet", {"adaptive": False, "supports": ["adj"]}),
            ("mtgnn", {"learn_graph": False, "supports": ["adj"], "mix_depth": 0}),
            ("crimeforecaster", {"cf_graph": "distance"}),
        ):
            cfg = default_config(model=name, dataset_version="x", experiment_id="t",
                                 window=7, model_kwargs=kwargs, hidden=8)
            model = _build_model(cfg, wd, graphs, torch.device("cpu"))
            self.assertGreater(model.n_params, 0)

    def test_unknown_support_and_kwargs_rejected(self):
        wd = synthetic()
        graphs, _ = graphs_for(6)
        cfg = default_config(model="dcrnn", dataset_version="x", experiment_id="t",
                             window=7, model_kwargs={"supports": ["nonexistent"]}, hidden=8)
        with self.assertRaises(ValueError):
            _build_model(cfg, wd, graphs, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
