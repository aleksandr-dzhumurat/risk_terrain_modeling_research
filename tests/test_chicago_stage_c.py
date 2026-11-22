"""Stage-C tests (§6.4): multi-category outputs, totals reconciliation,
category vocabulary causality, homophily-from-train-only, save/load parity."""
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.chicago.datasets.windows import WindowData  # noqa: E402
from research.chicago.models.stage_c import HAGEN, MultiCatGRU, StaticBaseline  # noqa: E402
from research.chicago.models.graphs import row_normalize  # noqa: E402
from research.chicago.runner import homophily_similarity  # noqa: E402


def synth(D=60, A=6, C=4, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.random((D, A, 5))
    ycat = rng.integers(0, 4, (D, A, C)).astype(float)
    obs = np.ones((D, A, 4), bool)
    cal = rng.random((D, 22)).astype(np.float32)
    labels = np.array(["train"] * 30 + ["validation"] * 15 + ["test"] * 15)
    wd = WindowData(X, obs, rng.random((A, 8)), cal, ycat.sum(-1), list(labels),
                    window=7, area_km2=np.ones(A), y_categories=ycat)
    return wd, ycat, labels


class StageCTests(unittest.TestCase):
    def test_deepcrime_training_prediction_and_checkpoint(self):
        from research.chicago.runner import _build_model, default_config

        wd, _, _ = synth()
        cfg = default_config(model="deepcrime_crime_only", target="categories", hidden=8)
        model = _build_model(cfg, wd, graphs={}, device=torch.device("cpu"))
        days = wd.target_days("validation")[:9]  # cross the inference chunk boundary
        batch = wd.batch(days)
        inputs = [torch.from_numpy(batch[k]) for k in ("dyn", "static", "cal")]
        cat_win = torch.from_numpy(wd.batch_cat(days))
        pred = model(*inputs, cat_win=cat_win)
        self.assertEqual(tuple(pred.shape), (9, 6, 4))
        self.assertTrue(torch.isfinite(pred).all() and (pred > 0).all())
        loss = torch.nn.functional.poisson_nll_loss(
            pred, torch.from_numpy(wd.targets_cat(days)).float(), log_input=False)
        loss.backward()
        self.assertTrue(torch.isfinite(model.category_gate.grad).all())
        self.assertGreater(float(model.category_gate.grad.abs().sum()), 0)
        fresh = _build_model(cfg, wd, graphs={}, device=torch.device("cpu"))
        fresh.load_state_dict(model.state_dict())
        np.testing.assert_allclose(fresh.predict_days(wd, days), pred.detach().numpy(), atol=1e-6)

    def test_deepcrime_ablations(self):
        from research.chicago.models.deepcrime import DeepCrimeCrimeOnly

        wd, _, _ = synth()
        day = wd.target_days("validation")[:1]
        batch = wd.batch(day)
        inputs = [torch.from_numpy(batch[k]) for k in ("dyn", "static", "cal")]
        cw = torch.from_numpy(wd.batch_cat(day))
        altered = cw.clone()
        altered[..., 1] += 5
        for coupled in (False, True):
            torch.manual_seed(0)
            model = DeepCrimeCrimeOnly(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=8,
                                       n_categories=4, category_coupling=coupled)
            with torch.no_grad():
                a = model(*inputs, cat_win=cw)
                b = model(*inputs, cat_win=altered)
            self.assertEqual(torch.allclose(a[..., 0], b[..., 0]), not coupled)
            if coupled:
                # The control shares all other weights and uses the last state.
                last = DeepCrimeCrimeOnly(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=8,
                                          n_categories=4, use_attention=False)
                last.load_state_dict({k: v for k, v in model.state_dict().items()
                                      if not k.startswith("attention.")})
                self.assertFalse(np.allclose(last.predict_days(wd, day), a.numpy()))

    def test_category_windows_exclude_target_future_and_hidden_history(self):
        wd, ycat, labels = synth()
        t = wd.target_days("validation")[0]

        def make(y):
            return WindowData(np.zeros((60, 6, 5)), np.ones((60, 6, 4), bool),
                              wd.static, wd.cal, y.sum(-1), list(labels), window=7,
                              hidden_areas=[1], y_categories=y)

        changed = ycat.copy()
        changed[t:] += 100
        changed[:, 1] += 100
        original, altered = make(ycat), make(changed)
        day = np.array([t])
        np.testing.assert_array_equal(original.batch_cat(day), altered.batch_cat(day))
        np.testing.assert_array_equal(altered.batch_cat(day)[:, :, 1], 0)
        np.testing.assert_array_equal(altered.targets_cat(day), changed[day])

    def test_window_category_targets_and_totals(self):
        wd, ycat, labels = synth()
        days = wd.target_days("validation")
        self.assertEqual(wd.n_categories, 4)
        self.assertEqual(wd.targets_cat(days).shape, (len(days), 6, 4))
        self.assertTrue(np.array_equal(wd.targets(days), ycat[days].sum(-1)))
        rng = np.random.default_rng(1)
        wd0 = WindowData(rng.random((60, 6, 5)), np.ones((60, 6, 4), bool),
                         rng.random((6, 8)), rng.random((60, 22)).astype(np.float32),
                         rng.random((60, 6)), list(labels), window=7)
        with self.assertRaises(ValueError):
            wd0.targets_cat(days)

    def test_multi_channel_models_shapes_nonnegative_save_load(self):
        wd, _, _ = synth()
        days = wd.target_days("validation")
        batch = wd.batch(days)
        graphs = {"supports": torch.eye(6).unsqueeze(0), "homophily_sim": torch.eye(6)}
        ctors = (
            lambda: MultiCatGRU(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=8,
                                n_categories=wd.n_categories),
            lambda: HAGEN(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=8,
                          n_categories=wd.n_categories, n_supports=1, n_areas=6),
        )
        for ctor in ctors:
            torch.manual_seed(0)
            model = ctor()
            pred = model(torch.from_numpy(batch["dyn"]), torch.from_numpy(batch["static"]),
                         torch.from_numpy(batch["cal"]), graphs=graphs)
            self.assertEqual(tuple(pred.shape), (len(days), 6, 4))
            self.assertTrue((pred > 0).all())
            state = {k: v.clone() for k, v in model.state_dict().items()}
            fresh = ctor()
            fresh.load_state_dict(state)
            fresh.eval()
            with torch.no_grad():
                pred2 = fresh(torch.from_numpy(batch["dyn"]),
                              torch.from_numpy(batch["static"]),
                              torch.from_numpy(batch["cal"]), graphs=graphs)
            self.assertTrue(torch.allclose(pred, pred2, atol=1e-5))

    def test_homophily_similarity_train_only_and_causal(self):
        wd, ycat, labels = synth()
        sim1 = homophily_similarity(ycat, labels)
        ycat2 = ycat.copy()
        ycat2[30:] = np.random.default_rng(7).integers(0, 9, ycat2[30:].shape).astype(float)
        sim2 = homophily_similarity(ycat2, labels)
        self.assertTrue(torch.allclose(sim1, sim2))          # future labels cannot matter
        self.assertTrue((torch.diagonal(sim1) == 0).all())
        self.assertTrue(((sim1 >= -1) & (sim1 <= 1)).all())

    def test_hagen_homophily_loss_gates(self):
        wd, _, _ = synth()
        graphs = {"supports": torch.eye(6).unsqueeze(0), "homophily_sim": torch.eye(6)}
        model = HAGEN(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=8, n_categories=4,
                      use_adaptive=True, homophily_weight=0.1, n_supports=1, n_areas=6)
        self.assertEqual(model.homophily_loss(graphs).ndim, 0)
        off = HAGEN(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=8, n_categories=4,
                    use_adaptive=False, homophily_weight=0.1, n_supports=1, n_areas=6)
        self.assertEqual(float(off.homophily_loss(graphs)), 0.0)

    def _hagen(self, wd, category_head):
        return HAGEN(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=16,
                     n_categories=wd.n_categories, use_adaptive=False, homophily_weight=0,
                     n_supports=1, n_areas=6, category_head=category_head)

    def test_category_head_interacts_with_context(self):
        """Relative channel predictions must depend on the context (day history):
        the ranking of categories for an area changes when the context changes."""
        wd, _, _ = synth()
        graphs = {"supports": torch.eye(6).unsqueeze(0)}
        torch.manual_seed(0)
        model = self._hagen(wd, category_head=True).eval()
        days = wd.target_days("validation")
        d1, d2 = np.array([days[0]]), np.array([days[-1]])
        with torch.no_grad():
            p1 = model(torch.from_numpy(wd.batch(d1)["dyn"]),
                       torch.from_numpy(wd.batch(d1)["static"]),
                       torch.from_numpy(wd.batch(d1)["cal"]), graphs=graphs).numpy()
            p2 = model(torch.from_numpy(wd.batch(d2)["dyn"]),
                       torch.from_numpy(wd.batch(d2)["static"]),
                       torch.from_numpy(wd.batch(d2)["cal"]), graphs=graphs).numpy()
        order1, order2 = p1[0].argsort(-1), p2[0].argsort(-1)
        changed = (order1 != order2).any(axis=-1)
        self.assertTrue(changed.any(), "category ranking must depend on the day context")

    def test_plain_head_and_static_baseline(self):
        wd, _, _ = synth()
        graphs = {"supports": torch.eye(6).unsqueeze(0)}
        days = wd.target_days("validation")
        batch = wd.batch(days)
        for ctor in (lambda: self._hagen(wd, category_head=False),
                     lambda: StaticBaseline(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=8,
                                            n_categories=wd.n_categories)):
            model = ctor().eval()
            with torch.no_grad():
                p = model(torch.from_numpy(batch["dyn"]), torch.from_numpy(batch["static"]),
                          torch.from_numpy(batch["cal"]), graphs=graphs)
            self.assertEqual(tuple(p.shape), (len(days), 6, 4))
            self.assertTrue((p > 0).all())
        # static control must ignore the temporal window entirely
        torch.manual_seed(1)
        st = StaticBaseline(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=8,
                            n_categories=wd.n_categories).eval()
        dyn2 = batch["dyn"] * 100  # perturb history: static predictions cannot move
        with torch.no_grad():
            q1 = st(torch.from_numpy(batch["dyn"]), torch.from_numpy(batch["static"]),
                    torch.from_numpy(batch["cal"]), graphs=graphs)
            q2 = st(torch.from_numpy(dyn2), torch.from_numpy(batch["static"]),
                     torch.from_numpy(batch["cal"]), graphs=graphs)
        self.assertTrue(torch.allclose(q1, q2))

    def test_stshn_port_shapes_and_ablations(self):
        from research.chicago.models.stshn import STSHN, edge_index_from, norm_edges, psi_from_poi

        wd, _, _ = synth()
        days = wd.target_days("validation")
        graphs = {"supports": torch.eye(6).unsqueeze(0)}
        ei, w = norm_edges(edge_index_from(torch.eye(6) * 0 + torch.tensor(
            [[0., 1., 0, 0, 0, 0], [1., 0., 1, 0, 0, 0], [0, 1., 0, 0, 0, 0],
             [0, 0, 0, 0, 1, 0], [0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0]])), 6)
        graphs = {"edge_index": ei, "edge_weight": w}
        psi = psi_from_poi(torch.randn(6, 8), n_hyper=4)
        self.assertEqual(tuple(psi.shape), (4, 6))
        batch, cat_win = wd.batch(days), wd.batch_cat(days)
        self.assertEqual(cat_win.shape, (len(days), 7, 6, 4))
        ctors = (
            lambda: STSHN(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=8,
                          n_categories=4, d=8, heads=2, n_spatial=1, n_temporal=2,
                          n_hyper=4, psi_init=psi, n_areas=6),
            lambda: STSHN(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=8,
                          n_categories=4, d=8, heads=2, n_spatial=1, n_temporal=2,
                          n_hyper=0, n_areas=6),                                     # no hypergraph
            lambda: STSHN(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=8,
                          n_categories=4, d=8, heads=2, n_spatial=1, n_temporal=2,
                          n_hyper=4, psi_init=psi, cross=False, n_areas=6),          # A8 control
        )
        for ctor in ctors:
            torch.manual_seed(0)
            model = ctor().eval()
            with torch.no_grad():
                pred = model(torch.from_numpy(batch["dyn"]), torch.from_numpy(batch["static"]),
                             torch.from_numpy(batch["cal"]), graphs=graphs,
                             cat_win=torch.from_numpy(cat_win))
            self.assertEqual(tuple(pred.shape), (len(days), 6, 4))
            self.assertTrue((pred > 0).all())
        # cross ablation must actually change the computation
        torch.manual_seed(0)
        cross_model = ctors[0]()
        torch.manual_seed(0)
        no_cross = ctors[2]()
        with torch.no_grad():
            pc = cross_model(torch.from_numpy(batch["dyn"]), torch.from_numpy(batch["static"]),
                             torch.from_numpy(batch["cal"]), graphs=graphs,
                             cat_win=torch.from_numpy(cat_win))
            pn = no_cross(torch.from_numpy(batch["dyn"]), torch.from_numpy(batch["static"]),
                          torch.from_numpy(batch["cal"]), graphs=graphs,
                          cat_win=torch.from_numpy(cat_win))
        self.assertFalse(torch.allclose(pc, pn))
        # batch_cat is strictly [t-L, t): perturbing day t cannot change the window
        wd2_cat = wd.batch_cat(np.array([days[0]]))
        self.assertEqual(wd2_cat.shape[1], 7)

    def test_stage_c2_models(self):
        from research.chicago.models.stage_c2 import MiST, STHSL
        from research.chicago.models.stshn import edge_index_from, norm_edges, psi_from_poi

        wd, _, _ = synth()
        days = wd.target_days("validation")
        batch, cat_win = wd.batch(days), wd.batch_cat(days)
        adj = torch.zeros(6, 6)
        adj[0, 1] = adj[1, 0] = adj[1, 2] = adj[2, 1] = 1.0
        graphs = {"edge_index": norm_edges(edge_index_from(adj), 6)[0],
                  "edge_weight": norm_edges(edge_index_from(adj), 6)[1]}
        psi = psi_from_poi(torch.randn(6, 8), 4)
        ctors = (
            lambda: STHSL(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=16, n_categories=4,
                          n_hyper=4, psi_init=psi, n_areas=6),
            lambda: STHSL(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=16, n_categories=4,
                          n_hyper=0, ssl_weight=0.0, n_areas=6),      # no hypergraph/SSL
            lambda: MiST(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=16, n_categories=4),
            lambda: MiST(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=16, n_categories=4,
                         use_attention=False),
        )
        for ctor in ctors:
            torch.manual_seed(0)
            model = ctor().eval()
            with torch.no_grad():
                p = model(torch.from_numpy(batch["dyn"]), torch.from_numpy(batch["static"]),
                          torch.from_numpy(batch["cal"]), graphs=graphs,
                          cat_win=torch.from_numpy(cat_win))
            self.assertEqual(tuple(p.shape), (len(days), 6, 4))
            self.assertTrue((p > 0).all())
        torch.manual_seed(0)
        st = ctors[0]()
        ssl = st.ssl_loss(cat_win=torch.from_numpy(cat_win),
                          static=torch.from_numpy(batch["static"]),
                          cal=torch.from_numpy(batch["cal"]))
        self.assertEqual(ssl.ndim, 0)
        # perturbing the category window must change SSL loss and predictions
        with torch.no_grad():
            p1 = st(torch.from_numpy(batch["dyn"]), torch.from_numpy(batch["static"]),
                    torch.from_numpy(batch["cal"]), graphs=graphs,
                    cat_win=torch.from_numpy(cat_win))
            cw2 = cat_win * 2
            p2 = st(torch.from_numpy(batch["dyn"]), torch.from_numpy(batch["static"]),
                    torch.from_numpy(batch["cal"]), graphs=graphs,
                    cat_win=torch.from_numpy(cw2))
        self.assertFalse(torch.allclose(p1, p2))

    def test_stage_c2_category_head_is_context_dependent(self):
        from research.chicago.models.stage_c2 import MiST
        from research.chicago.models.stshn import edge_index_from, norm_edges

        wd, _, _ = synth()
        days = wd.target_days("validation")
        batch, cat_win = wd.batch(days), wd.batch_cat(days)
        adj = torch.zeros(6, 6)
        adj[0, 1] = adj[1, 0] = 1.0
        graphs = {"edge_index": norm_edges(edge_index_from(adj), 6)[0],
                  "edge_weight": norm_edges(edge_index_from(adj), 6)[1]}
        torch.manual_seed(0)
        model = MiST(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=16, n_categories=4).eval()
        with torch.no_grad():
            p1 = model(torch.from_numpy(wd.batch(np.array([days[0]]))["dyn"]),
                       torch.from_numpy(wd.batch(np.array([days[0]]))["static"]),
                       torch.from_numpy(wd.batch(np.array([days[0]]))["cal"]), graphs=graphs,
                       cat_win=torch.from_numpy(wd.batch_cat(np.array([days[0]]))))
            p2 = model(torch.from_numpy(wd.batch(np.array([days[-1]]))["dyn"]),
                       torch.from_numpy(wd.batch(np.array([days[-1]]))["static"]),
                       torch.from_numpy(wd.batch(np.array([days[-1]]))["cal"]), graphs=graphs,
                       cat_win=torch.from_numpy(wd.batch_cat(np.array([days[-1]]))))
        self.assertFalse((p1[0].argsort(-1) == p2[0].argsort(-1)).all(),
                         "category ranking must depend on the day context")

    def test_hetero_temporal_typed_messages(self):
        from research.chicago.models.hetero_temporal import HeteroTemporal, train_profile

        wd, ycat, labels = synth()
        prof = train_profile(torch.tensor(ycat, dtype=torch.float32), labels)
        self.assertEqual(tuple(prof.shape), (6, 4))
        self.assertTrue(torch.allclose(prof.sum(1), torch.ones(6), atol=1e-5))
        # train-only: future label perturbations cannot change the profile
        ycat2 = ycat.copy()
        ycat2[30:] = 0
        prof2 = train_profile(torch.tensor(ycat2, dtype=torch.float32), labels)
        self.assertTrue(torch.allclose(prof, prof2))
        # model: shapes, nonnegative, type states are context-dependent
        adj = torch.zeros(6, 6)
        adj[0, 1] = adj[1, 0] = 1.0
        graphs = {"supports": row_normalize(adj).unsqueeze(0), "profile": prof}
        days = wd.target_days("validation")
        torch.manual_seed(0)
        model = HeteroTemporal(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=16,
                               n_categories=4).eval()
        with torch.no_grad():
            p1 = model(torch.from_numpy(wd.batch(np.array([days[0]]))["dyn"]),
                       torch.from_numpy(wd.batch(np.array([days[0]]))["static"]),
                       torch.from_numpy(wd.batch(np.array([days[0]]))["cal"]), graphs=graphs,
                       cat_win=torch.from_numpy(wd.batch_cat(np.array([days[0]]))))
            p2 = model(torch.from_numpy(wd.batch(np.array([days[-1]]))["dyn"]),
                       torch.from_numpy(wd.batch(np.array([days[-1]]))["static"]),
                       torch.from_numpy(wd.batch(np.array([days[-1]]))["cal"]), graphs=graphs,
                       cat_win=torch.from_numpy(wd.batch_cat(np.array([days[-1]]))))
        for p in (p1, p2):
            self.assertEqual(tuple(p.shape), (1, 6, 4))
            self.assertTrue((p > 0).all())
        self.assertFalse((p1[0].argsort(-1) == p2[0].argsort(-1)).all(),
                         "category ranking must depend on the typed-message context")


if __name__ == "__main__":
    unittest.main()
