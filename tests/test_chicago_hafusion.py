"""Stage D: masked OD, view controls and frozen-embedding provenance."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from research.chicago.models.hafusion import (MODES, HAFusionMP, directed_od_loss,
                                            frozen_embedding, prepare_views)


class HAFusionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(2)
        self.poi = rng.integers(0, 10, size=(4, 5))
        self.flow = rng.integers(1, 10, size=(4, 4))
        self.days = np.array([[0, 1, 1, 0], [0, 0, 0, 0], [1, 1, 1, 1], [0, 1, 1, 1]])

    def test_unobserved_od_is_not_used(self):
        changed = self.flow.copy()
        changed[self.days == 0] = 1_000_000
        a = prepare_views(self.poi, self.flow, self.days)
        b = prepare_views(self.poi, changed, self.days)
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y)
        _, _, flow, mask, _ = a
        logits = torch.zeros(flow.shape, requires_grad=True)
        loss = directed_od_loss(logits, flow, mask)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue((logits.grad[~mask] == 0).all())
        self.assertGreater(float(logits.grad[mask].abs().sum()), 0)

    def test_four_arms_and_view_isolation(self):
        poi, od, flow, mask, sim = prepare_views(self.poi, self.flow, self.days)
        for mode in MODES:
            with self.subTest(mode=mode):
                encoder = HAFusionMP(5, od.shape[1], mode, width=8)
                z = encoder(poi, od)
                self.assertEqual(tuple(z.shape), (4, 8))
                loss = encoder.reconstruction_loss(z, flow, mask, sim)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in encoder.parameters()))
                if mode == "poi":
                    torch.testing.assert_close(z, encoder(poi, torch.full_like(od, torch.nan)))
                if mode == "mobility":
                    torch.testing.assert_close(z, encoder(torch.full_like(poi, torch.nan), od))

    def test_frozen_pretraining_does_not_read_crime_or_future_mobility(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = root / "manifest.json"
            manifest.write_text("{}")
            np.savez(root / "graph_od_train.npz", flow=np.stack([self.flow, self.flow]),
                     obs_days=np.stack([self.days, self.days]))
            ds = {"dir": root, "static": self.poi, "manifest": {
                "static_features": ["poi_" + str(i) for i in range(5)]}}
            first, second = root / "first.pt", root / "second.pt"
            cpu = torch.device("cpu")
            z = frozen_embedding(ds, "attention", cpu, first, steps=2)
            ds.update(X=np.full((4, 4, 5), np.nan), Y=np.full((4, 4, 2), np.nan))
            np.savez(root / "graph_od_rolling.npz", flow_7d=np.full((4, 4, 4), 1e9))
            np.testing.assert_array_equal(z, frozen_embedding(ds, "attention", cpu, second, steps=2))
            np.testing.assert_array_equal(z, frozen_embedding(ds, "attention", cpu, first, steps=2))
            manifest.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, "provenance"):
                frozen_embedding(ds, "attention", cpu, first, steps=2)
