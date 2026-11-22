import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl
import torch

from research.chicago.models.stage_d import MODES, frozen_context, mobility, past_train_indices


class StageDAggregateTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.flow = rng.integers(1, 90, (35, 2, 4, 4)).astype(np.float32)
        self.coverage = rng.integers(0, 28, self.flow.shape)
        self.coverage[0] = 0

    def test_causal_indices_and_masking(self):
        split = ["train"] * 32 + ["validation", "test", "test"]
        np.testing.assert_array_equal(past_train_indices(split), [29, 30, 31])
        with self.assertRaises(ValueError):
            past_train_indices(split[::-1])
        flow, cov = torch.tensor(self.flow), torch.tensor(self.coverage)
        x, rate, mask = mobility(flow, cov)
        a, b, c = mobility(flow.masked_fill(cov == 0, float("nan")), cov)
        torch.testing.assert_close(a, x)
        torch.testing.assert_close(b, rate)
        torch.testing.assert_close(c, mask)
        self.assertEqual(x.shape, (35, 2, 4, 16))

    def test_all_arms_finite_frozen_and_view_ablation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "manifest.json"
            manifest.write_text("{}")
            rolling = root / "graph_od_rolling.npz"
            np.savez(rolling, flow_28d=self.flow, obs_pair_days_28d=self.coverage)
            np.savez(root / "graph_od_train.npz", flow=self.flow[:32].sum(0),
                     obs_days=(self.coverage[:32] > 0).sum(0))
            ds = {"dir": root, "static": np.arange(20).reshape(4, 5),
                  "adj": np.ones((4, 4)) - np.eye(4),
                  "manifest": {"static_features": [f"poi_{i}" for i in range(5)]},
                  "days": pl.DataFrame({"day": list(range(35)), "split":
                                        ["train"] * 32 + ["validation", "test", "test"]})}
            cpu = torch.device("cpu")
            outputs = {}
            for family in ("autost_day", "graphst_day", "cookie_pm"):
                for mode in MODES[family]:
                    with self.subTest(family=family, mode=mode):
                        path = root / f"{family}-{mode}.pt"
                        z = frozen_context(ds, family, mode, cpu, path, steps=2)
                        self.assertEqual(z.shape, (4, 32))
                        self.assertTrue(np.isfinite(z).all())
                        outputs[family, mode] = z
                        np.testing.assert_array_equal(z, frozen_context(ds, family, mode, cpu, path, steps=2))
                        saved = torch.load(path, weights_only=True)
                        self.assertEqual(len(saved["loss"]), 0 if mode == "random" else 2)
            z = outputs["cookie_pm", "shared_unique"]
            np.testing.assert_array_equal(outputs["cookie_pm", "shared"], np.c_[z[:, :16], np.zeros((4, 16))])
            np.testing.assert_array_equal(outputs["cookie_pm", "unique"], np.c_[np.zeros((4, 16)), z[:, 16:]])
            self.flow[32:] = np.nan
            self.coverage[32:] = 0
            np.savez(rolling, flow_28d=self.flow, obs_pair_days_28d=self.coverage)
            ds.update(X=np.full((35, 4, 5), np.nan), Y=np.full((35, 4, 2), np.nan))
            for family, mode in (("autost_day", "learned"), ("graphst_day", "full"), ("cookie_pm", "shared_unique")):
                np.testing.assert_array_equal(outputs[family, mode],
                    frozen_context(ds, family, mode, cpu, root / f"again-{family}.pt", steps=2))
            rolling.unlink()
            for family in ("autost_day", "graphst_day"):
                np.testing.assert_array_equal(outputs[family, "no_mobility"],
                    frozen_context(ds, family, "no_mobility", cpu, root / f"no-od-{family}.pt", steps=2))
            manifest.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, "provenance"):
                frozen_context(ds, "autost_day", "learned", cpu, root / "autost_day-learned.pt", steps=2)
