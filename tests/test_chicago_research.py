"""Gate A tests (docs/chicago_graph_research.md §6.2): future-perturbation invariance,
no hidden-label leakage, train-only normalization, key/vocabulary consistency,
save/load parity, EWM-30 reproducibility and OD-window causality."""
import sys
import unittest
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipelines.chicago.etl import causal_feats  # noqa: E402
from research.chicago.datasets.build import build_crime_vocab, rolling_od  # noqa: E402
from research.chicago.datasets.windows import CRIME_COL, WindowData, ewm_past  # noqa: E402


def synthetic_window(D=60, A=6, F=5, seed=0, split_at=(30, 45)):
    rng = np.random.default_rng(seed)
    X = rng.random((D, A, F))
    X[..., CRIME_COL] = rng.integers(0, 5, (D, A))
    observed = rng.random((D, A, 4)) > .3
    X[..., CRIME_COL + 1:][~observed] = 0
    static = rng.random((A, 8))
    cal = rng.random((D, 22))
    y = rng.integers(0, 5, (D, A)).astype(float)
    labels = np.array(["train"] * split_at[0] + ["validation"] * (split_at[1] - split_at[0])
                      + ["test"] * (D - split_at[1]))
    km2 = np.ones(A)
    return X, observed, static, cal, y, labels, km2


class CausalityTests(unittest.TestCase):
    def test_ewm_matches_project_causal_feats(self):
        rng = np.random.default_rng(1)
        x = rng.random((50, 4))
        x[rng.random((50, 4)) < .2] = np.nan
        ours = ewm_past(x, 30)
        ref = causal_feats(x)["ewm30_past"]
        self.assertTrue(np.allclose(ours, ref, equal_nan=True))

    def test_future_perturbation_does_not_change_forecast_inputs(self):
        X, obs, static, cal, y, labels, km2 = synthetic_window()
        wd = WindowData(X, obs, static, cal, y, list(labels), window=7, area_km2=km2)
        t = 32  # validation target
        before = wd.batch(np.array([t]))["dyn"].copy()
        X2 = X.copy()
        X2[t:] = np.random.default_rng(9).random(X2[t:].shape) * 100
        X2[..., CRIME_COL][t:] = 999
        wd2 = WindowData(X2, obs, static, cal, y, list(labels), window=7, area_km2=km2)
        after = wd2.batch(np.array([t]))["dyn"]
        self.assertTrue(np.array_equal(before, after))

    def test_target_perturbation_changes_nothing_in_inputs(self):
        X, obs, static, cal, y, labels, km2 = synthetic_window()
        wd = WindowData(X, obs, static, cal, y, list(labels), window=7, area_km2=km2)
        before = wd.batch(np.array([40]))["dyn"].copy()
        y2 = y + 100
        wd2 = WindowData(X, obs, static, cal, y2, list(labels), window=7, area_km2=km2)
        self.assertTrue(np.array_equal(before, wd2.batch(np.array([40]))["dyn"]))

    def test_window_never_includes_forecast_day(self):
        X, obs, static, cal, y, labels, km2 = synthetic_window()
        wd = WindowData(X, obs, static, cal, y, list(labels), window=7, area_km2=km2)
        self.assertEqual(wd.batch(np.array([10]))["dyn"].shape, (1, 7, 6, 10))
        with self.assertRaises(ValueError):
            wd.day_inputs(3)  # warmup

    def test_train_only_normalization(self):
        X, obs, static, cal, y, labels, km2 = synthetic_window()
        wd = WindowData(X, obs, static, cal, y, list(labels), window=7, area_km2=km2)
        stats = (wd.mean.copy(), wd.std.copy())
        X2 = X.copy()
        X2[30:] *= 50  # only validation/test rows change
        wd2 = WindowData(X2, obs, static, cal, y, list(labels), window=7, area_km2=km2)
        self.assertTrue(np.array_equal(stats[0], wd2.mean) and np.array_equal(stats[1], wd2.std))

    def test_hidden_area_history_removed_before_normalization(self):
        X, obs, static, cal, y, labels, km2 = synthetic_window()
        wd = WindowData(X, obs, static, cal, y, list(labels), window=7,
                        hidden_areas=[2], area_km2=km2)
        # missing flag of the crime channel is 1 for the hidden area on every day
        flags = wd.dyn[:, 2, CRIME_COL + wd.n_dynamic // 2]
        self.assertTrue((flags == 1).all())
        self.assertFalse(wd.seen[2])


class VocabAndODTests(unittest.TestCase):
    def test_crime_vocab_train_only_thresholds(self):
        days = [f"2023-01-{d:02d}" for d in range(1, 31)]
        rows = []
        for d in days:  # 120 events over 30 days -> in vocabulary
            for _ in range(4):
                rows.append({"primary_type": "ROBBERY", "event_date": d})
        for d in days[:20]:  # 99 events over 20 days -> other
            for _ in range(4):
                rows.append({"primary_type": "MINOR", "event_date": d})
        for _ in range(5):  # 100 events but only 1 day -> other
            rows.append({"primary_type": "BURST", "event_date": days[0]})
        events = pl.DataFrame(rows).with_columns(pl.col("event_date").str.to_date())
        channels, mapping, stats = build_crime_vocab(events)
        self.assertIn("ROBBERY", channels)
        self.assertEqual(channels[-1], "other")
        self.assertEqual(mapping["ROBBERY"], channels.index("ROBBERY"))
        self.assertEqual(mapping["MINOR"], channels.index("other"))
        self.assertEqual(mapping["BURST"], channels.index("other"))
        self.assertNotIn("UNSEEN_TYPE", mapping)

    def test_rolling_od_strictly_past_windows(self):
        rng = np.random.default_rng(3)
        flow = rng.integers(0, 5, (40, 2, 3, 3)).astype(float)
        observed = flow > 0
        out = rolling_od(flow, observed, windows=(7,))
        t = 20
        self.assertTrue(np.allclose(out["flow_7d"][t], flow[t - 7:t].sum(0)))
        flow2 = flow.copy()
        flow2[t:] = 999
        out2 = rolling_od(flow2, observed, windows=(7,))
        self.assertTrue(np.array_equal(out["flow_7d"][t], out2["flow_7d"][t]))
        self.assertFalse(np.array_equal(out["flow_7d"][t + 1], out2["flow_7d"][t + 1]))


class ModelParityTests(unittest.TestCase):
    def test_gru_tcn_save_load_prediction_parity(self):
        import torch

        from research.chicago.models import SeqGRU, TemporalTCN
        X, obs, static, cal, y, labels, km2 = synthetic_window(D=50)
        wd = WindowData(X, obs, static, cal, y, list(labels), window=7, area_km2=km2)
        for cls in (SeqGRU, TemporalTCN):
            torch.manual_seed(0)
            m = cls(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=8)
            days = wd.target_days("validation")
            batch = wd.batch(days)
            pred = m(torch.from_numpy(batch["dyn"]), torch.from_numpy(batch["static"]),
                     torch.from_numpy(batch["cal"])).detach().numpy()
            self.assertEqual(pred.shape, (len(days), 6))
            self.assertTrue((pred > 0).all())
            state = {k: v.clone() for k, v in m.state_dict().items()}
            m2 = cls(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=8)
            m2.load_state_dict(state)
            m2.eval()
            with torch.no_grad():
                pred2 = m2(torch.from_numpy(batch["dyn"]), torch.from_numpy(batch["static"]),
                           torch.from_numpy(batch["cal"])).numpy()
            self.assertTrue(np.allclose(pred, pred2))

    def test_ewm_prediction_uses_only_past(self):
        from research.chicago.models import EWM30Baseline
        rng = np.random.default_rng(5)
        x = rng.random((30, 3))
        p = EWM30Baseline().predict(x, np.array([29]))
        x2 = x.copy()
        x2[29] = 1000
        self.assertTrue(np.allclose(p, EWM30Baseline().predict(x2, np.array([29]))))


DATASET = Path(__file__).resolve().parents[1] / "data/chicago/research"


class DatasetIntegrationTests(unittest.TestCase):
    def dataset(self):
        import json

        if not DATASET.exists() or not list(DATASET.glob("*/manifest.json")):
            self.skipTest("no built research dataset")
        d = sorted(DATASET.glob("*/manifest.json"))[0]
        return d.parent, json.loads(d.read_text())

    def test_manifest_hashes_and_gold_consistency(self):
        from research.chicago.common import digest, load_dataset, resolve_layer

        d, man = self.dataset()
        for name, checksum in man["artifacts"].items():
            self.assertEqual(digest(d / name), checksum, name)
        _, gdir, gman = resolve_layer(d.parents[1], "gold", man["gold_version"])
        self.assertIn(gman.get("silver_version"), (man["silver_version"], None))

    def test_tensors_reconcile_with_gold(self):
        import polars as pl

        from research.chicago.common import load_dataset, resolve_layer
        from research.chicago.datasets.windows import ewm_past

        d, man = self.dataset()
        out = d.parents[1]
        ds = load_dataset(out, man["dataset_version"])
        _, gdir, _ = resolve_layer(out, "gold", man["gold_version"])
        mt = pl.read_parquet(gdir / "model_table.parquet").sort("day", "area")
        target = mt["target_crime_count"].to_numpy().reshape(-1, 77)
        self.assertTrue(np.array_equal(ds["Y"].sum(axis=2), target))
        self.assertTrue(np.array_equal(ds["X"][..., 0], target))
        gold_ewm = mt["crime_count_ewm30_past"].to_numpy().reshape(-1, 77)
        ours = ewm_past(ds["X"][..., 0].astype(np.float64), 30)
        self.assertTrue(np.allclose(gold_ewm[1:], ours[1:], equal_nan=True))
        self.assertTrue(np.array_equal(ds["ride_observed"], ds["X"][..., 1:] > 0))


if __name__ == "__main__":
    unittest.main()
