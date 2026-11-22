"""H2c rideshare intensity and district membership, without OD relations."""
from __future__ import annotations

import argparse
from functools import partial
import json
import logging
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from .evaluation import budget_select, day_hits
from .prediction_io import save_hex_predictions
from .common import N_AREAS, SIDES, SOURCES, digest, evaluate, run_id, write_json
from .datasets.windows import ewm_past
from .h3_h1 import inputs, verify_run
from .h3_spatial import gru_fit, history_features
from .models.gru import make_head

H3_SHA = "916d488a325c865d99e5d87df9f39fa43a951ee6c718d2c380d11ee781996619"
DISTRICT_SHA = "72f3478449dade65012d4ff172df71d5eb88ab7f1379b6f8d3986b7e01dbbf90"
CONFIG = dict(hidden=32, epochs=100, patience=15, batch_days=16)
MODES = {"c0": (False, False), "c1": (True, False), "c2": (True, True), "c5": (False, True)}
CONTRASTS = (("c1", "c0"), ("c2", "c1"), ("c5", "c0"), ("c2", "c5"))
SPLITS = ("validation", "test")
FEATURES = ("log1p_pickup_mean_z", "log1p_dropoff_mean_z", "pickup_coverage", "dropoff_coverage")


def mobility_features(counts, observed, train_targets, window):
    """Mean published counts and observation fractions for [t-window, t)."""
    if counts.shape != observed.shape or counts.ndim != 3 or counts.shape[-1] != 2:
        raise ValueError("expected [day, district, pickup/dropoff] aligned counts and masks")

    def past(x):
        prefix = np.concatenate((np.zeros_like(x[:1]), np.cumsum(x, axis=0)), axis=0)
        t = np.arange(len(x))
        return prefix[t] - prefix[np.maximum(0, t - window)]

    n = past(observed.astype(np.int64))
    totals = past(np.where(observed, counts, 0).astype(np.float64))
    z = np.log1p(totals / np.maximum(n, 1))
    fit = [z[train_targets, :, i][n[train_targets, :, i] > 0] for i in range(2)]
    if any(not len(x) for x in fit):
        raise ValueError("no observed train windows for rideshare normalization")
    mean = np.array([x.mean() for x in fit])
    std = np.maximum([x.std() for x in fit], 1e-6)
    z = np.where(n > 0, np.clip((z - mean) / std, -20, 20), 0)
    coverage = n / window
    return np.concatenate((z, coverage), axis=-1).astype(np.float32), {"mean": mean.tolist(), "std": std.tolist()}


class MobilityView:
    def __init__(self, wd, mobility, enabled):
        self.wd = wd
        self.mobility = mobility if enabled else np.zeros_like(mobility)

    def __getattr__(self, name):
        return getattr(self.wd, name)

    def batch(self, idx):
        return {**self.wd.batch(idx), "mobility": self.mobility[idx]}


def district_mean(states, incidence, counts):
    pooled = states.new_zeros(states.shape[0], len(counts), states.shape[-1])
    pooled.index_add_(1, incidence, states)
    return pooled / counts.clamp_min(1)[None, :, None]


class AreaGRU(nn.Module):
    def __init__(self, n_dynamic, n_static, n_cal, hidden=32, *, incidence, exchange, n_areas=N_AREAS):
        super().__init__()
        self.exchange = exchange
        ids = torch.as_tensor(incidence, dtype=torch.long)
        self.register_buffer("incidence", ids, persistent=False)
        self.register_buffer("counts", torch.bincount(ids, minlength=n_areas), persistent=False)
        self.rnn = nn.GRU(n_dynamic, hidden, batch_first=True)
        self.head = make_head(hidden, n_static + hidden + len(FEATURES), n_cal)
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn, static, cal, graphs=None, *, mobility):
        b, l, a, f = dyn.shape
        _, h = self.rnn(dyn.transpose(1, 2).reshape(b * a, l, f))
        own = h[-1].reshape(b, a, -1)
        if self.exchange:
            region = district_mean(own, self.incidence, self.counts)
            context = region.index_select(1, self.incidence)
        else:
            context = torch.zeros_like(own)
        local_mobility = mobility.index_select(1, self.incidence)
        z = torch.cat((own, context, local_mobility, static.expand(b, -1, -1), cal[:, None].expand(-1, a, -1)), dim=-1)
        return F.softplus(self.head(z).squeeze(-1)).add(1e-6)


def prepare(out):
    path, wd, days, hexes, raw, _ = inputs(out)
    directory = out / "research/v1"
    if digest(path / "manifest.json") != H3_SHA or digest(directory / "manifest.json") != DISTRICT_SHA:
        raise ValueError("H2c requires the audited H3 and district manifests")
    m = json.loads((directory / "manifest.json").read_text())
    for name in ("days.parquet", "area_index.parquet", "X.npy", "observed_masks.npz"):
        if digest(directory / name) != m["artifacts"][name]:
            raise ValueError(f"audited artifact changed: {name}")
    if not days.equals(pl.read_parquet(directory / "days.parquet")):
        raise ValueError("district date order does not match H3")
    areas = pl.read_parquet(directory / "area_index.parquet")
    np.testing.assert_array_equal(areas["area_index"].to_numpy(), np.arange(N_AREAS))
    np.testing.assert_array_equal(areas["area_id"].to_numpy(), np.arange(1, N_AREAS + 1))
    if hexes["area"].null_count() or not hexes["area"].is_between(1, N_AREAS).all():
        raise ValueError("invalid train-only incidence")
    incidence = hexes["area"].to_numpy() - 1
    names = m["dynamic_features"]
    columns = [names.index(f"rideshare_{s}s") for s in SIDES]
    counts = np.load(directory / "X.npy", mmap_mode="r", allow_pickle=False)[..., columns]
    si = SOURCES.index("rideshare") * len(SIDES)
    with np.load(directory / "observed_masks.npz", allow_pickle=False) as masks:
        observed = masks["ride_observed"][..., si:si + len(SIDES)]
    if counts.shape != (len(days), N_AREAS, len(SIDES)) or not np.array_equal(observed, counts > 0):
        raise ValueError("invalid audited rideshare counts or masks")
    mobility, stats = mobility_features(counts, observed, wd.target_days("train"), wd.L)
    return wd, days, hexes, raw, incidence, mobility, stats


def paired_blocks(pred, ref, y, area, *, block=7, resamples=10_000):
    """Paired circular moving blocks of calendar days (including zero-event days)."""
    h, s = day_hits(pred, y, area, .05)
    hr, sr = day_hits(ref, y, area, .05)
    total = y.sum(1)

    def pai(hits, share, idx):
        valid = (total[idx] > 0).sum(-1)
        den = total[idx].sum(-1) * share[idx].sum(-1)
        return np.divide(hits[idx].sum(-1) * valid, den, out=np.zeros_like(den), where=den > 0)

    def diff(idx):
        return pai(h, s, idx) - pai(hr, sr, idx)

    rng = np.random.default_rng(0)
    n = len(y)
    draws = []
    for lo in range(0, resamples, 250):
        start = rng.integers(n, size=(min(250, resamples - lo), (n + block - 1) // block))
        idx = ((start[..., None] + np.arange(block)) % n).reshape(len(start), -1)[:, :n]
        draws.append(diff(idx))
    return {"delta": float(diff(np.arange(n))), "ci95": np.percentile(np.concatenate(draws), [2.5, 97.5]).tolist()}


def score(pred, target, area):
    sets = np.stack([budget_select(p, area, .05) for p in pred])
    left, right = sets[:-1], sets[1:]
    return {**evaluate(pred, target, area), "unique_sets": len({r.tobytes() for r in sets}),
            "changed_days": int(np.any(left != right, axis=1).sum()),
            "mean_consecutive_jaccard": float(((left & right).sum(1) / (left | right).sum(1)).mean())}


def run(out):
    if not torch.cuda.is_available():
        raise RuntimeError("H2c screening requires CUDA")
    torch.set_num_threads(4)
    wd, days, hexes, raw, incidence, mobility, stats = prepare(out)
    folder = out / "results/geo_h3_h2c" / run_id()
    folder.mkdir(parents=True)
    print(f"run directory: {folder}", flush=True)
    coverage = np.bincount(incidence, minlength=N_AREAS)
    np.savez_compressed(folder / "incidence.npz", area_row=incidence, hex_count=coverage, empty=coverage == 0)
    root = Path(__file__).parent
    sources = (Path(__file__), root / "h3_h1.py", root / "h3_spatial.py", root / "models/gru.py")
    write_json(folder / "manifest.json", {"dataset_manifest_sha256": H3_SHA, "district_manifest_sha256": DISTRICT_SHA,
        "code_sha256": {p.name: digest(p) for p in sources}, "mode_flags": MODES, "seed": 0, "window": wd.L,
        "config": CONFIG, "device": torch.cuda.get_device_name(), "channels": FEATURES, "normalization": stats,
        "bootstrap": {"block_days": 7, "resamples": 10000, "seed": 0}, "od": None, "h3_edges": None,
        "mobility": "rideshare origin/destination marginals by trip-start date; publication lag unknown"})
    idx = {s: wd.target_days(s) for s in SPLITS}
    target = {s: wd.targets(i) for s, i in idx.items()}
    bounded, legacy = history_features(raw)["ewm30"], ewm_past(raw, 30)
    metrics = {"ewm30_l28": {s: score(bounded[i - wd.L], target[s], wd.area_km2) for s, i in idx.items()},
               "ewm30_legacy": {s: score(legacy[i], target[s], wd.area_km2) for s, i in idx.items()}}
    preds = {}
    for mode, (exchange, enabled) in MODES.items():
        arm = f"chi_h3_area_od_{mode}"
        d = folder / arm
        d.mkdir()
        builder = partial(AreaGRU, incidence=incidence, exchange=exchange)
        p = gru_fit(MobilityView(wd, mobility, enabled), torch.device("cuda"), argparse.Namespace(**CONFIG),
                    arm, None, d, builder=builder, batch_features=("mobility",))
        preds[mode], metrics[mode] = dict(zip(SPLITS, p)), {}
        for s, x in preds[mode].items():
            if x.shape != target[s].shape or not np.isfinite(x).all() or (x < 0).any():
                raise ValueError(f"invalid predictions: {arm}/{s}")
            save_hex_predictions(d / f"{s}.parquet", days, hexes, idx[s], target[s], x)
            metrics[mode][s] = score(x, target[s], wd.area_km2)
        write_json(d / "metrics.json", metrics[mode])
        print(f"ARM_DONE {arm}", flush=True)
    delta = {f"{a}-{b}": {s: paired_blocks(preds[a][s], preds[b][s], target[s], wd.area_km2) for s in SPLITS}
             for a, b in CONTRASTS}
    write_json(folder / "metrics.json", {"arms": metrics, "contrasts": delta})
    lines = ["# Chicago H3 H2c — district membership and rideshare intensity", "",
             f"Run `{folder.name}`, seed 0, L28. Test-2025 is exploratory; publication lag is unknown.",
             "No OD edges or H3 adjacency. C0 is the matched crime-only GRU; legacy EWM uses longer history.", "",
             "| Split | Arm | PAI@5% | MAE | Poisson deviance | Hit@5% | Changed days | Consecutive Jaccard |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for s in SPLITS:
        for arm, m in metrics.items():
            q = m[s]
            lines.append(f"| {s} | {arm} | {q['pai@5%']:.3f} | {q['mae']:.3f} | {q['poisson_deviance']:.3f} | "
                         f"{q['hit@5%']:.4f} | {q['changed_days']} | {q['mean_consecutive_jaccard']:.3f} |")
    lines.append("")
    for contrast, m in delta.items():
        for s, q in m.items():
            lo, hi = q["ci95"]
            lines.append(f"- {s} {contrast}: ΔPAI@5% {q['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}], paired 7-day block bootstrap.")
    (folder / "report.md").write_text("\n".join(lines) + "\n")


def verify_h2c(out, folder):
    _, _, _, _, incidence, _, stats = prepare(out)
    m = json.loads((folder / "manifest.json").read_text())
    if (m["district_manifest_sha256"], m["mode_flags"], m["config"]) != (
            DISTRICT_SHA, {k: list(v) for k, v in MODES.items()}, CONFIG):
        raise ValueError("H2c input provenance or protocol mismatch")
    for key in ("mean", "std"):
        np.testing.assert_allclose(m["normalization"][key], stats[key], atol=1e-12, rtol=1e-12)
    with np.load(folder / "incidence.npz", allow_pickle=False) as e:
        np.testing.assert_array_equal(e["area_row"], incidence)
        counts = np.bincount(incidence, minlength=N_AREAS)
        np.testing.assert_array_equal(e["hex_count"], counts)
        np.testing.assert_array_equal(e["empty"], counts == 0)
    verify_run(out, folder, builders=("area_od",), modes=MODES)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/chicago"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-inputs", action="store_true")
    mode.add_argument("--verify", type=Path)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.check_inputs:
        _, _, _, _, incidence, mobility, _ = prepare(a.out.resolve())
        print(f"Verified pinned H2c inputs: {len(incidence)} hexes, {len(np.unique(incidence))} mapped districts, mobility {mobility.shape}.")
    elif a.verify:
        verify_h2c(a.out.resolve(), a.verify)
    else:
        run(a.out.resolve())
