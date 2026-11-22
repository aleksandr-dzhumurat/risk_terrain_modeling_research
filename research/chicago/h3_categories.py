"""H3 res9 category screening, without graphs, POI or mobility."""
from __future__ import annotations

import argparse
from copy import copy
from functools import partial
import json
import logging
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .evaluation import day_hits
from .common import digest, evaluate, paired_delta, run_id, write_json
from .h3_h1 import inputs
from .h3_spatial import gru_fit
from .models.gru import SeqGRU
from .models.stage_c import MultiCatGRU

DATA_SHA = "916d488a325c865d99e5d87df9f39fa43a951ee6c718d2c380d11ee781996619"
THRESHOLDS = (1000, 285, 300)
ARMS = ("category_ewm_l28", "chi_h3_mc_gru_total_history", "chi_h3_mc_gru", "chi_h3_gru_total")
SPLITS = ("validation", "test")


def collapse(x, names, train):
    if names[-1] != "other" or len(set(names)) != x.shape[-1] or len(names) != x.shape[-1]:
        raise ValueError("unexpected source channels")
    fit = x[train]
    nz = fit > 0
    keep = ((fit.sum((0, 1)) >= THRESHOLDS[0]) & (nz.any(0).sum(0) >= THRESHOLDS[1])
            & (nz.any(1).sum(0) >= THRESHOLDS[2]))
    keep[-1] = False
    labels = [s for s, k in zip(names, keep) if k] + ["other"]
    y = np.concatenate((x[..., keep], x[..., ~keep].sum(-1, dtype=np.int32, keepdims=True)), axis=-1)
    return y.astype(np.int32, copy=False), labels


def prepare(out):
    path, wd, _, hexes, _, _ = inputs(out)
    if digest(path / "manifest.json") != DATA_SHA:
        raise ValueError("category protocol is pinned to a different H0 manifest")
    types = pl.read_parquet(path / "crime_type_index.parquet").sort("type_index")
    x = np.load(path / "crime_by_type.npy", mmap_mode="r", allow_pickle=False)
    y, labels = collapse(x, types["type"].to_list(), wd.split == "train")
    if len(labels) != 16:
        raise ValueError("expected 15 named types plus other")
    np.testing.assert_array_equal(y.sum(-1), wd.y)
    return wd, hexes["h3_cell"].to_numpy().astype(str), y, labels


def category_views(wd, y):
    norm = np.log1p(y.astype(np.float32))
    fit = norm[wd.target_days("train")].astype(np.float64)
    mean, std = fit.mean((0, 1)).astype(np.float32), fit.std((0, 1)).astype(np.float32)
    norm -= mean
    norm /= np.maximum(std, 1e-6)
    np.clip(norm, -20, 20, out=norm)
    matched, full = copy(wd), copy(wd)
    for v, extra in ((matched, np.zeros_like(norm)), (full, norm)):
        v.dyn = np.concatenate((wd.dyn, extra), axis=-1)
        v.n_dynamic = v.dyn.shape[-1]
        v.y = y
    return matched, full


def bounded_ewm(y, idx, window=28):
    if np.any(idx < window):
        raise ValueError("forecast is inside the warmup")
    a = np.exp2(-np.arange(window) / 30)
    result = np.zeros((len(idx), *y.shape[1:]), np.float32)
    for lag, weight in enumerate((a / a.sum()).astype(np.float32), 1):
        result += y[idx - lag].astype(np.float32) * weight
    return result


def pai_components(pred, y, area):
    # No pooled 'other' in the primary metric. Zero-event dates contribute no share.
    return np.stack([day_hits(pred[..., c], y[..., c], area, .05)
                     for c in range(y.shape[-1] - 1)], axis=-1)


def macro_from_parts(parts, totals, idx):
    h, s = parts
    n = (totals[idx] > 0).sum(axis=-2)
    den = totals[idx].sum(axis=-2) * s[idx].sum(axis=-2)
    pai = np.divide(h[idx].sum(axis=-2) * n, den, out=np.zeros_like(den), where=den > 0)
    return pai.mean(axis=-1)


def macro_pai(pred, y, area):
    return float(macro_from_parts(pai_components(pred, y, area), y[..., :-1].sum(1), np.arange(len(y))))


def macro_delta(a, b, y, area, *, resamples=10_000):
    pa, pb = pai_components(a, y, area), pai_components(b, y, area)
    total = y[..., :-1].sum(1)
    delta = lambda i: macro_from_parts(pa, total, i) - macro_from_parts(pb, total, i)
    rng = np.random.default_rng(0)
    draws = np.concatenate([delta(rng.integers(len(y), size=(min(250, resamples - k), len(y))))
                            for k in range(0, resamples, 250)])
    return {"delta": float(delta(np.arange(len(y)))), "ci95": np.percentile(draws, [2.5, 97.5]).tolist()}


def run(out):
    if not torch.cuda.is_available():
        raise RuntimeError("category screening requires CUDA")
    torch.set_num_threads(4)
    wd, cells, y, labels = prepare(out)
    matched, full = category_views(wd, y)
    folder = out / "results/geo_h3_categories" / run_id()
    folder.mkdir(parents=True)
    print(f"run directory: {folder}", flush=True)
    args = argparse.Namespace(hidden=32, epochs=100, patience=15, batch_days=16)
    sources = (Path(__file__), Path(__file__).with_name("h3_spatial.py"),
               Path(__file__).with_name("models") / "stage_c.py", Path(__file__).with_name("models") / "gru.py")
    write_json(folder / "manifest.json", {"dataset_manifest_sha256": DATA_SHA, "thresholds": THRESHOLDS,
        "labels": labels, "seed": 0, "window": wd.L, "config": vars(args), "primary": "macro PAI@5%, 15 named types",
        "device": torch.cuda.get_device_name(), "code_sha256": {p.name: digest(p) for p in sources},
        "gate": "paired validation macro PAI 95% lower bound >0 vs EWM and matched total-history GRU"})
    idx = {s: wd.target_days(s) for s in SPLITS}
    metrics, preds = {}, {}
    device = torch.device("cuda")
    for arm, v in zip(ARMS, (None, matched, full, wd)):
        d = folder / arm
        d.mkdir()
        categorical = arm != ARMS[-1]
        if v is None:
            pred = [bounded_ewm(y, idx[s]) for s in SPLITS]
        else:
            builder = partial(MultiCatGRU, n_categories=len(labels)) if categorical else SeqGRU
            pred = gru_fit(v, device, args, arm, None, d, builder=builder, score=macro_pai if categorical else None)
        preds[arm], metrics[arm] = dict(zip(SPLITS, pred)), {}
        for s, p in preds[arm].items():
            target = y[idx[s]] if categorical else wd.y[idx[s]]
            if p.shape != target.shape or not np.isfinite(p).all() or (p < 0).any():
                raise ValueError(f"invalid predictions: {arm}/{s}")
            np.savez_compressed(d / f"{s}.npz", day_index=idx[s], h3_cell=cells,
                                labels=np.array(labels if categorical else ["total"]), y=target, pred=p)
            total = p.sum(-1) if categorical else p
            m = {"total": evaluate(total, wd.y[idx[s]], wd.area_km2)}
            if categorical:
                m["macro_pai@5%"] = macro_pai(p, target, wd.area_km2)
                m["categories"] = {lab: evaluate(p[..., c], target[..., c], wd.area_km2)
                                   for c, lab in enumerate(labels)}
            metrics[arm][s] = m
        write_json(d / "metrics.json", metrics[arm])
        print(f"ARM_DONE {arm}", flush=True)
    contrasts = {arm: {s: macro_delta(preds[ARMS[2]][s], preds[arm][s], y[idx[s]], wd.area_km2)
                       for s in SPLITS} for arm in ARMS[:2]}
    totals = {s: paired_delta(preds[ARMS[2]][s].sum(-1), preds[ARMS[-1]][s], wd.y[idx[s]], wd.area_km2)
              for s in SPLITS}
    gate = all(m["validation"]["ci95"][0] > 0 for m in contrasts.values())
    write_json(folder / "metrics.json", {"arms": metrics, "macro_contrasts": contrasts,
                                        "sum_vs_direct_total": totals, "validation_gate": gate})
    lines = ["# Chicago H3 category screening", "", f"Run `{folder.name}`, L28, seed 0, exploratory test.",
             "No graphs, POI or mobility. Primary metric: macro PAI@5% over 15 named types; other is excluded.", "",
             "| Split | Arm | Macro PAI@5% | Total PAI@5% | Total MAE |", "|---|---|---:|---:|---:|"]
    for s in SPLITS:
        for arm in ARMS:
            m = metrics[arm][s]
            macro = f"{m['macro_pai@5%']:.3f}" if "macro_pai@5%" in m else "—"
            lines.append(f"| {s} | {arm} | {macro} | {m['total']['pai@5%']:.3f} | {m['total']['mae']:.3f} |")
    lines.append("")
    for arm, comp in {**contrasts, "direct-total GRU (summed category forecast vs direct total)": totals}.items():
        for s, m in comp.items():
            lo, hi = m["ci95"]
            lines.append(f"- {s}: category GRU minus {arm}: {m['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}].")
    lines.extend([f"- Both validation macro lower bounds >0: **{gate}**. No additional arms launched.", "",
                  "| Split | Category | EWM PAI@5% | Matched total-history GRU | Category-history GRU |",
                  "|---|---|---:|---:|---:|"])
    for s in SPLITS:
        for lab in labels:
            vals = [metrics[a][s]["categories"][lab].get("pai@5%") for a in ARMS[:3]]
            lines.append(f"| {s} | {lab} | " + " | ".join("—" if v is None else f"{v:.3f}" for v in vals) + " |")
    (folder / "report.md").write_text("\n".join(lines) + "\n")


def verify_run(out, folder, *, arms=ARMS):
    wd, cells, y, labels = prepare(out)
    m = json.loads((folder / "manifest.json").read_text())
    if (m["dataset_manifest_sha256"], m["labels"], tuple(m["thresholds"])) != (DATA_SHA, labels, THRESHOLDS):
        raise ValueError("wrong category provenance")
    for arm in arms:
        for s in SPLITS:
            idx = wd.target_days(s)
            cat = arm != ARMS[-1]
            with np.load(folder / arm / f"{s}.npz", allow_pickle=False) as saved:
                np.testing.assert_array_equal(saved["day_index"], idx)
                np.testing.assert_array_equal(saved["h3_cell"], cells)
                np.testing.assert_array_equal(saved["labels"], labels if cat else ["total"])
                target = y[idx] if cat else wd.y[idx]
                np.testing.assert_array_equal(saved["y"], target)
                p = saved["pred"]
                if p.shape != target.shape or not np.isfinite(p).all() or (p < 0).any():
                    raise ValueError(f"invalid predictions: {arm}/{s}")
    print(f"Verified pinned mapping and all {len(arms)} prediction supports.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/chicago"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify", type=Path)
    mode.add_argument("--check-inputs", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.verify:
        verify_run(a.out.resolve(), a.verify)
    elif a.check_inputs:
        wd, cells, y, labels = prepare(a.out.resolve())
        print(f"Verified {y.shape} with {len(labels) - 1} named channels, other, and exact total parity.")
    else:
        run(a.out.resolve())
