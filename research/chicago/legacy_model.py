"""Legacy community-area LightGBM comparison used by the Chicago model stage."""

from __future__ import annotations

import datetime as dt
import logging
from pathlib import Path

import numpy as np
import polars as pl

from pipelines.chicago.constants import FEATURE_SUFFIXES, N_AREAS
from pipelines.chicago.io import save_manifest, write_json as _write_json
from .evaluation import day_hits

log = logging.getLogger("chicago")


def run_model(args) -> None:
    import lightgbm as lgb

    out = Path(args.out).resolve()
    rdir = out / "results"
    rdir.mkdir(parents=True, exist_ok=True)
    mt = pl.read_parquet(out / "gold" / "model_table.parquet")
    areas = pl.read_parquet(out / "silver" / "areas.parquet").sort("area")
    area_km2 = areas["area_km2"].to_numpy().astype(np.float64)
    mt = mt.sort("day", "area")
    days = mt["day"].unique().sort().to_list()
    D, A = len(days), mt["area"].n_unique()
    assert mt.height == D * A, f"model_table grid broken: {mt.height} != {D}x{A}"
    assert A == N_AREAS

    splits = mt["split"].to_numpy()
    y = mt["target_crime_count"].to_numpy().astype(np.float64)
    tr, va, te = splits == "train", splits == "validation", splits == "test"
    assert tr.any() and va.any() and te.any(), "model stage needs train/validation/test splits"

    cal = ([f"dow_{i}" for i in range(1, 8)] + [f"month_{m}" for m in range(1, 13)] +
           ["is_weekend", "is_holiday", "doy_sin", "doy_cos"])
    crime_f = [f"crime_count_{s}" for s in FEATURE_SUFFIXES]
    rs_f = [f"rideshare_{sd}_{s}" for sd in ("pickups", "dropoffs") for s in FEATURE_SUFFIXES]
    tx_f = [f"taxi_{sd}_{s}" for sd in ("pickups", "dropoffs") for s in FEATURE_SUFFIXES]
    od_f = [f"{w}flow_crime_{h}_past" for h in ("ewm7", "ewm30") for w in ("in", "out")]
    poi_f = [c for c in mt.columns if c.startswith("poi_") and c != "poi_available"]
    base = cal + crime_f + ["area_km2"]
    bsets = {
        "B0_ewm30": [],
        "B1_calendar": base,
        "B2_rideshare": base + rs_f,
        "B3_taxi": base + rs_f + tx_f,
        "B4_od": base + rs_f + tx_f + od_f,
        "B5_poi": base + rs_f + tx_f + od_f + poi_f,
    }

    params = dict(objective="poisson", learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=100, feature_fraction=0.9, bagging_fraction=0.9,
                  bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0, metric="None")

    y_va = y[va].reshape(-1, A)

    def feval_pai(preds: np.ndarray, _dset) -> tuple[str, float, bool]:
        p = np.asarray(preds).reshape(-1, A)
        hits, share = day_hits(p, y_va, area_km2, 0.05)
        pai = hits.sum() / max(y_va.sum(), 1) / max(share.mean(), 1e-9)
        return "pai5", float(pai), True

    preds_test: dict[str, np.ndarray] = {}
    for name, feats in bsets.items():
        if name == "B0_ewm30":
            preds_test[name] = mt["crime_count_ewm30_past"].to_numpy().astype(np.float64)[te]
            log.info(f"{name}: EWM-30 baseline (no training)")
            continue
        if name == "B5_poi" and not poi_f:
            log.warning("B5 skipped: no POI features (--skip-osm run)")
            continue
        X = mt.select(feats).to_numpy().astype(np.float64)
        dtr = lgb.Dataset(X[tr], y[tr])
        dva = lgb.Dataset(X[va], y[va], reference=dtr)
        m = lgb.train(params, dtr, num_boost_round=3000, valid_sets=[dva], feval=feval_pai,
                      callbacks=[lgb.early_stopping(100, first_metric_only=True, verbose=False)])
        preds_test[name] = m.predict(X[te], num_iteration=m.best_iteration)
        m.save_model(str(rdir / f"lgb_{name}.txt"))
        log.info(f"{name}: best_iter={m.best_iteration}")

    y_te = y[te]
    ym = y_te.reshape(-1, A)
    te_area = mt.filter(pl.col("split") == "test")["area"].to_numpy()
    te_day = mt.filter(pl.col("split") == "test")["day"].to_list()
    te_days_arr = np.array(te_day, dtype="datetime64[D]")

    metrics: dict[str, dict] = {}
    for name, p in preds_test.items():
        pm = p.reshape(-1, A)
        per = {}
        for k in (0.01, 0.05, 0.10):
            hits, share = day_hits(pm, ym, area_km2, k)
            hit = hits.sum() / max(ym.sum(), 1)
            sel = float(share[ym.sum(1) > 0].mean())
            per[f"hit@{k:.0%}"] = round(float(hit), 4)
            per[f"pai@{k:.0%}"] = round(float(hit / sel) if sel > 0 else float("nan"), 3)
            per[f"selected_share@{k:.0%}"] = round(sel, 4)
        n_area = max(1, int(np.ceil(0.05 * A)))
        day_hits_area = []
        for t in range(pm.shape[0]):
            if ym[t].sum() <= 0:
                continue
            order = np.lexsort((np.arange(A), -np.nan_to_num(pm[t], nan=-np.inf)))
            day_hits_area.append(ym[t][order[:n_area]].sum() / ym[t].sum())
        per["hit@5%_by_area_count"] = round(float(np.mean(day_hits_area)), 4)
        per["pred_mean"] = round(float(np.nanmean(p)), 3)
        per["actual_mean"] = round(float(ym.mean()), 3)
        metrics[name] = per
        pl.DataFrame({"day": te_days_arr, "area": te_area, "y": y_te.astype(int),
                      "pred": p.astype(float)}).write_parquet(rdir / f"pred_test_{name}.parquet")

    rng = np.random.default_rng(0)
    T_te = ym.shape[0]
    boot_idx = rng.integers(0, T_te, (10_000, T_te))
    tot = ym.sum(1)
    ci = {}
    hits_b, share_b = day_hits(preds_test["B0_ewm30"].reshape(-1, A), ym, area_km2, 0.05)
    pai_b = (hits_b[boot_idx].sum(1) / np.maximum(tot[boot_idx].sum(1), 1) /
             np.maximum(share_b[boot_idx].mean(1), 1e-9))
    for name, p in preds_test.items():
        if name == "B0_ewm30":
            continue
        hits, share = day_hits(p.reshape(-1, A), ym, area_km2, 0.05)
        pai = (hits[boot_idx].sum(1) / np.maximum(tot[boot_idx].sum(1), 1) /
               np.maximum(share[boot_idx].mean(1), 1e-9))
        d = pai - pai_b
        ci[name] = [round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]

    cols = ["model"] + list(next(iter(metrics.values())).keys())
    pl.DataFrame({c: [m.get(c) for m in metrics.values()] if c != "model" else list(metrics)
                  for c in cols}).write_csv(rdir / "metrics.csv")
    _write_json(rdir / "metrics.json", {"metrics": metrics, "delta_pai5_vs_B0_ci": ci})
    lines = ["# Model comparison (plan §7, G4)", "",
             "Primary metric: PAI@5% with a territorial budget (cumulative area, not area count).",
             "Test: 2025, all 77 areas x all days; every model predicts the same grid.", "",
             "| model | hit@1% | PAI@1% | hit@5% | PAI@5% | hit@10% | PAI@10% | "
             "hit@5% by area count | pred mean | actual mean |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in metrics.items():
        lines.append(f"| {name} | {m['hit@1%']} | {m['pai@1%']} | {m['hit@5%']} | "
                     f"**{m['pai@5%']}** | {m['hit@10%']} | {m['pai@10%']} | "
                     f"{m['hit@5%_by_area_count']} | {m['pred_mean']} | {m['actual_mean']} |")
    lines += ["", "Paired day-block bootstrap (10k resamples), delta PAI@5% vs B0 (95% CI):", ""]
    for name, c in ci.items():
        lines.append(f"- {name}: {c[0]:+.3f} .. {c[1]:+.3f} "
                     f"({'significant' if c[0] > 0 or c[1] < 0 else 'not significant'})")
    lines += ["", "Notes: see the dataset audit for taxi availability; LightGBM handles NaN "
              "natively; boosting is LightGBM (project library) rather than the plan's CatBoost. "
              "POI are a current OSM snapshot (infrastructure look-ahead, plan §6)."]
    (rdir / "model_comparison.md").write_text("\n".join(lines) + "\n")
    save_manifest(out, {"stage": "model",
                        "finished": dt.datetime.now().isoformat(timespec="seconds"),
                        "models": list(preds_test)})
    log.info("model stage done: " +
              ", ".join(f"{n}: PAI@5% {m['pai@5%']}" for n, m in metrics.items()))
