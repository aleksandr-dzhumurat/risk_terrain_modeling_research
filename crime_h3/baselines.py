"""Step 7 (+ 9.3 ablations, spatial holdout): baselines on the H3 × 6 h panel.

  hist_rate   frequency in the same weekly slot (slot-of-day × dow) over the last 8 weeks
  kde         ProMap-style: exponentially decayed past events (half-life 14 d), smoothed over k-rings
  gbm_*       LightGBM, all positives + gbm_neg_rate of negatives (weight 1/rate):
                gbm_hist      history + calendar only (no OSM)
                gbm_hist_poi  + POI features
                gbm_full      + roads / buildings / land use / centrality
Every model's scores are isotonic-calibrated on val; metrics are on test.
Spatial holdout: a static-only model (OSM + calendar, no history) trained without 20% of res-6 parent areas,
evaluated on those areas, vs the same model trained on all areas: does map context transfer?
"""
from __future__ import annotations

import time

import lightgbm as lgb
import numpy as np
import polars as pl

from .common import cfg, kring_matrix, load_cells, log, path, save_json, slots_per_day, split_ranges
from .evaluate import calibrate, metrics, reliability_table
from .features import CAL_COLS, Panel, calendar_matrix, ewm_past, load_panel, spatial

GBM_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=127, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  verbose=-1, num_threads=0)


# ---------- non-learned baselines ----------

def hist_rate(panel: Panel) -> np.ndarray:
    spd = slots_per_day()
    t = np.arange(panel.y.shape[0])
    weeks = np.clip(t // (7 * spd), 1, 8)[:, None].astype(np.float32)
    return panel.dyn["cnt_same_weekslot_8w"] / weeks + 1e-4 * panel.dyn["rate_all"]   # tie-break


def kde(panel: Panel) -> np.ndarray:
    e = ewm_past(panel.y, 14 * slots_per_day())
    a1 = kring_matrix(panel.cells, 1, include_self=False)
    a2 = (kring_matrix(panel.cells, 2, include_self=False) - a1).tocsr()
    return e + 0.5 * spatial(a1, e) + 0.15 * spatial(a2, e)     # ~Gaussian kernel, bandwidth ≈ 1 ring


# ---------- LightGBM ----------

def feature_names(panel: Panel, kind: str) -> tuple[list[str], list[str]]:
    dyn = [] if kind == "static" else list(panel.dyn)
    if kind == "hist":
        st = []
    elif kind == "hist_poi":
        st = [c for c in panel.static_names if c.startswith("poi_")]
    else:
        st = list(panel.static_names)
    return dyn, st


def build_x(panel: Panel, ts: np.ndarray, cs: np.ndarray, dyn: list[str], st: list[str],
            cal: np.ndarray) -> np.ndarray:
    parts = [panel.dyn[f][ts, cs][:, None] for f in dyn]
    if st:
        parts.append(panel.static[cs][:, [panel.static_names.index(c) for c in st]])
    parts.append(cal[ts])
    return np.hstack(parts).astype(np.float32)


def sample_rows(panel: Panel, a: int, b: int, cells_mask: np.ndarray, rate: float, rng) -> tuple:
    yb = panel.ybin[a:b]
    keep = (yb > 0) | (rng.random(yb.shape) < rate)
    keep &= cells_mask[None, :]
    ts, cs = np.nonzero(keep)
    y = yb[ts, cs].astype(np.float32)
    w = np.where(y > 0, 1.0, 1.0 / rate).astype(np.float32)
    return ts + a, cs, y, w


def train_gbm(panel: Panel, kind: str, cells_mask: np.ndarray, rng) -> tuple[lgb.Booster, list[str]]:
    sp_ = split_ranges()
    dyn, st = feature_names(panel, kind)
    cal = calendar_matrix(panel.cal)
    names = dyn + st + CAL_COLS
    r = cfg()["gbm_neg_rate"]
    tr = sample_rows(panel, *sp_["train"], cells_mask, r, rng)
    va = sample_rows(panel, *sp_["val"], cells_mask, r, rng)
    dtr = lgb.Dataset(build_x(panel, tr[0], tr[1], dyn, st, cal), tr[2], weight=tr[3], feature_name=names,
                      categorical_feature=["slot_of_day", "dow"], free_raw_data=True)
    dva = lgb.Dataset(build_x(panel, va[0], va[1], dyn, st, cal), va[2], weight=va[3], reference=dtr)
    t = time.perf_counter()
    m = lgb.train(GBM_PARAMS, dtr, 3000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    log.info("gbm_%s: %d train rows, %d features, best iter %d, val logloss %.4f (%.0fs)",
             kind, len(tr[2]), len(names), m.best_iteration, m.best_score["valid_0"]["binary_logloss"],
             time.perf_counter() - t)
    return m, names


def predict_gbm(m: lgb.Booster, panel: Panel, kind: str, a: int, b: int, chunk: int = 24) -> np.ndarray:
    dyn, st = feature_names(panel, kind)
    cal = calendar_matrix(panel.cal)
    n = len(panel.cells)
    out = np.empty((b - a, n), np.float32)
    for s in range(a, b, chunk):
        e = min(b, s + chunk)
        ts = np.repeat(np.arange(s, e), n)
        cs = np.tile(np.arange(n), e - s)
        out[s - a:e - a] = m.predict(build_x(panel, ts, cs, dyn, st, cal),
                                     num_iteration=m.best_iteration).reshape(e - s, n)
    return out


def shap_summary(m: lgb.Booster, panel: Panel, kind: str, names: list[str], rng, n: int = 20000) -> list[dict]:
    a, b = split_ranges()["test"]
    ts = rng.integers(a, b, n)
    cs = rng.integers(0, len(panel.cells), n)
    dyn, st = feature_names(panel, kind)
    contrib = m.predict(build_x(panel, ts, cs, dyn, st, calendar_matrix(panel.cal)), pred_contrib=True,
                        num_iteration=m.best_iteration)[:, :-1]
    imp = np.abs(contrib).mean(0)
    order = np.argsort(-imp)
    return [{"feature": names[i], "mean_abs_shap": round(float(imp[i]), 5)} for i in order[:30]]


# ---------- run ----------

def run() -> None:
    rng = np.random.default_rng(cfg()["seed"])
    panel = load_panel()
    sp_ = split_ranges()
    (va, vb), (ta, tb) = sp_["val"], sp_["test"]
    y_val, y_test = panel.y[va:vb], panel.y[ta:tb]
    all_cells = np.ones(len(panel.cells), bool)
    results, preds = {}, {}

    for name, fn in [("hist_rate", hist_rate), ("kde", kde)]:
        s = fn(panel)
        preds[name] = calibrate(s[va:vb], y_val, s[ta:tb])

    shap = {}
    for kind in ("hist", "hist_poi", "full"):
        m, names = train_gbm(panel, kind, all_cells, rng)
        m.save_model(str(path(f"gbm_{kind}.txt")), num_iteration=m.best_iteration)
        preds[f"gbm_{kind}"] = calibrate(predict_gbm(m, panel, kind, va, vb), y_val,
                                         predict_gbm(m, panel, kind, ta, tb))
        if kind == "full":
            shap = shap_summary(m, panel, kind, names, rng)

    for name, p in preds.items():
        results[name] = metrics(p, y_test)
        log.info("%-13s %s", name, "  ".join(f"{k} {v:.3f}" for k, v in results[name].items()))
    np.save(path("pred_test_gbm_full.npy"), preds["gbm_full"].astype(np.float16))
    np.save(path("pred_test_hist_rate.npy"), preds["hist_rate"].astype(np.float16))

    # spatial holdout (plan §9.1): does static OSM context transfer to unseen areas?
    cells = load_cells()
    parents = cells["parent"].unique().sort().to_numpy()
    held = rng.choice(parents, int(round(cfg()["spatial_holdout_frac"] * len(parents))), replace=False)
    hmask = cells["parent"].is_in(held).to_numpy()
    spatial_res = {}
    for label, mask in [("static_trained_without_holdout", ~hmask), ("static_trained_on_all", all_cells)]:
        m, _ = train_gbm(panel, "static", mask, rng)
        pv = predict_gbm(m, panel, "static", va, vb)[:, hmask]
        pt = predict_gbm(m, panel, "static", ta, tb)[:, hmask]
        spatial_res[label] = metrics(calibrate(pv, y_val[:, hmask], pt), y_test[:, hmask])
    spatial_res["gbm_full_on_holdout_cells"] = metrics(preds["gbm_full"][:, hmask], y_test[:, hmask])
    spatial_res["hist_rate_on_holdout_cells"] = metrics(preds["hist_rate"][:, hmask], y_test[:, hmask])
    spatial_res["_holdout"] = {"parents": len(held), "cells": int(hmask.sum()),
                               "events_test": int(y_test[:, hmask].sum())}

    save_json({"test": results, "spatial_holdout": spatial_res, "shap_gbm_full": shap,
               "reliability_gbm_full": reliability_table(preds["gbm_full"], y_test)}, "metrics_baselines.json")
    write_report(results, spatial_res, shap)


def write_report(results: dict, spatial_res: dict, shap: list[dict]) -> None:
    cols = ["hit@1%", "hit@5%", "PAI@5%", "hit@10%", "PR-AUC", "ROC-AUC", "Brier", "ECE", "top5%_stability"]

    def table(rows: dict) -> str:
        head = "| model | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n"
        return head + "".join(
            f"| {n} | " + " | ".join(f"{r[c]:.4f}" if c in ("Brier", "ECE") else f"{r[c]:.3f}" for c in cols)
            + " |\n" for n, r in rows.items() if not n.startswith("_"))

    hold = spatial_res["_holdout"]
    md = (f"# Baselines (test split)\n\n{table(results)}\n"
          f"## Spatial holdout ({hold['parents']} res-6 areas, {hold['cells']} cells, {hold['events_test']} test events)\n\n"
          f"{table(spatial_res)}\n## Top SHAP features (gbm_full)\n\n"
          + "".join(f"- `{s['feature']}`: {s['mean_abs_shap']}\n" for s in shap[:20]))
    path("report_baselines.md").write_text(md)
    pl.DataFrame([{"model": n, **r} for n, r in results.items()]).write_csv(path("metrics_baselines.csv"))
