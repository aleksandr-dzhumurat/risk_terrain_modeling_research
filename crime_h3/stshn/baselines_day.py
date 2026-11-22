"""ST-SHN step 2: day-level baselines on the filtered tensor (plan §7.2) + gbm_static holdout (plan §7.4).

Same grid and same target ("any" head, exclude list applied) as the ST-SHN model, so numbers are
comparable; the old res-9 × 6 h panel is NOT used (violencia_familiar is mixed into its target).

  fixed_map   positive-day rate per cell over all days before the split starts, never updated
  upd_map     same, expanding up to day D-1
  hist_rate   same day-of-week over the last 8 weeks
  ewm_7/_30   exponentially decayed event counts (half-life 7 / 30 days)
  gbm         LightGBM: counts 1/7/28/90 d (total + per-channel 7 d), EWM, neighbours k1, dow, 77 OSM
  gbm_static  calendar + OSM only, trained without the hidden-history cells (spatial holdout, §7.4)
Every score is isotonic-calibrated on val; metrics on test; PAI CIs and paired diffs use the day
block bootstrap (evaluate.py).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import polars as pl
import scipy.sparse as sp

from ..common import cfg, log, path
from ..evaluate import calibrate, metrics, pai_ci, paired_pai_diff
from . import save_json, spath
from .dataset import TensorData, hidden_cells

GBM_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  verbose=-1, num_threads=0)


# ---------- non-learned day-level maps ----------

def rate_before(yany: np.ndarray, upto: int) -> np.ndarray:
    """Positive-day rate per cell over days [0, upto)."""
    return yany[:upto].mean(0) + 1e-4


def expanding_rate(yany: np.ndarray) -> np.ndarray:
    """Positive-day rate over [0, t) for every day t: score[t, r]."""
    cs = np.vstack([np.zeros((1, yany.shape[1]), np.float32), np.cumsum(yany, 0, dtype=np.float32)])
    t = np.arange(yany.shape[0])
    return (cs[t] / np.maximum(t, 1)[:, None]).astype(np.float32) + 1e-4


def hist_rate_dow(yany: np.ndarray, dow: np.ndarray, weeks: int = 8) -> np.ndarray:
    out = np.full(yany.shape, 1e-4, np.float32)
    for t in range(yany.shape[0]):
        ts = [t - 7 * w for w in range(1, weeks + 1) if t - 7 * w >= 0 and dow[t - 7 * w] == dow[t]]
        if ts:
            out[t] = yany[ts].mean(0) + 1e-4
    return out


def ewm_counts(y: np.ndarray, halflife: float) -> np.ndarray:
    a = np.float32(0.5 ** (1 / halflife))
    out = np.zeros(y.shape, np.float32)
    for t in range(1, y.shape[0]):
        out[t] = a * out[t - 1] + y[t - 1]
    return out


# ---------- day-level GBM features (strictly from the past) ----------

def gbm_features(data: TensorData) -> tuple[np.ndarray, list[str], int]:
    """[D, R, F] features and names; returns (feats, names, n_hist) where the first n_hist columns are
    history features (everything after them is calendar + static, for gbm_static)."""
    ycnt, D, R = data.ycnt, data.D, data.R
    dow = pl.read_parquet(spath("days.parquet"))["dow"].to_numpy()
    cal = pl.read_parquet(spath("days.parquet")).select("is_holiday", "is_payday").to_numpy()
    static = data.static.numpy()
    a1 = sp.load_npz(path("A_adj.npz")).tocsr()

    hist: list[tuple[str, np.ndarray]] = []
    cs = np.vstack([np.zeros((1, R), np.float32), np.cumsum(ycnt.sum(2), 0, dtype=np.float32)])
    t = np.arange(D)
    for w in (1, 7, 28, 90):
        hist.append((f"cnt_{w}d", (cs[t] - cs[np.maximum(0, t - w)])[:, :, None]))
    cs_ch = np.vstack([np.zeros((1, R, data.C), np.float32), np.cumsum(ycnt, 0, dtype=np.float32)])
    for c in range(data.C):
        hist.append((f"cnt7d_ch{c}", (cs_ch[t] - cs_ch[np.maximum(0, t - 7)])[:, :, c:c + 1]))
    for hl in (7, 30):
        hist.append((f"ewm_{hl}d", ewm_counts(ycnt.sum(2), hl)[:, :, None]))
    for w in (1, 7, 30):
        nb = (a1 @ (cs[t] - cs[np.maximum(0, t - w)]).T).T      # k1-neighbour events, past w days
        hist.append((f"nbr_cnt_{w}d", np.asarray(nb)[:, :, None]))

    cal_f = [np.broadcast_to(np.eye(7, dtype=np.float32)[dow][:, None, :], (D, R, 7)),
             np.broadcast_to(cal.astype(np.float32)[:, None, :], (D, R, 2))]
    st_f = [np.broadcast_to(static[None], (D, R, static.shape[1]))]

    names = [n for n, _ in hist] + [f"dow_{i}" for i in range(7)] + ["is_holiday", "is_payday"] \
        + [f"osm_{i}" for i in range(static.shape[1])]
    feats = np.concatenate([f for _, f in hist] + cal_f + st_f, axis=2).astype(np.float32)
    return feats, names, len(hist)


def train_gbm_day(data: TensorData, feats: np.ndarray, cell_mask: np.ndarray, rng) -> lgb.Booster:
    sp_, y = data.splits, data.yany
    r = cfg()["gbm_neg_rate"]

    def rows(a: int, b: int):
        keep = ((y[a:b] > 0) | (rng.random((b - a, y.shape[1])) < r)) & cell_mask[None, :]
        ts, cs = np.nonzero(keep)
        w = np.where(y[a:b][ts, cs] > 0, 1.0, 1.0 / r).astype(np.float32)
        return ts + a, cs, y[a:b][ts, cs].astype(np.float32), w

    tr, va = rows(*sp_["train"]), rows(*sp_["val"])
    dtr = lgb.Dataset(feats[tr[0], tr[1]], tr[2], weight=tr[3], free_raw_data=True)
    dva = lgb.Dataset(feats[va[0], va[1]], va[2], weight=va[3], reference=dtr)
    m = lgb.train(GBM_PARAMS, dtr, 3000, valid_sets=[dva],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    log.info("stshn gbm: %d train rows, best iter %d", len(tr[2]), m.best_iteration)
    return m


def predict_gbm_day(m: lgb.Booster, feats: np.ndarray, days: np.ndarray, chunk: int = 16) -> np.ndarray:
    out = np.empty((len(days), feats.shape[1]), np.float32)
    for i in range(0, len(days), chunk):
        dd = days[i:i + chunk]
        out[i:i + len(dd)] = m.predict(feats[dd].reshape(-1, feats.shape[2]),
                                       num_iteration=m.best_iteration).reshape(len(dd), -1)
    return out


# ---------- run ----------

def run() -> None:
    data = TensorData()
    (va, vb), (ta, tb) = data.splits["val"], data.splits["test"]
    y_val, y_test = data.ycnt_any[va:vb], data.ycnt_any[ta:tb]
    dow = pl.read_parquet(spath("days.parquet"))["dow"].to_numpy()
    rng = np.random.default_rng(cfg()["seed"])
    all_cells = np.ones(data.R, bool)

    scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}          # name -> (val, test)
    scores["fixed_map"] = (np.tile(rate_before(data.yany, va), (vb - va, 1)),
                           np.tile(rate_before(data.yany, ta), (tb - ta, 1)))
    scores["upd_map"] = expanding_rate(data.yany)[va:vb], expanding_rate(data.yany)[ta:tb]
    scores["hist_rate"] = hist_rate_dow(data.yany, dow)[va:vb], hist_rate_dow(data.yany, dow)[ta:tb]
    scores["ewm_7"] = ewm_counts(data.ycnt_any, 7)[va:vb], ewm_counts(data.ycnt_any, 7)[ta:tb]
    scores["ewm_30"] = ewm_counts(data.ycnt_any, 30)[va:vb], ewm_counts(data.ycnt_any, 30)[ta:tb]

    feats, names, n_hist = gbm_features(data)
    m = train_gbm_day(data, feats, all_cells, rng)
    scores["gbm"] = (predict_gbm_day(m, feats, np.arange(va, vb)),
                     predict_gbm_day(m, feats, np.arange(ta, tb)))

    results, cal_p, stats = {}, {}, {}
    for name, (s_val, s_test) in scores.items():
        p = calibrate(s_val, y_val, s_test)
        cal_p[name], results[name] = p, metrics(p, y_test)
        np.save(spath(f"pred_test_{name}.npy"), p.astype(np.float32))
        stats[name] = {"PAI5_ci": pai_ci(p, y_test, 0.05)}
        if name != "fixed_map":
            stats[name]["vs_fixed_map"] = paired_pai_diff(p, cal_p["fixed_map"], y_test, 0.05)

    # spatial holdout (plan §7.4): calendar + OSM only, trained without the hidden-history cells
    hidden = hidden_cells()
    static_feats = feats[:, :, n_hist:]
    m_h = train_gbm_day(data, static_feats, ~hidden, rng)
    pv = predict_gbm_day(m_h, static_feats, np.arange(va, vb))
    pt = predict_gbm_day(m_h, static_feats, np.arange(ta, tb))
    hold = {"hidden_cells": int(hidden.sum()),
            "gbm_static_hidden_cells": metrics(
                calibrate(pv[:, hidden], y_val[:, hidden], pt[:, hidden]), y_test[:, hidden])}
    np.save(spath("pred_test_gbm_static_hidden.npy"),
            calibrate(pv[:, hidden], y_val[:, hidden], pt[:, hidden]).astype(np.float32))

    save_json({"test": results, "pai_bootstrap": stats, "spatial_holdout": hold,
               "gbm_features": names[:n_hist] + ["…calendar…", "…osm…"]}, "metrics_baselines_day.json")
    for name, r in results.items():
        log.info("stshn baseline %-11s PAI@5%% %.3f  hit@5%% %.3f", name, r["PAI@5%"], r["hit@5%"])
