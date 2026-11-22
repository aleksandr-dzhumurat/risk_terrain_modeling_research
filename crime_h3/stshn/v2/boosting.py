"""Boosting baselines b1–b3 (spec §P0.3) + the c0 legacy-static reference.

b1: LightGBM over causal temporal features (lags 1/7/28/90 + expanding mask, EWM counts,
    rolling positives, calendar, availability/hidden masks).
b2: b1 + all 83 static urban features; also evaluated on the spatial holdout (hidden-history
    cells excluded from training, their history-derived features fully masked).
b3: residual boosting over the frozen EWM prior: logit(p) = logit(p_EWM) + f_GBM(x) via a
    custom objective with the base logit as init_score (grad p−y, hess p(1−p));
    f = 0 reproduces the EWM ranking exactly (identity check in metrics).

Features are raw (not z-normalised) for the trees; everything causal; train-days-only fitting;
early stopping on val PAI@5 (custom feval, closures carry the val layout); 3 seeds via bagging.
"""
from __future__ import annotations

import json
import os
import time

import lightgbm as lgb
import numpy as np
import polars as pl

from ...common import cfg, log, path
from ...evaluate import hit_rate_pai, metrics, paired_pai_diff
from .. import spath
from ..dataset import TensorData
from . import exp_dir, save_json
from .features import V2Features, EPS
from .train import _md5, count_ewm30, FAMILIES

LGB_PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  num_threads=0, verbose=-1)


def _features(data: V2Features, days: np.ndarray, static: bool) -> np.ndarray:
    """Raw causal feature rows [n_days, R, F] (flat temporal block, optionally + static)."""
    X = data.flat[days]                                              # already hidden-masked where needed
    if static:
        X = np.concatenate([X, np.broadcast_to(data.static[None], (len(days), data.R, data.n_static))], 2)
    return X.astype(np.float32)


def run_boost(exp_id: str, seed: int) -> dict:
    spec = FAMILIES[exp_id]
    data = V2Features()
    out = exp_dir(exp_id, seed)
    smoke = bool(os.environ.get("STSHN_V2_SMOKE"))
    (tra, trb), (va, vb), (ta, tb) = data.splits["train"], data.splits["val"], data.splits["test"]
    hidden = data.hidden
    holdout, residual = bool(spec.get("holdout")), bool(spec.get("residual"))
    static = "static" in spec.get("feats", "")

    if smoke:
        trb, vb, tb = min(tra + 20, trb), min(va + 5, vb), min(ta + 3, tb)
    tr_days, va_days, te_days = np.arange(tra, trb), np.arange(va, vb), np.arange(ta, tb)

    Xtr, Xva, Xte = (_features(data, d, static) for d in (tr_days, va_days, te_days))
    ytr = data.yany[tr_days]
    yva = data.yany[va_days]
    yte = data.yany[te_days]
    ycnt_te = data.ycnt_any[te_days]

    if holdout:                                                      # exclude hidden cells from fitting
        Xtr, ytr = Xtr[:, ~hidden], ytr[:, ~hidden]
        Xva, yva = Xva[:, ~hidden], yva[:, ~hidden]

    init_tr = init_va = None
    if residual:
        init_tr = data.logit_ewm[tr_days]
        init_va = data.logit_ewm[va_days]
        if holdout:
            init_tr, init_va = init_tr[:, ~hidden], init_va[:, ~hidden]
        init_tr = init_tr.astype(np.float64).reshape(-1)
        init_va = init_va.astype(np.float64).reshape(-1)

    rate = cfg()["gbm_neg_rate"]
    rng = np.random.default_rng(seed)
    ytr_flat = ytr.reshape(-1)
    pos = ytr_flat > 0
    neg = (rng.random(len(ytr_flat)) < rate) & ~pos
    sel = pos | neg
    w = np.where(pos, 1.0, 1.0 / rate).astype(np.float64)

    params = dict(LGB_PARAMS, seed=seed, bagging_seed=seed, feature_fraction_seed=seed,
                  data_random_seed=seed)

    # the feval compares against the SAME cell subset the model ranks (seen cells for holdout
    # runs) — the full-grid ycnt would misalign columns and produce a garbage early-stop signal
    ycnt_va_fe = data.ycnt_any[va_days][:, ~hidden] if holdout else data.ycnt_any[va_days]

    if residual:
        ytr_flat_sel = ytr_flat[sel]                                 # objective sees the sampled subset
        # NOTE: with init_score, LightGBM passes preds that ALREADY INCLUDE the base logit to a
        # custom objective/feval (verified empirically); the prior must NOT be added a second time.

        def obj(preds, _ds):                                         # proper binary residual on base logit
            p = 1.0 / (1.0 + np.exp(-preds))
            return p - ytr_flat_sel, p * (1.0 - p)

        def feval_r(preds, _ds):
            p = (1.0 / (1.0 + np.exp(-preds))).reshape(yva.shape)
            return "pai5", hit_rate_pai(p, ycnt_va_fe, 0.05)[1], True

        dtr = lgb.Dataset(Xtr.reshape(-1, Xtr.shape[-1])[sel], ytr_flat_sel, weight=w[sel],
                          init_score=init_tr[sel], free_raw_data=True)
        dva = lgb.Dataset(Xva.reshape(-1, Xva.shape[-1]), yva.reshape(-1),
                          init_score=init_va, reference=dtr)
        params_r = dict(params, objective=obj)                       # LightGBM 4.x: callable objective
        t0 = time.perf_counter()
        m = lgb.train(params_r, dtr, 2000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False)], feval=feval_r)
    else:
        def feval(preds, _ds):
            p = preds.reshape(yva.shape)
            return "pai5", hit_rate_pai(p, ycnt_va_fe, 0.05)[1], True

        dtr = lgb.Dataset(Xtr.reshape(-1, Xtr.shape[-1])[sel], ytr_flat[sel], weight=w[sel])
        dva = lgb.Dataset(Xva.reshape(-1, Xva.shape[-1]), yva.reshape(-1), reference=dtr)
        t0 = time.perf_counter()
        m = lgb.train(params, dtr, 2000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False)], feval=feval)
        fobj, feval = None, feval
    wall = time.perf_counter() - t0

    def predict(X: np.ndarray, init: np.ndarray | None) -> np.ndarray:
        raw = m.predict(X.reshape(-1, X.shape[-1]), num_iteration=m.best_iteration)
        if residual and init is not None:
            return (1.0 / (1.0 + np.exp(-(init.reshape(-1) + raw)))).reshape(X.shape[:2])
        return raw.reshape(X.shape[:2])

    # prior for prediction: hidden cells have no usable EWM — documented fallback prior 0
    if residual:
        base_va = data.logit_ewm[va_days].astype(np.float64)
        base_te = data.logit_ewm[te_days].astype(np.float64).copy()
        if holdout:
            base_va = base_va[:, ~hidden].copy()                     # matches the sliced Xva
        base_te[:, hidden] = 0.0
        pva = predict(Xva, base_va)
        pte = predict(Xte, base_te)
    else:
        pva = predict(Xva, None)
        pte = predict(Xte, None)
    ycnt_va = data.ycnt_any[va_days][:, ~hidden] if holdout else data.ycnt_any[va_days]

    res: dict = {"params": m.num_trees(), "wall_seconds": wall, "best_iter": m.best_iteration,
                 "deterministic_given_seed": True, "seed": seed, "feature_set": spec.get("feats")}
    res["val"] = metrics(pva, ycnt_va)
    if not smoke:
        res["test"] = metrics(pte, ycnt_te)
        if holdout:
            res["test_hidden"] = metrics(pte[:, hidden], ycnt_te[:, hidden])
            res["test_seen"] = metrics(pte[:, ~hidden], ycnt_te[:, ~hidden])
        ewm = count_ewm30(data)
        res["ewm30_pai5_reference"] = hit_rate_pai(ewm[ta:tb], ycnt_te, 0.05)[1]
        res["paired_vs_ewm30"] = paired_pai_diff(pte, ewm[ta:tb], ycnt_te, 0.05)
        if residual:
            p0 = 1.0 / (1.0 + np.exp(-data.logit_ewm[te_days].astype(np.float64)))
            res["identity_f0_pai5"] = hit_rate_pai(p0, ycnt_te, 0.05)[1]
    save_json(res, out / "metrics.json")
    imp = m.feature_importance("gain")
    names = [f"tmp_{i}" for i in range(data.flat.shape[2])] + \
            (list(data.static_cols) if static else [])
    save_json({n: float(g) for n, g in zip(names[:len(imp)], imp)},
              out / "feature_importance.json")
    save_json({"experiment": exp_id, "seed": seed, "spec": spec, "lgb_params": params,
               "data_md5": _md5(spath("X_counts.npy")), "best_iter": m.best_iteration,
               "wall_seconds": wall}, out / "run_manifest.json")
    if not smoke:
        cells = pl.read_parquet(path("cells.parquet"))["cell"].to_list()
        n = len(te_days)
        lg = np.log(np.clip(pte, EPS, 1 - EPS) / (1 - np.clip(pte, EPS, 1 - EPS)))
        pl.DataFrame({"day": np.repeat(te_days, data.R),
                      "h3_cell": np.tile(np.array(cells, dtype=object), n),
                      "y_true_any": yte.reshape(-1).astype(np.int8),
                      "y_true_count": ycnt_te.reshape(-1).astype(np.int32),
                      "p_pred": pte.reshape(-1).astype(np.float32),
                      "p_ewm": data.p_ewm_masked[te_days].reshape(-1),
                      "residual_logit": (lg - np.nan_to_num(data.logit_ewm[te_days])).reshape(-1).astype(np.float32),
                      "is_hidden_history": np.tile(hidden, n),
                      "history_available_days": np.where(
                          np.tile(hidden, n), 0, np.repeat(te_days, data.R)).astype(np.int32),
                      "seed": seed, "model_id": exp_id}).write_parquet(out / "predictions_test.parquet")
    log.info("v2 %s seed %d: best iter %d, test PAI@5%% %.3f", exp_id, seed, m.best_iteration,
             res.get("test", {}).get("PAI@5%", float("nan")))
    return res


def run_legacy_static(exp_id: str) -> dict:
    """v2_c0_static: reuse of the legacy `gbm_static_hidden_cells` run (spec §6 shared artifact)."""
    from ..dataset import hidden_cells
    src = spath("metrics_baselines_day.json")
    g = json.loads(src.read_text()).get("spatial_holdout", {}).get(
        "gbm_static_hidden_cells") if src.exists() else None
    pred = spath("pred_test_gbm_static_hidden.npy")
    out = exp_dir(exp_id, 0)
    res: dict = {"params": None, "deterministic": True, "family": "c"}
    if pred.exists():
        td = TensorData()
        hid = hidden_cells()
        ta, tb = td.splits["test"]
        res["test_hidden"] = metrics(np.load(pred), td.ycnt_any[ta:tb][:, hid])
    elif g:
        res["test_hidden"] = g
    else:
        res["status"] = "blocked: legacy gbm_static predictions not found"
    save_json(res, out / "metrics.json")
    save_json({"experiment": exp_id, "seed": 0, "deterministic": True, "legacy_reuse": True,
               "source": "data/lima/h3/res8/stshn/pred_test_gbm_static_hidden.npy",
               "data_md5": _md5(spath("X_counts.npy"))}, out / "run_manifest.json")
    log.info("v2 %s: legacy static reference %s", exp_id,
             res.get("test_hidden", {}).get("PAI@5%", "N/A") if isinstance(res.get("test_hidden"), dict)
             else res.get("status", "done"))
    return res
