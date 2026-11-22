"""Stage D (§6.5): multi-view ensembles and optimal territory selection.

Multi-view: convex stacking over research-track views with validation predictions
(temporal GRU, category HAGEN, typed-graph hetero_temporal when available, EWM-30).
Weights are selected on VALIDATION PAI@5% only (grid over the simplex); the test
period is never used for weight fitting.

Territory selection: the project's budget_select sorts by score and overshoots
the 5% area budget; the optimal-selection optimizer solves the per-day knapsack
(exact DP over discretized areas) maximizing the model's own predicted hits
under a hard <=5% area cap. Gains are therefore bounded by the selection-rule
gap (overshoot removal), not by new information — stated explicitly in the report.

CLI: uv run research/chicago/multiview.py --dataset-version v1 --out data/chicago
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.chicago.common import evaluate, load_dataset, paired_delta  # noqa: E402
from research.chicago.datasets.windows import CRIME_COL, ewm_past  # noqa: E402

VIEWS = {"gru": "gru_L28", "hagen": "chi_hagen_interact_final", "ht": "chi_ht_final"}


def load_view(out: Path, experiment_id: str, split: str, n_days: int):
    name = {"validation": "val", "test": "test"}[split]
    runs = sorted((out / "results" / "chicago_research" / experiment_id).glob(
        f"*/predictions_{name}.parquet"))
    if not runs:
        raise FileNotFoundError(f"no predictions_{name}.parquet for {experiment_id}")
    df = pl.read_parquet(runs[-1]).sort("day", "area_id")
    return df["pred"].to_numpy().reshape(-1, 77), df["y"].to_numpy().reshape(-1, 77)


def knapsack_select(scores: np.ndarray, area: np.ndarray, budget: float,
                    unit: float = 0.05) -> np.ndarray:
    """Exact DP: maximize sum(scores) s.t. total area <= budget (per-day, [A] -> bool)."""
    a_units = np.maximum((area / unit).round().astype(int), 1)
    cap = int(np.floor(budget * a_units.sum()))
    n = len(scores)
    neg = -np.inf
    dp = np.full(cap + 1, neg)
    dp[0] = 0.0
    choice = np.zeros((n, cap + 1), bool)
    for i in range(n):
        w, v = a_units[i], scores[i]
        for c in range(cap, w - 1, -1):
            if dp[c - w] > neg and dp[c - w] + v > dp[c]:
                dp[c] = dp[c - w] + v
                choice[i, c] = True
    c = int(np.argmax(dp))
    sel = np.zeros(n, bool)
    for i in range(n - 1, -1, -1):
        if choice[i, c]:
            sel[i] = True
            c -= a_units[i]
    return sel


def day_hits_knapsack(pred, y, area, budget):
    hits, share = np.zeros(len(pred)), np.zeros(len(pred))
    for t in range(len(pred)):
        sel = knapsack_select(pred[t], area, budget)
        hits[t] = y[t][sel].sum()
        share[t] = area[sel].sum() / area.sum()
    return hits, share


def evaluate_selection(pred, y, area, budget, knapsack: bool):
    from .evaluation import day_hits

    if not knapsack:
        h, s = day_hits(pred, y, area, budget)
    else:
        h, s = day_hits_knapsack(pred, y, area, budget)
    valid = y.sum(1) > 0
    hit = float(h.sum() / max(y.sum(), 1))
    sel = float(s[valid].mean())
    return {"hit@5%": round(hit, 4), "selected_share@5%": round(sel, 4),
            "pai@5%": round(hit / sel if sel > 0 else float("nan"), 3)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-version", default="v1")
    p.add_argument("--out", default="data/chicago")
    args = p.parse_args()
    out = Path(args.out).resolve()
    ds = load_dataset(out, args.dataset_version)
    days = ds["days"]
    splits = days["split"].to_list()
    val_idx = np.array([i for i, s in enumerate(splits) if s == "validation"])
    test_idx = np.array([i for i, s in enumerate(splits) if s == "test"])
    y_test = ds["Y"].sum(axis=2)[test_idx]
    y_val = ds["Y"].sum(axis=2)[val_idx]
    km2 = ds["area_km2"]
    ewm_series = ewm_past(ds["X"][..., CRIME_COL].astype(np.float64), 30)
    ewm_val, ewm_test = ewm_series[val_idx], ewm_series[test_idx]

    views_val, views_test = {"ewm30": ewm_val}, {"ewm30": ewm_test}
    used = ["ewm30"]
    for name, exp in VIEWS.items():
        try:
            v_val, _ = load_view(out, exp, "validation", len(val_idx))
            v_test, _ = load_view(out, exp, "test", len(test_idx))
            views_val[name], views_test[name] = v_val, v_test
            used.append(name)
        except FileNotFoundError:
            pass
    print("views:", used)

    # Convex stacking: grid over the simplex, selected by VALIDATION PAI@5%.
    steps = np.arange(0, 1.01, 0.25)
    best, best_w = None, None
    grid = []
    for weights in itertools_simplex(len(used), steps):
        pred_val = sum(w * views_val[n] for w, n in zip(weights, used))
        m = evaluate_selection(pred_val, y_val, km2, 0.05, knapsack=False)
        grid.append((m["pai@5%"], weights))
        if best is None or m["pai@5%"] > best:
            best, best_w = m["pai@5%"], weights
    weights = dict(zip(used, best_w))
    ens_val = sum(w * views_val[n] for n, w in weights.items())
    ens_test = sum(w * views_test[n] for n, w in weights.items())

    result = {
        "views": used, "weights": {k: round(v, 3) for k, v in weights.items()},
        "validation_pai5": best,
        "standard_selection": {
            "multi_view_ensemble": evaluate_selection(ens_test, y_test, km2, 0.05, False)},
        "knapsack_selection": {
            "multi_view_ensemble": evaluate_selection(ens_test, y_test, km2, 0.05, True)},
    }
    # Selection-rule gap on the best single view (GRU) for reference
    gru_test = views_test.get("gru")
    if gru_test is not None:
        result["standard_selection"]["gru_L28"] = evaluate_selection(
            gru_test, y_test, km2, 0.05, False)
        result["knapsack_selection"]["gru_L28"] = evaluate_selection(
            gru_test, y_test, km2, 0.05, True)
    d = paired_delta(ens_test, gru_test, y_test, km2) if gru_test is not None else None
    if d:
        result["ensemble_vs_gru"] = d

    rdir = out / "reports" / "chicago_research"
    rdir.mkdir(parents=True, exist_ok=True)
    write = json.dumps(result, indent=2)
    (rdir / "stage_d_multiview.json").write_text(write + "\n")
    print(write)


def itertools_simplex(n, steps):
    """Convex weight tuples over the simplex (sum == 1)."""
    from itertools import product

    for w in product(steps, repeat=n):
        if abs(sum(w) - 1.0) < 1e-9:
            yield w


if __name__ == "__main__":
    main()
