"""Chicago's territorial area-budget metrics (not Lima's fixed cell fraction)."""

import numpy as np


def budget_select(scores: np.ndarray, area_km2: np.ndarray, budget: float) -> np.ndarray:
    """Select by score until cumulative area reaches the budget, keeping the crossing cell."""
    order = np.lexsort((np.arange(len(scores)), -np.nan_to_num(scores, nan=-np.inf)))
    share = area_km2[order] / area_km2.sum()
    k = min(int(np.searchsorted(np.cumsum(share), budget) + 1), len(scores))
    sel = np.zeros(len(scores), dtype=bool)
    sel[order[:k]] = True
    return sel


def day_hits(pred: np.ndarray, y: np.ndarray, area_km2: np.ndarray, budget: float):
    """Per-day (hits, selected area share) over [T, A] matrices."""
    T = pred.shape[0]
    hits, share = np.zeros(T), np.zeros(T)
    for t in range(T):
        if y[t].sum() <= 0:
            continue
        sel = budget_select(pred[t], area_km2, budget)
        hits[t] = y[t][sel].sum()
        share[t] = area_km2[sel].sum() / area_km2.sum()
    return hits, share


def evaluate(pred: np.ndarray, y: np.ndarray, area_km2: np.ndarray) -> dict:
    """Territorial metrics; pred/y are [T, A] matrices for identical days and areas."""
    if pred.shape != y.shape or pred.shape[1] != len(area_km2):
        raise ValueError("pred/y/area shapes differ")
    mu = np.clip(np.asarray(pred, float), 1e-9, None)
    yy = np.asarray(y, float)
    log_ratio = np.log(np.maximum(yy, 1e-12) / mu)
    dev = 2 * np.sum(np.where(yy > 0, yy * log_ratio - (yy - mu), mu))
    out = {"mae": float(np.abs(yy - mu).mean()), "poisson_deviance": float(dev / yy.size)}
    for k in (.01, .05, .10):
        hits, share = day_hits(mu, yy, area_km2, k)
        valid = yy.sum(1) > 0
        if not valid.any():
            continue
        hit = float(hits.sum() / max(yy.sum(), 1))
        sel = float(share[valid].mean())
        out[f"hit@{int(100*k)}%"] = round(hit, 4)
        out[f"pai@{int(100*k)}%"] = round(hit / sel if sel > 0 else float("nan"), 3)
        out[f"selected_share@{int(100*k)}%"] = round(sel, 4)
    return out


def paired_delta(pred: np.ndarray, ref: np.ndarray, y: np.ndarray, area_km2: np.ndarray,
                 budget: float = .05, resamples: int = 10_000, seed: int = 0) -> dict:
    """Paired day bootstrap of the PAI difference (chicago_graph.paired_ci convention)."""
    h, s = day_hits(pred, y, area_km2, budget)
    hr, sr = day_hits(ref, y, area_km2, budget)
    valid = y.sum(1) > 0
    h, s, hr, sr, total = h[valid], s[valid], hr[valid], sr[valid], y.sum(1)[valid]
    rng = np.random.default_rng(seed)
    diffs = []
    for lo in range(0, resamples, 250):
        idx = rng.integers(0, len(total), (min(250, resamples - lo), len(total)))
        denom = np.maximum(total[idx].sum(1), 1)
        diffs.extend((h[idx].sum(1) / denom / np.maximum(s[idx].mean(1), 1e-9) -
                      hr[idx].sum(1) / denom / np.maximum(sr[idx].mean(1), 1e-9)).tolist())
    delta = evaluate(pred, y, area_km2).get(f"pai@{int(100*budget)}%") - \
        evaluate(ref, y, area_km2).get(f"pai@{int(100*budget)}%")
    return {"delta": float(delta), "ci95": np.percentile(diffs, [2.5, 97.5]).tolist()}
