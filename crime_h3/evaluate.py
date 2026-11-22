"""Step 9: metrics for slot × cell probability maps. p, y are [T, N] over one split."""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, roc_auc_score

KS = (0.01, 0.05, 0.10)


def top_idx(p: np.ndarray, k: float) -> np.ndarray:
    """Top-k% cell indices per row, ties broken deterministically by cell index (ST-SHN plan §7.1)."""
    n_top = max(1, int(round(k * p.shape[1])))
    return np.argsort(-p, axis=1, kind="stable")[:, :n_top]


def hit_rate_pai(p: np.ndarray, y: np.ndarray, k: float) -> tuple[float, float]:
    """Share of events (counts, so multi-event cells weigh more) in the top-k% cells of each slot, and PAI.
    All cells have equal area (H3), so PAI = hit rate / k. Averaged over slots, weighted by events."""
    hits = np.take_along_axis(y, top_idx(p, k), axis=1).sum()
    hr = float(hits / max(y.sum(), 1))
    return hr, hr / k


def top_stability(p: np.ndarray, k: float = 0.05) -> float:
    """Mean Jaccard of the top-k% cell sets between consecutive slots (too jumpy maps are unusable)."""
    tops = [set(r) for r in top_idx(p, k)]
    return float(np.mean([len(a & b) / len(a | b) for a, b in zip(tops, tops[1:])]))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error with quantile bins (positives are rare, equal-width bins would be empty)."""
    p, y = p.ravel(), y.ravel()
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    cnt = np.bincount(b, minlength=len(edges) - 1)
    conf = np.bincount(b, p, minlength=len(edges) - 1)
    acc = np.bincount(b, y, minlength=len(edges) - 1)
    m = cnt > 0
    return float(np.sum(np.abs(conf[m] - acc[m])) / len(p))


def metrics(p: np.ndarray, y_counts: np.ndarray, calibrated: bool = True) -> dict[str, float]:
    yb = (y_counts > 0).astype(np.float32)
    out: dict[str, float] = {}
    for k in KS:
        hr, pai = hit_rate_pai(p, y_counts, k)
        out[f"hit@{int(k * 100)}%"] = hr
        out[f"PAI@{int(k * 100)}%"] = pai
    out["PR-AUC"] = float(average_precision_score(yb.ravel(), p.ravel()))
    out["ROC-AUC"] = float(roc_auc_score(yb.ravel(), p.ravel()))
    if calibrated:                     # scores that are not probabilities (KDE) get no Brier/ECE
        out["Brier"] = float(np.mean((p - yb) ** 2))
        out["ECE"] = ece(p, yb)
    out["top5%_stability"] = top_stability(p)
    return out


def reliability_table(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict]:
    p, y = p.ravel(), (y.ravel() > 0)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    return [{"bin": int(i), "p_mean": float(p[b == i].mean()), "y_rate": float(y[b == i].mean()),
             "n": int((b == i).sum())} for i in range(len(edges) - 1) if (b == i).any()]


def calibrate(p_val: np.ndarray, y_val: np.ndarray, p_test: np.ndarray) -> np.ndarray:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_val.ravel(), (y_val > 0).ravel())
    # tiny raw-score term keeps the within-bin ranking (isotonic plateaus would create ties in top-k)
    return (iso.predict(p_test.ravel()).reshape(p_test.shape) + 1e-6 * p_test).astype(np.float32)


# ---------- paired block bootstrap over days (ST-SHN plan §7.1) ----------

def _day_hits_events(p: np.ndarray, y: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-day (hits in top-k%, event count) — PAI over any subset of days = sum(hits)/sum(events)/k."""
    return np.take_along_axis(y, top_idx(p, k), axis=1).sum(1), y.sum(1)


def pai_ci(p: np.ndarray, y: np.ndarray, k: float = 0.05, n_boot: int = 10000, seed: int = 0) -> dict:
    """95% CI of PAI@k by block bootstrap over days (days resampled with replacement)."""
    hits, ev = _day_hits_events(p, y, k)
    if ev.sum() == 0:
        return {"PAI": 0.0, "lo": 0.0, "hi": 0.0}
    idx = np.random.default_rng(seed).integers(0, len(hits), (n_boot, len(hits)))
    pai = hits[idx].sum(1) / np.maximum(ev[idx].sum(1), 1) / k
    return {"PAI": float(hits.sum() / ev.sum() / k), "lo": float(np.quantile(pai, 0.025)),
            "hi": float(np.quantile(pai, 0.975))}


def paired_pai_diff(p_a: np.ndarray, p_b: np.ndarray, y: np.ndarray, k: float = 0.05,
                    n_boot: int = 10000, seed: int = 0) -> dict:
    """Paired difference PAI@k(a) − PAI@k(b) with a 95% CI from block bootstrap over days (plan §7.1).
    The same resampled days go into both models, so the comparison is paired."""
    ha, ev = _day_hits_events(p_a, y, k)
    hb, _ = _day_hits_events(p_b, y, k)
    idx = np.random.default_rng(seed).integers(0, len(ha), (n_boot, len(ha)))
    ea = ev[idx].sum(1)
    d = (ha[idx].sum(1) / np.maximum(ea, 1) - hb[idx].sum(1) / np.maximum(ea, 1)) / k
    return {"diff": float((ha.sum() - hb.sum()) / max(ev.sum(), 1) / k),
            "lo": float(np.quantile(d, 0.025)), "hi": float(np.quantile(d, 0.975))}
