"""Windowed training inputs for research models (§6.2).

For a forecast day t the model sees only the window [t-L, t) of raw daily
series plus the calendar of t (known in advance) and static area features.
The first L days of the timeline are warmup (a full window does not fit):
they never appear as targets, identically for every model at the same L.
Past history may cross split boundaries; future labels never enter any input.

Normalization is train-only: statistics are computed on train target days
over seen areas, after hidden-area histories (spatial-holdout protocol) have
been removed. Unobserved mobility cells become 0 + missing flag, never zeros
claimed as demand.
"""
from __future__ import annotations

import numpy as np

from ..common import CALENDAR_NAMES, DYNAMIC_FEATURES

CRIME_COL = DYNAMIC_FEATURES.index("crime_total")


def ewm_past(x: np.ndarray, half_life: int) -> np.ndarray:
    """EWM over strictly past days, replicating chicago.causal_feats exactly."""
    a = 0.5 ** (1.0 / half_life)
    d = x.shape[0]
    e = np.full_like(x, np.nan, dtype=np.float64)
    for t in range(1, d):
        prev = np.where(np.isnan(e[t - 1]), x[t - 1], a * e[t - 1] + (1 - a) * x[t - 1])
        e[t] = np.where(np.isnan(x[t - 1]), e[t - 1], prev)
    return e


class WindowData:
    """Pre-normalized tensors; day_inputs(t) builds the model input for target day t."""

    def __init__(self, X, ride_observed, static, cal, y_total, split_labels,
                 window: int, hidden_areas=(), area_km2=None, y_categories=None):
        if window < 1:
            raise ValueError("window must be positive")
        self.L, self.hidden = window, sorted(hidden_areas)
        self.area_km2 = area_km2
        self.y_cat = None if y_categories is None else np.asarray(y_categories, np.float64)
        self.n_categories = 0 if self.y_cat is None else self.y_cat.shape[2]
        D = X.shape[0]
        self.days = D
        self.warmup = window
        X = X.astype(np.float64).copy()
        X[:, self.hidden, CRIME_COL] = np.nan  # entire hidden-area crime history removed
        seen = np.ones(X.shape[1], bool)
        seen[list(self.hidden)] = False
        self.seen = seen
        if self.y_cat is not None:
            # Train-only per-channel standardization of log-counts, seen areas only.
            z = np.log1p(self.y_cat)
            train_t = np.array([t for t in range(self.warmup, len(z))
                                if split_labels[t] == "train"])
            fit = z[train_t][:, seen]
            self.cat_mean = fit.mean(axis=(0, 1))
            self.cat_std = np.maximum(fit.std(axis=(0, 1)), 1e-6)
            self.cat_norm = np.clip((z - self.cat_mean) / self.cat_std, -20, 20).astype(np.float32)
            # Match the total-history mask; zero in normalized space means neutral.
            # Keep y_cat intact for evaluation on the hidden target areas.
            self.cat_norm[:, self.hidden] = 0.0
        # Train-only normalization statistics, seen areas only, target days only.
        train_t = np.array([t for t in range(self.warmup, D) if split_labels[t] == "train"])
        fit = X[train_t][:, seen].reshape(-1, X.shape[-1])
        finite = np.isfinite(fit)
        self.mean = np.where(finite, fit, 0).sum(0) / np.maximum(finite.sum(0), 1)
        var = np.where(finite, (fit - self.mean) ** 2, 0).sum(0) / np.maximum(finite.sum(0), 1)
        self.std = np.maximum(np.sqrt(var), 1e-6)
        missing = np.zeros_like(X, bool)
        missing[:, :, CRIME_COL] = ~np.isfinite(X[:, :, CRIME_COL])
        if X.shape[-1] > CRIME_COL + 1:
            missing[:, :, CRIME_COL + 1:] = (~np.isfinite(X[:, :, CRIME_COL + 1:])
                                              | ~ride_observed.astype(bool))
        z = (X - self.mean) / self.std
        z = np.where(missing, 0.0, np.clip(np.where(np.isfinite(z), z, 0.0), -20, 20))
        self.dyn = np.concatenate([z, missing.astype(np.float32)], axis=-1).astype(np.float32)
        static = static.astype(np.float64).copy()
        sm, ss = static[seen].mean(0), np.maximum(static[seen].std(0), 1e-6)
        self.static = (((static - sm) / ss)).astype(np.float32)
        self.static_mean, self.static_std = sm, ss
        self.cal = cal.astype(np.float32)
        self.y = y_total.astype(np.float64)
        self.split = np.array(split_labels)
        self.n_dynamic = self.dyn.shape[-1]
        self.n_static = self.static.shape[-1]
        self.n_cal = self.cal.shape[-1]

    def target_days(self, split: str) -> np.ndarray:
        """Forecast days usable as targets for `split` (warmup excluded uniformly)."""
        return np.array([t for t in range(self.warmup, self.days)
                         if self.split[t] == split], dtype=int)

    def day_inputs(self, t: int) -> dict:
        if t < self.warmup:
            raise ValueError(f"day {t} is inside the {self.warmup}-day warmup")
        return {"dyn": self.dyn[t - self.L:t], "static": self.static,
                "cal": np.broadcast_to(self.cal[t], (self.static.shape[0], self.n_cal))}

    def batch(self, day_indices: np.ndarray) -> dict:
        dyn = np.stack([self.dyn[t - self.L:t] for t in day_indices])  # [B, L, A, F]
        cal = self.cal[day_indices]                                    # [B, C]
        return {"dyn": dyn, "static": self.static, "cal": cal}

    def targets(self, day_indices: np.ndarray) -> np.ndarray:
        return self.y[day_indices]                                    # [B, A]

    def targets_cat(self, day_indices: np.ndarray) -> np.ndarray:
        if self.y_cat is None:
            raise ValueError("WindowData built without category targets")
        return self.y_cat[day_indices]                                 # [B, A, C]

    def batch_cat(self, day_indices: np.ndarray) -> np.ndarray:
        """Normalized per-category log-count windows [B, L, A, C]; strictly [t-L, t)."""
        if self.y_cat is None:
            raise ValueError("WindowData built without category targets")
        return np.stack([self.cat_norm[t - self.L:t] for t in day_indices])
