"""Causal per-day features for ST-SHN v2 (spec §P1–P2).

Everything for target day D is computed from days < D only. Hidden-history cells (the §7.4
holdout protocol: 20% of res-6 parents by cfg seed) have their OWN-event features masked
(zeros + mask), p_ewm is NaN (never computed from hidden events), availability = 0.

The residual prior `p_ewm` is the causal binary any-crime EWM (half-life 30): an
exponentially weighted positive-day frequency, day t uses days < t. The legacy count-based
`ewm_30` baseline (baselines_day.py) is a different object; both are reported separately.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from ...common import cfg, day_splits, path
from ..dataset import hidden_cells, normalize
from .. import spath

EPS = 1e-4


def _ewm_binary(y: np.ndarray, halflife: float, p0: float) -> np.ndarray:
    """p[t] = a·p[t-1] + (1-a)·y[t-1] — strictly causal rate estimate. y: [D, R] float 0/1."""
    a = np.float32(0.5 ** (1 / halflife))
    p = np.empty_like(y)
    p[0] = p0
    for t in range(1, y.shape[0]):
        p[t] = a * p[t - 1] + (1 - a) * y[t - 1]
    return p


class V2Features:
    """Precomputed causal feature tensors on the res-8 grid."""

    def __init__(self, hidden: np.ndarray | None = None):
        X = np.load(spath("X_counts.npy"))                       # [D, R, C] uint16
        self.D, self.R, self.C = X.shape
        self.splits = day_splits()
        self.ycnt = X.astype(np.float32)
        self.ycnt_any = X.sum(2).astype(np.float32)
        self.yany = (X.sum(2) > 0)
        # [R] bool; default = legacy §7.4 protocol; geo-folds override (Phase 2 §1.2)
        self.hidden = hidden_cells() if hidden is None else hidden

        # ---- causal prior: binary EWM-30, hidden cells masked to NaN ----
        tra, trb = self.splits["train"]
        p0 = float(self.yany[tra:trb].mean())                    # train-only constant (like norm stats)
        p = _ewm_binary(self.yany.astype(np.float32), 30.0, p0)
        p = np.clip(p, EPS, 1 - EPS)
        self.p_ewm = p                                            # [D, R], NaN on hidden below
        self.logit_ewm = np.log(p / (1 - p)).astype(np.float32)
        p_h = p.copy()
        p_h[:, self.hidden] = np.nan                             # hidden history: prior unavailable
        self.p_ewm_masked = p_h

        # ---- own-cell history features, masked for hidden cells ----
        cs_any = np.vstack([np.zeros((1, self.R), np.float32), np.cumsum(self.ycnt_any, 0, dtype=np.float32)])
        t = np.arange(self.D)
        def lag(w):                                              # counts in [d-w, d)
            return (cs_any[t] - cs_any[np.maximum(0, t - w)])[:, :]      # [D, R]
        a = np.float32(0.5 ** (1 / 30))
        ewm_cnt = np.zeros((self.D, self.R), np.float32)
        for d in range(1, self.D):
            ewm_cnt[d] = a * ewm_cnt[d - 1] + self.ycnt_any[d - 1]        # causal count-EWM
        pos28 = np.zeros((self.D, self.R), np.float32)
        cs_pos = np.vstack([np.zeros((1, self.R), np.float32), np.cumsum(self.yany, 0, dtype=np.float32)])
        pos28 = cs_pos[t] - cs_pos[np.maximum(0, t - 28)]

        feats = [lag(1), lag(7), lag(28), ewm_cnt, pos28,
                 np.log1p(lag(90)), (t >= 90).astype(np.float32)[:, None].repeat(self.R, 1)]  # lag90 + sufficiency mask
        cs_ch = np.vstack([np.zeros((1, self.R, self.C), np.float32), np.cumsum(self.ycnt, 0, dtype=np.float32)])
        for c in range(self.C):                                  # per-channel 7-day counts
            feats.append((cs_ch[t] - cs_ch[np.maximum(0, t - 7)])[:, :, c])
        cal = pl.read_parquet(spath("days.parquet"))
        dow = np.eye(7, dtype=np.float32)[cal["dow"].to_numpy()]
        hol = cal["is_holiday"].to_numpy().astype(np.float32)[:, None, None]
        pay = cal["is_payday"].to_numpy().astype(np.float32)[:, None, None]
        feats += [np.broadcast_to(dow[:, None, :], (self.D, self.R, 7)),
                  np.broadcast_to(hol, (self.D, self.R, 1)),
                  np.broadcast_to(pay, (self.D, self.R, 1))]
        avail = np.minimum(t, self.D)[:, None].repeat(self.R, 1).astype(np.float32) / self.D
        feats.append(avail)                                      # observable-history availability
        feats.append(np.broadcast_to(self.hidden[None, :, None].astype(np.float32),
                                     (self.D, self.R, 1)))
        F = np.concatenate([f[:, :, None] if f.ndim == 2 else f for f in feats], 2)  # [D, R, F]

        hid = self.hidden[None, :, None]
        own = slice(0, 10 + self.C)                              # own-history columns (incl. lag90 mask)
        F = F.copy()
        F[:, :, own] = np.where(hid, 0.0, F[:, :, own])           # mask hidden own-history
        self.flat = F.astype(np.float32)                         # [D, R, F_flat]
        self.n_flat = F.shape[2]

        # normalise flat features per column over train days (hidden own-history already zeroed)
        mu = np.nanmean(F[tra:trb], (0, 1))
        sd = np.nanstd(F[tra:trb], (0, 1)) + 1e-6
        self.flat_norm = ((F - mu) / sd).astype(np.float32)

        # ---- static urban views (83 enriched features) ----
        st = pl.read_parquet(path("static_features.parquet")).drop("cell")
        self.static = st.to_numpy().astype(np.float32)
        self.static_cols = st.columns
        mu, sd = self.static.mean(0), self.static.std(0) + 1e-6
        self.static_norm = (self.static - mu) / sd
        poi = np.array([c.startswith("poi_") for c in self.static_cols])
        self.view_poi = self.static_norm[:, poi]                 # SSL view 1 / c1
        self.view_urban = self.static_norm[:, ~poi]              # building/road/landuse/water/centrality / c2
        self.n_static = self.static.shape[1]

        # ---- sequence window: normalised per-channel counts [D, R, C+1] ----
        seq = np.concatenate([X.astype(np.float32), self.ycnt_any[..., None]], -1)  # 5 crimes + any
        self.seq_norm = normalize(seq, trb)                      # train-only stats, [D, R, C+1]
        self.seq_norm[:, self.hidden, :] = 0.0                    # hidden history: no own sequence
        self.n_ch = self.C + 1

        # legacy graph matrices
        import scipy.sparse as sp
        self.A_adj = sp.load_npz(path("A_adj.npz"))
        self.A_sim = sp.load_npz(path("A_sim.npz"))
        try:
            self.A_road = sp.load_npz(path("A_road.npz"))
        except FileNotFoundError:
            self.A_road = None

    def window(self, days: np.ndarray, w: int = 28) -> np.ndarray:
        """Normalised count windows [B, T, R, C+1] for target days (strictly past)."""
        days = np.asarray(days)
        idx = days[:, None] - np.arange(1, w + 1)[None, :]        # [B, T] days < d
        return self.seq_norm[np.clip(idx, 0, None)]               # [B, T, R, C+1]

    def ewm_score_counts(self) -> np.ndarray:
        """Legacy-style causal count-EWM-30 score [D, R] (masked on hidden) — for b3 init and checks."""
        a = np.float32(0.5 ** (1 / 30))
        out = np.zeros((self.D, self.R), np.float32)
        for d in range(1, self.D):
            out[d] = a * out[d - 1] + self.ycnt_any[d - 1]
        out[:, self.hidden] = 0.0
        return out
