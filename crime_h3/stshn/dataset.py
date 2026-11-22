"""ST-SHN windows: normalisation from train stats only, long-term-rate offset, hidden-history mask.

Plan §3.4 (splits), §3.5 (input lag), §5.3 (offset), §7.4 (hidden history: 20% of res-6 parents by
cfg seed; inputs of those cells are zeroed AFTER normalisation and their offset zeroed too — otherwise
the historical rate would leak through the offset — and the loss ignores them; on test the forecast is
evaluated on those cells only).
"""
from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp
import torch

from ..common import cfg, day_splits, load_cells, path
from . import spath
from .model import edge_index_from, norm_edges


def hidden_cells() -> np.ndarray:
    """Boolean [R]: cells whose res-6 parent is held out (plan §7.4; same cfg seed as baselines)."""
    cells = load_cells()
    parents = cells["parent"].unique().sort().to_numpy()
    rng = np.random.default_rng(cfg()["seed"])
    held = rng.choice(parents, int(round(cfg()["stshn_holdout_frac"] * len(parents))), replace=False)
    return cells["parent"].is_in(held).to_numpy()


def normalize(x: np.ndarray, trb: int) -> np.ndarray:
    """Per-channel z-normalisation; stats from days [0, trb) only (before val, plan §2)."""
    mu, sd = x[:trb].mean((0, 1)), x[:trb].std((0, 1)) + 1e-6
    return ((x.astype(np.float32) - mu) / sd).astype(np.float32)


def make_offset(ybin: np.ndarray, yany: np.ndarray, p0: np.ndarray, lag: int, window: int,
                alpha: float) -> np.ndarray:
    """log-odds of the long-term rate per cell × (channel + any) for every target day (plan §5.3).
    Uses days [0, d − lag − window) only — strictly before the input window. p0: train rates [C+1]."""
    R, C = ybin.shape[1], ybin.shape[2]
    cum = np.vstack([np.zeros((1, R, C), np.float32), np.cumsum(ybin, 0, dtype=np.float32)])        # [D+1, R, C]
    cum_any = np.vstack([np.zeros((1, R), np.float32), np.cumsum(yany, 0, dtype=np.float32)])       # [D+1, R]
    ws = np.clip(np.arange(ybin.shape[0]) - lag - window, 0, None)                                 # window starts
    rate = (cum[ws] + alpha * p0[:-1]) / (ws[:, None, None] + alpha)
    rate_any = (cum_any[ws] + alpha * p0[-1]) / (ws[:, None] + alpha)
    rate = np.clip(np.concatenate([rate, rate_any[..., None]], -1), 1e-4, 1 - 1e-4)
    return np.log(rate / (1 - rate)).astype(np.float32)                                             # [D, R, C+1]


class TensorData:
    """Day-level tensor + everything derived from it. No statistic ever sees val/test targets."""

    def __init__(self, single_channel: bool = False, lag: int | None = None, window: int | None = None):
        c = cfg()
        self.window = int(c["stshn_window_days"] if window is None else window)
        self.lag = int(c["stshn_input_lag_days"] if lag is None else lag)
        x = np.load(spath("X_counts.npy"))
        if single_channel:                                     # A9: all events in one channel
            x = x.sum(2, keepdims=True)
        self.x = x                                              # counts [D, R, C] uint16
        self.D, self.R, self.C = x.shape
        self.splits = day_splits()

        tra, trb = self.splits["train"]
        self.xn = normalize(x, trb)                            # days before val only (plan §2)

        self.ybin = (x > 0).astype(np.float32)                  # [D, R, C]
        self.yany = (x.sum(2) > 0).astype(np.float32)           # [D, R]
        self.ycnt = x.astype(np.float32)                        # event counts per channel (PAI weights)
        self.ycnt_any = x.sum(2).astype(np.float32)

        # offset (§5.3): rate over days [0, window_start), α-smoothed with the train rate p0
        p0 = np.concatenate([self.ybin[tra:trb].mean((0, 1)), [self.yany[tra:trb].mean()]])   # [C+1]
        self.offset = make_offset(self.ybin, self.yany, p0, self.lag, self.window,
                                  float(c["stshn_offset_alpha"]))

        st = pl.read_parquet(path("static_features.parquet")).drop("cell").to_numpy().astype(np.float32)
        self.static = torch.from_numpy(((st - st.mean(0)) / (st.std(0) + 1e-6)).astype(np.float32))
        self.n_static = self.static.shape[1]

        adj = sp.load_npz(path("A_adj.npz"))
        self.ei, self.w = norm_edges(edge_index_from(adj), self.R, self_loops=True)
        sim = sp.load_npz(path("A_sim.npz"))
        self.ei_sim, self.w_sim = norm_edges(edge_index_from(sim), self.R, self_loops=False)

    def pos_weights(self, cap: float, visible: np.ndarray | None = None) -> np.ndarray:
        """BCE pos_weight per output (C channels + any), from train targets only. [C+1]"""
        tra, trb = self.splits["train"]
        sel = slice(None) if visible is None else visible
        p = np.concatenate([self.ybin[tra:trb][:, sel].mean((0, 1)), [self.yany[tra:trb][:, sel].mean()]])
        return np.clip((1 - p) / np.maximum(p, 1e-9), 0, cap).astype(np.float32)

    def target(self, d: int) -> np.ndarray:
        """[R, C+1] binary target for day d."""
        return np.concatenate([self.ybin[d], self.yany[d:d + 1].T], axis=1)

    def sample(self, d: int, hidden: np.ndarray | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """(x [T, R, C] normalised, y [R, C+1], offset [R, C+1]) for target day d."""
        s = d - self.lag - self.window
        x = self.xn[s:d - self.lag].copy()
        off = self.offset[d].copy()
        if hidden is not None:                                  # hidden history: no input, no offset
            x[:, hidden, :] = 0.0
            off[hidden] = 0.0
        return (torch.from_numpy(x), torch.from_numpy(self.target(d)), torch.from_numpy(off))

    def batch(self, days: list[int], hidden: np.ndarray | None = None):
        """Stacked [B, T, R, C] / [B, R, C+1] / [B, R, C+1] tensors on CPU."""
        xs, ys, os = zip(*(self.sample(d, hidden) for d in days))
        return torch.stack(xs), torch.stack(ys), torch.stack(os)
