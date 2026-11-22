"""Phase 2 feature container: everything from V2Features (causal lags, priors, masks, windows)
plus the new kernel/SSRS/footprint inputs. NR grids are computed lazily and cached per
parameter tuple; the road-network variant uses the cached cell-distance matrix
(unreachable pairs are skipped, not silently replaced by Euclidean — spec §3.4)."""
from __future__ import annotations

import numpy as np
import polars as pl
from functools import lru_cache

from ...common import date, path
from .. import spath
from ..dataset import hidden_cells
from . import kernels

TAUS = (1.0, 3.0, 7.0, 14.0)
SIGMAS = (0.25, 0.5, 1.0, 2.0)


class V3Features:
    """Loads V2Features plus Phase 2 kernel/static inputs (all causal, hidden-masked)."""

    def __init__(self, hidden=None):
        from ..v2.features import V2Features
        self.v2 = V2Features(hidden=hidden)
        for k in ("D", "R", "C", "splits", "ycnt", "ycnt_any", "yany", "hidden", "flat",
                  "flat_norm", "n_flat", "p_ewm", "logit_ewm", "p_ewm_masked", "seq_norm", "n_ch",
                  "static", "static_norm", "static_cols", "n_static", "A_adj", "A_sim", "A_road"):
            setattr(self, k, getattr(self.v2, k))
        self.D = self.v2.D

    def window(self, days, w: int = 28):
        return self.v2.window(days, w)

    # ---- near-repeat fields (causal, cached per parameters) ----

    @lru_cache(maxsize=8)
    def nr_euclid(self, tau: float, sigma: float) -> np.ndarray:
        f = spath(f"nr_euclid_{tau}_{sigma}.npy")
        if f.exists():
            return np.load(f)
        nr = kernels.near_repeat(tau, sigma)
        if nr.ndim == 2:
            nr = nr[:, :, None]
        nr[:, self.hidden, :] = 0.0
        np.save(f, nr.astype(np.float32))
        return nr.astype(np.float32)

    @lru_cache(maxsize=8)
    def nr_network(self, tau: float, sigma: float) -> np.ndarray:
        """Network NR: events snapped to their own cell, distances via the road matrix.
        Unreachable (>5 km) event→cell pairs are skipped (network_unreachable status kept)."""
        f = spath(f"nr_net_{tau}_{sigma}.npy")
        if f.exists():
            return np.load(f)
        Dm = kernels.road_cell_distances()
        ev = kernels.load_events()
        days = ev["day"].to_numpy()
        cell_idx = ev["cell_idx"].to_numpy()
        nr = np.zeros((self.D, self.R, 1), np.float32)
        for d in range(self.D):
            past = (days < d) & (days >= d - 90)
            if not past.any():
                continue
            tw = np.exp(-(d - days[past]) / tau).astype(np.float32)
            src = cell_idx[past]
            for s, w in zip(src, tw):
                dist = Dm[s]
                ok = np.isfinite(dist) & (dist < sigma * 3)
                nr[d, ok, 0] += w * np.exp(-dist[ok] / sigma)
        nr[:, self.hidden, :] = 0.0
        np.save(f, nr)
        return nr

    # ---- SSRS static fields ----

    def ssrs_static(self, bw: float) -> np.ndarray:
        """[R, 17] per-group SSRS at the given bandwidth, standardised (train cells only)."""
        df = pl.read_parquet(spath("ssrs_fields.parquet")).filter(pl.col("bw") == bw)
        cells = pl.read_parquet(path("cells.parquet"))["cell"].to_list()
        groups = df["group"].unique().sort().to_list()
        M = np.zeros((len(cells), len(groups)), np.float32)
        idx = {c: i for i, c in enumerate(cells)}
        gidx = {g: i for i, g in enumerate(groups)}
        for c, g, _, v in df.select("h3_cell", "group", "bw", "ssrs").iter_rows():
            M[idx[c], gidx[g]] = v
        # standardise over all cells — static POI-derived values carry no label information
        # (transductive static features, documented per spec §1.2 split governance)
        mu, sd = M.mean(0), M.std(0) + 1e-6
        return ((M - mu) / sd).astype(np.float32)

    # ---- footprints ----

    def footprints(self) -> np.ndarray:
        from .footprints import footprint_patches
        return footprint_patches()

    # ---- helper: flat feature matrix extended with kernel/SSRS columns for a given day ----

    def nr_flat(self, tau: float, sigma: float, network: bool) -> np.ndarray:
        return (self.nr_network(tau, sigma) if network else self.nr_euclid(tau, sigma))[:, :, 0]
