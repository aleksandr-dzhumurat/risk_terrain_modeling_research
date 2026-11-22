"""Step 8.2: tensors for the ST-GNN. One sample = one snapshot of the whole graph at forecast slot t.

  x_hist  [hist, N, 1+Fc]   log1p(count) per past slot + that slot's calendar (broadcast over nodes)
  ctx     [N, Fs+Fx]        static OSM features ⊕ long-memory history features at t (standardised)
  y       [N, H]            0/1 targets for slots t .. t+H-1
  slot_type                 slot_of_day*7 + dow of slot t
Everything is computed from Y[:t] only.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch

from ..common import path, slots_per_day
from ..features import Panel

CTX_DYN = ["rate_all", "ewm_30d", "ewm_7d", "cnt_90d", "nbr_cnt_30d", "since_last", "since_last_k1"]


class GraphData:
    def __init__(self, panel: Panel, train_range: tuple[int, int], hist: int, horizon: int):
        self.hist, self.H = hist, horizon
        self.y_in = torch.from_numpy(np.log1p(panel.y))                                  # [T, N]
        self.ybin = torch.from_numpy(panel.ybin.astype(np.float32))                      # [T, N]
        cal = panel.cal
        sod = cal["slot_of_day"].to_numpy()
        dow = cal["dow"].to_numpy()
        spd = slots_per_day()
        self.cal = torch.from_numpy(np.column_stack([
            np.eye(spd, dtype=np.float32)[sod],
            np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
            cal["is_holiday"].to_numpy(), cal["is_payday"].to_numpy(),
        ]).astype(np.float32))                                                            # [T, Fc]
        self.slot_type = torch.from_numpy((sod * 7 + dow).astype(np.int64))              # [T]
        self.n_slot_types = spd * 7

        a, b = train_range
        st = panel.static
        st = (st - st[:, :].mean(0)) / (st.std(0) + 1e-6)
        self.static = torch.from_numpy(st.astype(np.float32))                            # [N, Fs]
        ctx = np.stack([np.log1p(panel.dyn[f]) for f in CTX_DYN], -1)                    # [T, N, Fx]
        mu, sd = ctx[a:b].mean((0, 1)), ctx[a:b].std((0, 1)) + 1e-6                      # train stats only
        self.ctx_dyn = torch.from_numpy(((ctx - mu) / sd).astype(np.float32))

        adj = sp.load_npz(path("A_adj.npz")).tocoo()
        road = sp.load_npz(path("A_road.npz")).tocsr()
        w_road = np.asarray(road[adj.row, adj.col]).ravel()
        w = 1.0 + np.log1p(w_road) / np.log1p(w_road.max())          # plan §5: adj + normalised road
        self.edge_index = torch.from_numpy(np.vstack([adj.row, adj.col]).astype(np.int64))
        self.edge_weight = torch.from_numpy(w.astype(np.float32))
        self.N = st.shape[0]

    @property
    def f_dyn(self) -> int:
        return 1 + self.cal.shape[1]

    @property
    def f_ctx(self) -> int:
        return self.static.shape[1] + self.ctx_dyn.shape[2]

    def sample(self, t: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = slice(t - self.hist, t)
        x = torch.cat([self.y_in[s].unsqueeze(-1),
                       self.cal[s].unsqueeze(1).expand(-1, self.N, -1)], -1)            # [hist, N, Fd]
        ctx = torch.cat([self.static, self.ctx_dyn[t]], -1)
        y = self.ybin[t:t + self.H].T                                                    # [N, H] (may be < H at end)
        return x, ctx, y, self.slot_type[t]

    def batch(self, ts: list[int]):
        """Stack B snapshots as one disjoint graph of B*N nodes."""
        xs, cs, ys, st = zip(*(self.sample(t) for t in ts))
        B, E = len(ts), self.edge_index.shape[1]
        off = (torch.arange(B) * self.N).repeat_interleave(E)
        ei = self.edge_index.repeat(1, B) + off
        return (torch.cat(xs, 1), torch.cat(cs, 0), torch.cat(ys, 0),
                torch.stack(st).repeat_interleave(self.N), ei, self.edge_weight.repeat(B))
