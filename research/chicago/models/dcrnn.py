"""`chi_dcrnn` (§6.3, paper #8): diffusion-convolutional RNN over fixed supports.

Author code (references/DCRNN): DCGRU with dual random-walk supports and the
Chebyshev-style x_k = 2Px_{k-1} - x_{k-2} recursion; gate biases start at 1.0.
Adaptation: one-step-ahead forecast (no scheduled-sampling decoder); the
encoder consumes the same [t-L, t) window, calendar and static features as the
matched GRU/TCN baselines, and the shared head emits the next-day count.
Direction (forward vs dual) is controlled by the support list, so the
identical backbone covers the DCGRU-vs-GRU, adjacency-vs-OD and direction
ablations; the plain-GRU comparator is the trained `gru` baseline.
"""
from __future__ import annotations

import torch
from torch import nn

from .common import predict_days
from .graphs import DCGRUCell
from .gru import make_head


class DCRNN(nn.Module):
    name = "dcrnn"
    uses_graph = True

    def __init__(self, n_dynamic: int, n_static: int, n_cal: int, hidden: int = 32,
                 max_diffusion: int = 2, n_supports: int = 1):
        super().__init__()
        self.cell = DCGRUCell(n_dynamic, hidden, n_supports, max_diffusion)
        self.head = make_head(hidden, n_static, n_cal)
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn, static, cal, graphs=None):
        b, l, a, _ = dyn.shape
        supports = graphs["supports"]
        h = dyn.new_zeros(b, a, self.cell.hidden)
        for t in range(l):
            h = self.cell(dyn[:, t], h, supports)
        stat = static.unsqueeze(0).expand(b, a, -1)
        c = cal.unsqueeze(1).expand(b, a, -1)
        out = self.head(torch.cat([h, stat, c], dim=-1)).squeeze(-1)
        return nn.functional.softplus(out).add(1e-6)

    predict_days = predict_days
