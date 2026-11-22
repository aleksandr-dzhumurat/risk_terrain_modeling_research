"""`chi_crimeforecaster` (§6.3, paper #15): neighborhood graph + DCGRU temporal
encoder (the author repo is DCRNN-based: references/CrimeForecaster).

Adaptation: the spatial relation is either the shared-boundary area adjacency
or a Gaussian distance kernel on area centroids (gen_adj_mx of the author
code); the temporal module is the DCGRU encoder shared with chi_dcrnn. The
`no_graph` control reduces the diffusion support to the identity, keeping the
same backbone — a matched temporal-only comparator inside this family.
POI/mobility inputs enter exactly as in every other stage-B model (already in
the shared dyn/static features).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .common import predict_days
from .graphs import DCGRUCell, row_normalize
from .gru import make_head


class CrimeForecaster(nn.Module):
    name = "crimeforecaster"
    uses_graph = True

    def __init__(self, n_dynamic: int, n_static: int, n_cal: int, hidden: int = 32,
                 max_diffusion: int = 2):
        super().__init__()
        # Supports are chosen at fit time via the graphs dict; identity covers no_graph.
        self.cell = DCGRUCell(n_dynamic, hidden, n_supports=1, max_diffusion=max_diffusion)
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
