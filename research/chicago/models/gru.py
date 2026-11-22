"""Matched sequence-GRU baseline (§6.2/§6.9): learnable temporal dynamics, no graph.

Input per area: the raw daily window [t-L, t) (normalized counts + missing
flags), processed as one sequence per area with shared weights. Static area
features and the calendar of t (known in advance) enter the prediction head
only. Output: nonnegative total next-day crime count.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def make_head(hidden: int, n_static: int, n_cal: int) -> nn.Module:
    return nn.Sequential(nn.Linear(hidden + n_static + n_cal, hidden), nn.ReLU(),
                         nn.Linear(hidden, 1))


class SeqGRU(nn.Module):
    name = "gru"
    uses_graph = False

    def __init__(self, n_dynamic: int, n_static: int, n_cal: int, hidden: int = 32,
                 layers: int = 1, dropout: float = 0.1):
        super().__init__()
        self.rnn = nn.GRU(n_dynamic, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = make_head(hidden, n_static, n_cal)
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn: torch.Tensor, static: torch.Tensor, cal: torch.Tensor,
                graphs=None) -> torch.Tensor:
        # dyn [B, L, A, F]; per-area sequences share weights: batch = B*A rows.
        b, l, a, f = dyn.shape
        seq = dyn.permute(0, 2, 1, 3).reshape(b * a, l, f)
        h, _ = self.rnn(seq)
        last = h[:, -1]
        stat = static.unsqueeze(0).expand(b, a, -1).reshape(b * a, -1)
        c = cal.unsqueeze(1).expand(b, a, -1).reshape(b * a, -1)
        out = self.head(torch.cat([last, stat, c], dim=-1)).squeeze(-1)
        return nn.functional.softplus(out).add(1e-6).reshape(b, a)

    def predict_days(self, wd, day_indices, graphs=None) -> np.ndarray:
        from .common import predict_days
        return predict_days(self, wd, day_indices)
