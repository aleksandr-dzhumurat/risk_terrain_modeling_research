"""Matched temporal-convolution baseline (§6.3 Gate B comparator): TCN without a graph.

Gated dilated causal convolutions (Graph-WaveNet-style gating) over the same
window [t-L, t) per area, with the identical prediction head and inputs as the
GRU baseline, so graph models are later compared against a temporal backbone
of the same window and a comparable parameter count.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn.utils.parametrizations import weight_norm


class GatedBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int, dilation: int):
        super().__init__()
        pad = (kernel - 1) * dilation
        self.filter = weight_norm(nn.Conv1d(in_ch, out_ch, kernel, padding=pad, dilation=dilation))
        self.gate = weight_norm(nn.Conv1d(in_ch, out_ch, kernel, padding=pad, dilation=dilation))
        self.res = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.pad = pad

    def forward(self, x):
        y = self.filter(x)[:, :, :-self.pad or None] * torch.sigmoid(self.gate(x)[:, :, :-self.pad or None])
        return torch.relu(y + self.res(x))


class TemporalTCN(nn.Module):
    name = "tcn"
    uses_graph = False

    def __init__(self, n_dynamic: int, n_static: int, n_cal: int, hidden: int = 32,
                 channels: int = 32, kernel: int = 3, dilations=(1, 2, 4, 8, 16)):
        super().__init__()
        blocks, in_ch = [], n_dynamic
        for d in dilations:
            blocks.append(GatedBlock(in_ch, channels, kernel, d))
            in_ch = channels
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Linear(channels + n_static + n_cal, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 1))
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn: torch.Tensor, static: torch.Tensor, cal: torch.Tensor,
                graphs=None) -> torch.Tensor:
        b, l, a, f = dyn.shape
        seq = dyn.permute(0, 2, 3, 1).reshape(b * a, f, l)  # [B*A, F, L]
        h = self.tcn(seq)[:, :, -1]                        # last timestep = day t-1
        stat = static.unsqueeze(0).expand(b, a, -1).reshape(b * a, -1)
        c = cal.unsqueeze(1).expand(b, a, -1).reshape(b * a, -1)
        out = self.head(torch.cat([h, stat, c], dim=-1)).squeeze(-1)
        return nn.functional.softplus(out).add(1e-6).reshape(b, a)

    def predict_days(self, wd, day_indices, graphs=None) -> np.ndarray:
        from .common import predict_days
        return predict_days(self, wd, day_indices)
