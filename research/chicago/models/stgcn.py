"""`chi_stgcn` (§6.3, paper #24): STGCN — temporal-gated-conv / graph-conv /
temporal-gated-conv blocks on the symmetric scaled Laplacian of the undirected
area adjacency.

Plan constraints: directed OD is never passed as the spectral operator; the
permutation control relabels nodes (degree-preserving for a symmetric matrix)
and the self-loop control reduces the graph to the identity, isolating what
real neighbor structure contributes over the same temporal backbone.
"""
from __future__ import annotations

import torch
from torch import nn

from .common import predict_days
from .graphs import ChebConv
from .gru import make_head


class GatedTemporal1D(nn.Module):
    """Causal gated conv over time for each area on [B, C, A, T]."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3):
        super().__init__()
        pad = kernel - 1
        self.filter = nn.Conv2d(in_ch, out_ch, (1, kernel), padding=(0, pad))
        self.gate = nn.Conv2d(in_ch, out_ch, (1, kernel), padding=(0, pad))
        self.pad = pad

    def forward(self, x):
        y = self.filter(x)[..., : -self.pad or None] * torch.sigmoid(
            self.gate(x)[..., : -self.pad or None])
        return y


class STBlock(nn.Module):
    """temporal -> graph (Chebyshev) -> temporal, with residual and tanh gate."""

    def __init__(self, in_ch: int, out_ch: int, cheb_order: int = 3, kernel: int = 3):
        super().__init__()
        self.t1 = GatedTemporal1D(in_ch, out_ch, kernel)
        self.gconv = ChebConv(out_ch, out_ch, cheb_order)
        self.t2 = GatedTemporal1D(out_ch, out_ch, kernel)
        self.res = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, lap):
        # x [B, C, A, T]
        b, c, a, t = x.shape
        r = self.res(x)
        h = self.t1(x)                                     # [B, C, A, T]
        h = h.permute(0, 3, 2, 1).reshape(b * t, a, c)     # [B*T, A, C]
        h = self.gconv(h, lap).reshape(b, t, a, c).permute(0, 3, 2, 1)
        h = torch.tanh(h)
        h = self.t2(h)
        return torch.relu(h + r)


class STGCN(nn.Module):
    name = "stgcn"
    uses_graph = True

    def __init__(self, n_dynamic: int, n_static: int, n_cal: int, hidden: int = 32,
                 channels: int = 32, blocks: int = 2, cheb_order: int = 3):
        super().__init__()
        self.start = nn.Linear(n_dynamic, channels)
        self.blocks = nn.ModuleList([STBlock(channels, channels, cheb_order) for _ in range(blocks)])
        self.head = make_head(channels, n_static, n_cal)
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn, static, cal, graphs=None):
        b, l, a, f = dyn.shape
        x = self.start(dyn).permute(0, 3, 2, 1)          # [B, C, A, L]
        lap = graphs["laplacian"]
        for block in self.blocks:
            x = block(x, lap)
        z = x[:, :, :, -1].permute(0, 2, 1)              # [B, A, C]
        stat = static.unsqueeze(0).expand(b, a, -1)
        c = cal.unsqueeze(1).expand(b, a, -1)
        out = self.head(torch.cat([z, stat, c], dim=-1)).squeeze(-1)
        return nn.functional.softplus(out).add(1e-6)

    predict_days = predict_days
