"""`chi_gwnet` (§6.3, paper #21): Graph WaveNet — gated dilated temporal
convolutions with skip/residual connections, fixed graph supports and an
adaptive adjacency learned from node embeddings.

Adaptation: the paper's TCN+GCN blocks run on our [t-L, t) window over the 77
areas with the shared head; fixed-vs-adaptive-vs-both and adjacency-vs-OD are
controlled by the support list and the `adaptive` flag. Same window and head
as the TCN baseline, so the graph contribution is measured against a matched
temporal backbone.
"""
from __future__ import annotations

import torch
from torch import nn

from .common import predict_days
from .graphs import AdaptiveAdjacency, graph_mm
from .gru import make_head


class GatedTemporal(nn.Module):
    """Causal gated 1xk-dilation conv on [B, C, A, T] (per-node temporal layer)."""

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, dilation: int = 1):
        super().__init__()
        pad = (kernel - 1) * dilation
        self.filter = nn.Conv2d(in_ch, out_ch, (1, kernel), padding=(0, pad), dilation=(1, dilation))
        self.gate = nn.Conv2d(in_ch, out_ch, (1, kernel), padding=(0, pad), dilation=(1, dilation))
        self.res = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.pad = pad

    def forward(self, x):
        y = self.filter(x)[..., : -self.pad or None] * torch.sigmoid(
            self.gate(x)[..., : -self.pad or None])
        return torch.relu(y + self.res(x))


class GraphMix(nn.Module):
    """Linear over [h, P_s h ..., A_ad h]: fixed supports and adaptive adjacency."""

    def __init__(self, channels: int, n_terms: int):
        super().__init__()
        self.linear = nn.Linear(channels * (n_terms + 1), channels)

    def forward(self, h: torch.Tensor, terms: list[torch.Tensor]) -> torch.Tensor:
        return self.linear(torch.cat([h, *terms], dim=-1))


class GraphWaveNet(nn.Module):
    name = "gwnet"
    uses_graph = True

    def __init__(self, n_dynamic: int, n_static: int, n_cal: int, hidden: int = 32,
                 channels: int = 32, kernel: int = 3, dilations=(1, 2, 4, 8, 16),
                 adaptive: bool = True, n_supports: int = 1, n_areas: int = 77):
        super().__init__()
        self.start = nn.Linear(n_dynamic, channels)
        self.blocks = nn.ModuleList([GatedTemporal(channels, channels, kernel, d) for d in dilations])
        n_terms = (n_supports if n_supports else 0) + (1 if adaptive else 0)
        self.gmix = nn.ModuleList([GraphMix(channels, n_terms) for _ in dilations])
        self.uses_fixed = n_supports > 0
        self.adaptive = adaptive
        if adaptive:
            self.adaptive_adj = AdaptiveAdjacency(n_areas, dim=10)
        self.end = nn.Linear(channels, channels)
        self.head = make_head(channels, n_static, n_cal)
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn, static, cal, graphs=None):
        b, l, a, f = dyn.shape
        x = self.start(dyn).permute(0, 3, 2, 1)          # [B, C, A, L]
        skip = 0
        supports = graphs["supports"] if (graphs and self.uses_fixed) else []
        for i, block in enumerate(self.blocks):
            r = block(x)                                  # [B, C, A, L]
            skip = skip + r[:, :, :, -1]                   # [B, C, A]
            h = r[:, :, :, -1].permute(0, 2, 1)            # [B, A, C]
            # Row n aggregates source m, the same area axis as in h.
            terms = [graph_mm(s, h) for s in supports]
            if self.adaptive:
                terms.append(torch.einsum("nm,bmf->bnf", self.adaptive_adj(), h))
            h = self.gmix[i](h, terms)
            x = torch.relu(r + h.permute(0, 2, 1).unsqueeze(-1))
        z = torch.relu(self.end(torch.relu(skip).permute(0, 2, 1)))  # [B, A, C]
        stat = static.unsqueeze(0).expand(b, a, -1)
        c = cal.unsqueeze(1).expand(b, a, -1)
        out = self.head(torch.cat([z, stat, c], dim=-1)).squeeze(-1)
        return nn.functional.softplus(out).add(1e-6)

    predict_days = predict_days
