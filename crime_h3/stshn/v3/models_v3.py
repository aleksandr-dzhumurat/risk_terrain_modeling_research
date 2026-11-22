"""Phase 2 neural blocks: GAT layer (v3_g2), HAGEN homophily loss (v3_g1), footprint CNN
(v3_u2). Adaptations of the cited works, not faithful reproductions (spec §14)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GATLayer(nn.Module):
    """One graph-attention layer over an edge list (j -> i): a_ij = softmax over the senders
    of each target of LeakyReLU(s_src^T Wh_j + s_dst^T Wh_i); multi-head; zero-initialised
    output gate (identity at step 0, v2 no-op principle)."""

    def __init__(self, d: int, heads: int = 2, dropout: float = 0.1):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh = heads, d // heads
        self.W = nn.Linear(d, d, bias=False)
        self.a_src = nn.Parameter(torch.randn(1, 1, self.dh) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(1, 1, self.dh) * 0.1)
        self.drop = nn.Dropout(dropout)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor, ei: torch.Tensor) -> torch.Tensor:
        """x [..., R, d]; ei [2, M] (j sources, i targets)."""
        B = x.shape[:-2]
        Wh = self.W(x)                                                # [..., R, d]
        Wh = Wh.view(*B, Wh.shape[-2], self.h, self.dh)               # [..., R, H, dh]
        j, i = ei
        src = Wh[..., j, :, :]                                        # [..., M, H, dh]
        dst = Wh[..., i, :, :]
        e = F.leaky_relu((src * self.a_src).sum(-1) + (dst * self.a_dst).sum(-1), 0.2)  # [..., M, H]
        e = e.clamp(-10, 10)                                           # numeric stability (NaN incident 15:54)
        denom = torch.zeros(*B, int(i.max()) + 1, self.h, device=x.device, dtype=e.dtype)
        denom = denom.index_add(-2, i, e.exp())
        alpha = e.exp() / denom[..., i, :].clamp_min(1e-9)            # [..., M, H]
        msg = (src * alpha[..., None]).reshape(*B, -1, self.h * self.dh)  # [..., M, d]
        out = torch.zeros_like(x).index_add(-2, i, msg)
        return x + self.drop(torch.tanh(self.gate) * out)


class FootprintCNN(nn.Module):
    """Two-conv CNN over the 32×32 building-coverage patch; embedding d."""

    def __init__(self, d: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 16, 5, 2, 2), nn.ReLU(),
                                 nn.Conv2d(16, 32, 5, 2, 2), nn.ReLU(),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, d))

    def forward(self, patches: torch.Tensor) -> torch.Tensor:        # [R, 1, S, S] -> [R, d]
        return self.net(patches)


def homophily_loss(h: torch.Tensor, sim_urban: torch.Tensor, topk: int = 8) -> torch.Tensor:
    """HAGEN-style regulariser: attention mass (top-k of learned-embedding similarity)
    should go to urban-similar cells: L = mean_i Σ_j w_ij·(1 − sim_urban(i, j))."""
    zh = F.normalize(h, dim=-1)
    A = zh @ zh.transpose(-2, -1)                                     # [..., R, R]
    vals, idx = A.topk(min(topk, A.shape[-1]), dim=-1)
    w = torch.softmax(vals, dim=-1)                                   # [..., R, k]
    sim = sim_urban.unsqueeze(0).expand(A.shape[0], -1, -1).gather(-1, idx)
    return (w * (1.0 - sim)).sum(-1).mean()


def urban_similarity(static_norm: torch.Tensor) -> torch.Tensor:
    z = F.normalize(static_norm, dim=1)
    return z @ z.t()
