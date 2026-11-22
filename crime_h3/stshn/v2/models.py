"""ST-SHN v2 models (spec §P1 residual, §P2 cold start, §P3 graphs).

Common form:  logit(p) = g·logit(p_EWM) + (1−g)·logit(p_urban) + α·r_θ(x)

r-family: g = 1 (pure residual over the frozen EWM prior; no urban branch).
c-family: hard gate g = 1[prior available] or a learned gate; the urban branch replaces the
prior on hidden-history cells. Every residual head's LAST layer is zero-initialised, so at
step 0 each model reproduces its prior exactly (spec §1.9 identity/no-op).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model import STSHN


def zeros_last(m: nn.Module) -> nn.Module:
    """Zero-init the last Linear of a head: step-0 output is exactly the prior (spec §1.9)."""
    for mod in list(m.modules())[::-1]:
        if isinstance(mod, nn.Linear):
            nn.init.zeros_(mod.weight)
            nn.init.zeros_(mod.bias)
            break
    return m


def _msg(z: torch.Tensor, ei: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Aggregate source cells j -> target cells i. z: [..., R, d]; ei [2, M]; w [M]."""
    src = z.index_select(-2, ei[0]) * w.view(*([1] * (z.ndim - 2)), -1, 1)      # [..., M, d]
    return torch.zeros_like(z).index_add(-2, ei[1], src)


class UrbanBranch(nn.Module):
    """logit(p_urban): small MLP over static urban features (a static prior)."""

    def __init__(self, n_in: int, d: int = 32, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))
        zeros_last(self.net)

    def forward(self, static: torch.Tensor) -> torch.Tensor:                     # [R, F] -> [R]
        return self.net(static).squeeze(-1)


class FlatResidual(nn.Module):
    """r2: residual MLP over causal flat features (lags, EWM, calendar, masks)."""

    def __init__(self, n_in: int, d: int = 32, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, d), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
        zeros_last(self.net)

    def forward(self, x: torch.Tensor) -> torch.Tensor:                          # [B, R, F] -> [B, R]
        return self.net(x).squeeze(-1)


class CausalTCN(nn.Module):
    """r3/r4: causal gated 1-D convolutions over the 28-day window, per cell (strict left padding)."""

    def __init__(self, ch_in: int, d: int = 32, ks: int = 3, dilations=(1, 2, 4), dropout: float = 0.1):
        super().__init__()
        self.emb = nn.Linear(ch_in, d)
        self.blocks = nn.ModuleList([nn.ModuleDict({"conv": nn.Conv1d(d, d, ks, dilation=dil),
                                                   "gate": nn.Conv1d(d, d, ks, dilation=dil)})
                                     for dil in dilations])
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, T, R, C] -> [B, R, d]; tokens ≥ t never affect position t (causal pad)."""
        B, T, R, _ = x.shape
        h = self.emb(x).permute(0, 2, 3, 1).reshape(B * R, self.emb.out_features, T)  # [B*R, d, T]
        for blk in self.blocks:
            pad = blk["conv"].dilation[0] * (blk["conv"].kernel_size[0] - 1)
            z = F.pad(h, (pad, 0))
            h = h + self.drop(blk["conv"](z) * torch.sigmoid(blk["gate"](z)))
        return h[..., -1].reshape(B, R, -1)                                       # last causal position


class GCN(nn.Module):
    """Fixed-graph message passing over a list of adjacency views with zero-initialised gates:
    at step 0 no message is passed (identity), matching the v2 no-op principle."""

    def __init__(self, d: int, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.lins = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        self.gates = None                                                          # set via bind()
        self.drop = nn.Dropout(dropout)
        self.n_views = 0

    def bind(self, n_views: int):
        self.n_views = n_views
        self.gates = nn.Parameter(torch.zeros(n_views))
        return self

    def forward(self, x: torch.Tensor, adjs) -> torch.Tensor:                     # [..., R, d] -> same
        h = x
        for lin in self.lins:
            z = lin(h)
            m = torch.zeros_like(z)
            for gi, (ei, w) in enumerate(adjs):
                m = m + torch.tanh(self.gates[gi]) * _msg(z, ei, w)
            h = F.relu(h + self.drop(m))
        return h


class AdaptiveGCN(nn.Module):
    """g2: learned sparse top-k adjacency from low-rank node embeddings: A = topk-softmax(E1 E2ᵀ)."""

    def __init__(self, d: int, R: int, k: int = 8, layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.e1 = nn.Parameter(torch.randn(R, 16) * 0.1)
        self.e2 = nn.Parameter(torch.randn(R, 16) * 0.1)
        self.k = k
        self.lins = nn.ModuleList([nn.Linear(d, d) for _ in range(layers)])
        self.gate = nn.Parameter(torch.zeros(()))                                   # zero-start
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:                            # [..., R, d] -> same
        s = (self.e1 @ self.e2.t()) / (16 ** 0.5)                                   # [R, R]
        idx = s.topk(self.k, dim=1).indices                                         # [R, k]
        w = torch.gather(s, 1, idx).softmax(1)                                      # [R, k]
        h = x
        for lin in self.lins:
            z = lin(h)                                                              # [..., R, d]
            src = z.index_select(-2, idx.reshape(-1))                               # [..., R*k, d]
            src = src.reshape(*z.shape[:-2], z.shape[-2], self.k, z.shape[-1])       # [..., R, k, d]
            msg = (src * w.view(*([1] * (z.ndim - 2)), z.shape[-2], self.k)[..., None]).sum(-2)
            h = F.relu(h + self.drop(torch.tanh(self.gate) * msg))
        return h


class OffsetScale(nn.Module):
    """r1: logit(p) = b + s·logit(p_EWM) — no encoders; trainable scalar bias/scale only."""

    def __init__(self):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(()))
        self.s = nn.Parameter(torch.ones(()))

    def forward(self, logit_ewm: torch.Tensor) -> torch.Tensor:
        return self.b + self.s * logit_ewm


class STSHNResidual(nn.Module):
    """r5: the existing ST-SHN encoder as the residual network (no offset/POI — prior is external)."""

    def __init__(self, n_cat: int, n_regions: int, d: int = 16, heads: int = 4,
                 n_spatial: int = 2, n_temporal: int = 7, ei=None, w=None, cross: bool = True):
        super().__init__()
        self.enc = STSHN(n_cat=n_cat, n_regions=n_regions, d=d, heads=heads, n_spatial=n_spatial,
                         n_temporal=n_temporal, n_hyper=0, dropout=0.1, cross=cross)
        self.head = nn.Linear(d * n_cat, 1)
        zeros_last(self.head)
        self.register_buffer("ei", ei)
        self.register_buffer("w", w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:                            # [B, T, R, C] -> [B, R]
        lam = self.enc(x, self.ei, self.w, lam_out=True)                           # [B, R, C, d]
        return self.head(lam.flatten(2)).squeeze(-1)


class LearnedGate(nn.Module):
    """c4: g = σ(MLP([avail_norm, log1p(avail_days), urban features])) — availability-volume aware."""

    def __init__(self, n_urban: int, d: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_urban + 2, d), nn.ReLU(), nn.Linear(d, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, 2.0)                                  # start g ≈ 0.88 (pro-EWM)

    def forward(self, avail: torch.Tensor, urban: torch.Tensor) -> torch.Tensor:    # [B, R, 2], [B, R, F]
        return torch.sigmoid(self.net(torch.cat([avail, urban], -1)).squeeze(-1))


class V2Net(nn.Module):
    """Unified v2 head (spec §P1.1/§P2.1). The trainer computes the encoder residual r and
    passes it via `enc_out`; this class owns the prior/gate/urban/scale combination.

    gate kinds: "none" (r-family: pure residual over the prior), "urban_only" (c1/c2: the
    urban branch IS the model — a static cold-start baseline), "hard" (c3/c5: g=1 where the
    prior exists, else the urban branch), "learned" (c4). The prior MUST be the masked one
    (NaN on hidden-history cells) for c-family gate routing; the urban branch is trained by
    the trainer's auxiliary BCE on seen-cell targets (spec §P2.1: p_urban is a static
    probability from urban features — no hidden labels involved)."""

    def __init__(self, n_urban: int = 0, gate: str = "none", alpha: float = 1.0,
                 learn_alpha: bool = False, d_urban: int = 32):
        super().__init__()
        self.gate_kind = gate
        self.urban_branch = UrbanBranch(n_urban, d_urban) if gate in ("hard", "learned", "urban_only") \
            else None
        self.gate_net = LearnedGate(n_urban) if gate == "learned" else None
        self.alpha = nn.Parameter(torch.tensor(float(alpha)), requires_grad=learn_alpha)

    def forward(self, logit_ewm: torch.Tensor, avail: torch.Tensor, static_urban: torch.Tensor,
                enc_out: torch.Tensor | None = None):
        """logit_ewm [B, R] (NaN on hidden cells for c-family), avail [B, R, 2],
        static_urban [B, R, F_view]. Returns (logits [B, R], aux dict)."""
        prior = torch.nan_to_num(logit_ewm, nan=0.0)
        u = self.urban_branch(static_urban) if self.urban_branch is not None else None
        if self.gate_kind == "urban_only":
            g, base = torch.zeros_like(prior), u
        elif self.gate_kind == "hard":
            g = torch.isfinite(logit_ewm).float()
            base = g * prior + (1 - g) * u
        elif self.gate_kind == "learned":
            g = self.gate_net(avail, static_urban)
            base = g * prior + (1 - g) * u
        else:
            g, base = None, prior
        r = enc_out if enc_out is not None else torch.zeros_like(prior)
        return base + self.alpha * r, {"gate": g, "residual": r, "base": base, "urban": u}
