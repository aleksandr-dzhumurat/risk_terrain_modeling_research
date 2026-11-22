"""SSL urban encoder for v2_c5_ssl (spec §P2.4): minimal contrastive pretraining over two
urban views (POI ↔ building/road/landuse/water/centrality), positives = the same cell,
negatives = other cells. No crime labels are used anywhere in pretraining.

The pretrained view-1 encoder becomes the frozen trunk of the urban branch; a zero-initialised
linear head follows it, so c5 still starts exactly at its prior (spec §1.9).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...common import log


class SSLUrbanBranch(nn.Module):
    """Two contrastive view encoders -> zero-init logit head. Input [B, R, F_static] -> [B, R].
    The views are split internally by the POI column mask of the static feature matrix."""

    def __init__(self, poi_mask: np.ndarray, d: int = 32):
        super().__init__()
        self.register_buffer("poi_mask", torch.from_numpy(poi_mask))
        n_poi, n_urban = int(poi_mask.sum()), int((~poi_mask).sum())
        self.enc1 = nn.Sequential(nn.Linear(n_poi, d), nn.ReLU(), nn.Linear(d, d))
        self.enc2 = nn.Sequential(nn.Linear(n_urban, d), nn.ReLU(), nn.Linear(d, d))
        self.head = nn.Linear(2 * d, 1)
        nn.init.zeros_(self.head.weight)                # step-0: prior exactly (spec §1.9)
        nn.init.zeros_(self.head.bias)
        self.out_dim = 2 * d

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x [B, R, F_static] (standardised full static matrix) -> [B, R]."""
        z1 = self.enc1(x[..., self.poi_mask])
        z2 = self.enc2(x[..., ~self.poi_mask.bool()])
        return self.head(torch.cat([z1, z2], -1)).squeeze(-1)


def pretrain_urban(data, seed: int, dev, epochs: int = 300, tau: float = 0.1) -> SSLUrbanBranch:
    """NT-Xent between the two standardised urban views; returns the branch with pretrained
    (about-to-be-frozen) view encoders and a zero-init head."""
    torch.manual_seed(seed)
    v1 = torch.from_numpy(data.view_poi).to(dev)         # [R, F_poi]
    v2 = torch.from_numpy(data.view_urban).to(dev)       # [R, F_urban]
    d = 32
    enc1 = nn.Sequential(nn.Linear(v1.shape[1], d), nn.ReLU(), nn.Linear(d, d)).to(dev)
    enc2 = nn.Sequential(nn.Linear(v2.shape[1], d), nn.ReLU(), nn.Linear(d, d)).to(dev)
    opt = torch.optim.AdamW(list(enc1.parameters()) + list(enc2.parameters()),
                            lr=1e-3, weight_decay=1e-4)
    idx = torch.arange(v1.shape[0], device=dev)
    first = last = None
    for ep in range(epochs):
        z1, z2 = F.normalize(enc1(v1), dim=1), F.normalize(enc2(v2), dim=1)
        loss = F.cross_entropy(z1 @ z2.t() / tau, idx)   # positives on the diagonal
        opt.zero_grad()
        loss.backward()
        opt.step()
        if first is None:
            first = float(loss)
        last = float(loss)
    poi_mask = np.array([c.startswith("poi_") for c in data.static_cols])
    branch = SSLUrbanBranch(poi_mask).to(dev)
    with torch.no_grad():                                # pretrained view encoders -> frozen branch
        for src, dst in zip(list(enc1), list(branch.enc1)):
            if isinstance(src, nn.Linear):
                dst.weight.copy_(src.weight)
                dst.bias.copy_(src.bias)
        for src, dst in zip(list(enc2), list(branch.enc2)):
            if isinstance(src, nn.Linear):
                dst.weight.copy_(src.weight)
                dst.bias.copy_(src.bias)
    log.info("v2 ssl: contrastive loss %.3f -> %.3f over %d cells", first, last, v1.shape[0])
    return branch
