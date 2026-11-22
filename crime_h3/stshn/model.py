"""ST-SHN model (Xia et al., IJCAI 2021) on an H3 cell graph + three POI entry points.

Verbatim from the plan §5.5 sketch (validated on synthetic data, plan §9), extended with:
  * `cross=False`  — identity inter-category attention (ablation A8: is the category link used?)
  * `psi_frozen`    — Ψ initialised from OSM clusters but not trained (ablation A4)
Formulas of the paper could not be recovered from docs/md; the block order / hypergraph normalisation
follow the sketch and must be compared against https://github.com/akaxlh/ST-SHN (plan §12).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class TypeRouting(nn.Module):
    """Message from neighbour j to cell i: attention between categories in H channels (paper §3.1)."""

    def __init__(self, d: int, heads: int, cross: bool = True):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh, self.cross = heads, d // heads, cross
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))

    def forward(self, tgt, src, ei, w):
        """tgt, src: [B, T, R, C, d]; ei: [2, M] (j -> i); w: [M] normalised. Output: [B, T, R, C, d]."""
        B, T, _, C, d = tgt.shape
        j, i = ei
        split = lambda x: x.view(B, T, -1, C, self.h, self.dh).transpose(3, 4)      # [B,T,M,H,C,dh]
        if self.cross:                                                              # attention over the source's categories
            q, k, v = split(self.q(tgt)[:, :, i]), split(self.k(src)[:, :, j]), split(self.v(src)[:, :, j])
            m = F.scaled_dot_product_attention(q, k, v)
        else:                                                                       # A8: category c receives only its own c'
            m = split(self.v(src)[:, :, j])
        m = m.transpose(3, 4).reshape(B, T, -1, C, d) * w.view(1, 1, -1, 1, 1)
        return torch.zeros_like(tgt).index_add_(2, i, m)


class STSHN(nn.Module):
    def __init__(self, n_cat: int, n_regions: int, d: int = 16, heads: int = 4, n_spatial: int = 2,
                 n_temporal: int = 7, n_hyper: int = 128, n_static: int = 0, psi_init: torch.Tensor | None = None,
                 psi_frozen: bool = False, use_sim: bool = False, use_offset: bool = False, cross: bool = True,
                 dropout: float = 0.1, ckpt: bool = True, authors: bool = False):
        super().__init__()
        self.ckpt = ckpt                                                             # saves autograd memory (plan §9)
        self.authors = authors          # faithful block order / hypergraph / temporal rule (plan §12)
        self.type_emb = nn.Parameter(torch.randn(n_cat, d) * 0.1)
        self.poi = nn.Sequential(nn.Linear(n_static, 4 * d), nn.ReLU(), nn.Linear(4 * d, d)) if n_static else None
        self.poi_gate = nn.Parameter(torch.zeros(n_cat, d)) if n_static else None   # 0 at start: start = paper
        self.spatial = nn.ModuleList(TypeRouting(d, heads, cross) for _ in range(n_spatial))
        self.sim = nn.ModuleList(TypeRouting(d, heads, cross) for _ in range(n_spatial)) if use_sim else None
        self.sim_gate = nn.Parameter(torch.zeros(())) if use_sim else None          # tanh(0) = 0: start = paper
        if n_hyper:
            if psi_init is None:
                psi_init = torch.randn(n_hyper, n_regions) * 0.1                     # paper: learned from scratch
            self.psi = nn.Parameter(psi_init.clone().float(), requires_grad=not psi_frozen)
        else:
            self.psi = None
        self.temporal = nn.ModuleList(TypeRouting(d, heads, cross) for _ in range(n_temporal))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Parameter(torch.randn(n_cat, d) * 0.1)                       # w_c
        self.bias = nn.Parameter(torch.zeros(n_cat))
        self.any_head = nn.Linear(n_cat * d, 1)                                      # "at least one event"
        self.beta = nn.Parameter(torch.ones(n_cat + 1)) if use_offset else None      # offset gain, start 1

    def run(self, layer, *args):
        if self.ckpt and self.training:
            return checkpoint(layer, *args, use_reentrant=False)
        return layer(*args)

    def hyper(self, e):
        """Regions -> hyperedges -> regions (paper §3.2). e: [B, T, R, C, d]."""
        p = self.psi.abs()
        to_edge = p / p.sum(1, keepdim=True).clamp_min(1e-6)                         # D_E^-1 Ψ
        to_node = (p / p.sum(0, keepdim=True).clamp_min(1e-6)).t()                   # D_R^-1 Ψ^T
        hub = F.leaky_relu(torch.einsum("er,btrcd->btecd", to_edge, e))
        return F.leaky_relu(torch.einsum("re,btecd->btrcd", to_node, hub))

    def hyper_raw(self, e):
        """Authors' HG_ST_labcode.hyperGNN: raw signed Ψ, no degree normalisation, L1 via spreg."""
        hub = F.leaky_relu(torch.einsum("er,btrcd->btecd", self.psi, e))
        return F.leaky_relu(torch.einsum("re,btecd->btrcd", self.psi.t(), hub))

    def forward(self, x, ei, w, static=None, ei_sim=None, w_sim=None, offset=None, lam_out=False):
        """x: [B, T, R, C] normalised counts; offset: [B, R, C+1] log-odds of the long-term rate.
        lam_out=True returns the pre-head embedding [B, R, C, d] instead of logits (v2 adapter)."""
        e = x.unsqueeze(-1) * self.type_emb                                          # E = x̄ · e_c
        if self.poi is not None:
            e = e + (self.poi(static).unsqueeze(1) * self.poi_gate).unsqueeze(0).unsqueeze(0)
        if self.authors:
            # verified against HG_ST_labcode.py (plan §12): hypergraph INSIDE every spatial layer with a
            # residual; layer stack averaged with add_n/spacialRange; temporal layers REPLACE days 1..T-1
            # (day 0 kept), stack averaged with add_n/temporalGnnRange; final = mean over time.
            layers = [e]
            for l, layer in enumerate(self.spatial):
                h = F.leaky_relu(self.run(layer, layers[-1], layers[-1], ei, w))
                if self.sim is not None:
                    h = h + torch.tanh(self.sim_gate) * self.run(self.sim[l], layers[-1], layers[-1], ei_sim, w_sim)
                if self.psi is not None:
                    h = self.hyper_raw(h) + h
                layers.append(h)
            e = torch.stack(layers).sum(0) / max(len(self.spatial), 1)
            outs = [e]
            for layer in self.temporal:
                upd = F.leaky_relu(self.run(layer, outs[-1][:, 1:], outs[-1][:, :-1], ei, w))
                outs.append(torch.cat([outs[-1][:, :1], upd], dim=1))
            e = torch.stack(outs).sum(0) / max(len(self.temporal), 1)
            lam = e.mean(1)                                                          # reduce_mean over time
        else:
            layers = [e]
            for l, layer in enumerate(self.spatial):                                 # L layers over H3 neighbours
                h = self.run(layer, layers[-1], layers[-1], ei, w)
                if self.sim is not None:
                    h = h + torch.tanh(self.sim_gate) * self.run(self.sim[l], layers[-1], layers[-1], ei_sim, w_sim)
                layers.append(self.drop(F.relu(h)))
            e = torch.stack(layers).sum(0)                                           # sum of E(0..L)
            if self.psi is not None:
                e = e + self.hyper(e)
            for layer in self.temporal:                                              # shift t -> t+1
                upd = F.relu(self.run(layer, e[:, 1:], e[:, :-1], ei, w))
                e = torch.cat([e[:, :1], e[:, 1:] + self.drop(upd)], dim=1)
            lam = e.sum(1)                                                           # [B, R, C, d]
        logit_c = (lam * self.head).sum(-1) + self.bias
        if lam_out:                                                                  # v2 residual adapter
            return lam
        logit_any = self.any_head(lam.flatten(2)).squeeze(-1)
        logits = torch.cat([logit_c, logit_any.unsqueeze(-1)], dim=-1)               # [B, R, C+1]
        return logits + self.beta * offset if self.beta is not None else logits


def edge_index_from(a) -> torch.Tensor:
    """[2, M] directed edge list (source j, target i) from a sparse (symmetric) adjacency matrix."""
    coo = a.tocoo()
    return torch.from_numpy(np.vstack([coo.col, coo.row]).astype(np.int64))


def norm_edges(ei: torch.Tensor, R: int, self_loops: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric normalisation D^-1/2 A D^-1/2; with self loops this is the Γ matrix of the temporal shift."""
    if self_loops:
        ei = torch.cat([ei, torch.arange(R).repeat(2, 1)], dim=1)
    deg = torch.zeros(R).index_add_(0, ei[1], torch.ones(ei.shape[1]))
    return ei, (deg[ei[0]] * deg[ei[1]]).clamp_min(1).rsqrt()


def psi_from_poi(static: torch.Tensor, n_hyper: int, iters: int = 20, tau: float = 1.0, seed: int = 0) -> torch.Tensor:
    """Initialise Ψ with soft k-means clusters over standardised OSM features. Output: [E, R] (plan §4)."""
    g = torch.Generator().manual_seed(seed)
    z = (static - static.mean(0)) / static.std(0).clamp_min(1e-6)
    mu = z[torch.randperm(len(z), generator=g)[:n_hyper]].clone()
    for _ in range(iters):
        a = torch.cdist(z, mu).argmin(1)
        for e in range(n_hyper):
            if (a == e).any():
                mu[e] = z[a == e].mean(0)
    return torch.softmax(-torch.cdist(z, mu) ** 2 / (tau * z.shape[1]), dim=1).t().contiguous()
