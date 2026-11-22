"""`chi_stshn` (§6.4, paper #23, Xia et al. IJCAI 2021): type-aware embeddings,
multi-channel attention routing over spatial neighbours, a region hypergraph and
a temporal shift operator.

Port of the validated Lima implementation (crime_h3/stshn/model.py, built from
the plan sketch and cross-checked against akaxlh/ST-SHN block order): the
sketch path is used (hypergraph once after the spatial stack, degree-normalized
Psi, temporal shift layers, sum over time). Adaptations to the Chicago research
contract: 77 community areas instead of H3 cells, the 26-channel train-only
vocabulary as category tensor input (train-only per-channel standardization),
no log-odds offset and no "any" head (our task is a Poisson count per channel,
not occurrence classification), nonnegative outputs via softplus. Ablations
(§6.4): `cross=False` (identity inter-category attention), `n_hyper=0` (no
hypergraph), `n_spatial`/`n_temporal` depth.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class TypeRouting(nn.Module):
    """Message from neighbour j to area i: multi-head attention between categories."""

    def __init__(self, d: int, heads: int, cross: bool = True):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh, self.cross = heads, d // heads, cross
        self.q, self.k, self.v = (nn.Linear(d, d, bias=False) for _ in range(3))

    def forward(self, tgt, src, ei, w):
        # tgt, src: [B, T, R, C, d]; ei: [2, M] (j -> i); w: [M]. Output: [B, T, R, C, d].
        B, T, R, C, d = tgt.shape
        j, i = ei

        def split(x):
            return x.view(B, T, -1, C, self.h, self.dh).transpose(3, 4)   # [B,T,M,H,C,dh]

        if self.cross:                       # attention over the source's categories
            q, k, v = split(self.q(tgt)[:, :, i]), split(self.k(src)[:, :, j]), split(self.v(src)[:, :, j])
            m = F.scaled_dot_product_attention(q, k, v)
        else:                                # ablation: category c receives only its own c'
            m = split(self.v(src)[:, :, j])
        m = m.transpose(3, 4).reshape(B, T, -1, C, d) * w.view(1, 1, -1, 1, 1)
        return torch.zeros_like(tgt).index_add_(2, i, m)


class STSHN(nn.Module):
    name = "stshn"
    multi_channel = True
    uses_graph = True
    needs_cat_window = True

    def __init__(self, n_dynamic: int, n_static: int, n_cal: int, hidden: int = 16,
                 n_categories: int = 26, d: int = 16, heads: int = 4, n_spatial: int = 2,
                 n_temporal: int = 7, n_hyper: int = 128, cross: bool = True,
                 dropout: float = 0.1, psi_init: torch.Tensor | None = None,
                 psi_frozen: bool = False, n_areas: int = 77):
        super().__init__()
        self.type_emb = nn.Parameter(torch.randn(n_categories, d) * 0.1)
        self.spatial = nn.ModuleList(TypeRouting(d, heads, cross) for _ in range(n_spatial))
        if n_hyper:
            psi = psi_init if psi_init is not None else torch.randn(n_hyper, n_areas) * 0.1
            self.psi = nn.Parameter(psi.clone().float(), requires_grad=not psi_frozen)
        else:
            self.psi = None
        self.temporal = nn.ModuleList(TypeRouting(d, heads, cross) for _ in range(n_temporal))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Parameter(torch.randn(n_categories, d) * 0.1)
        self.bias = nn.Parameter(torch.zeros(n_categories))
        self.n_params = sum(p.numel() for p in self.parameters())

    def hyper(self, e):
        """Areas -> hyperedges -> areas, degree-normalized Psi (paper §3.2)."""
        p = self.psi.abs()
        to_edge = p / p.sum(1, keepdim=True).clamp_min(1e-6)
        to_node = (p / p.sum(0, keepdim=True).clamp_min(1e-6)).t()
        hub = F.leaky_relu(torch.einsum("er,btrcd->btecd", to_edge, e))
        return F.leaky_relu(torch.einsum("re,btecd->btrcd", to_node, hub))

    def forward(self, dyn, static, cal, graphs=None, cat_win=None):
        if cat_win is None:
            raise ValueError("chi_stshn requires the category window tensor")
        x = cat_win                                            # [B, L, A, C] normalized
        e = x.unsqueeze(-1) * self.type_emb                    # x * e_c
        layers = [e]
        for layer in self.spatial:                            # messages over area neighbours
            h = layer(layers[-1], layers[-1], graphs["edge_index"], graphs["edge_weight"])
            layers.append(self.drop(F.relu(h)))
        e = torch.stack(layers).sum(0)
        if self.psi is not None:
            e = e + self.hyper(e)
        for layer in self.temporal:                            # shift day t -> t+1
            upd = F.relu(layer(e[:, 1:], e[:, :-1], graphs["edge_index"], graphs["edge_weight"]))
            e = torch.cat([e[:, :1], e[:, 1:] + self.drop(upd)], dim=1)
        lam = e.sum(1)                                         # [B, A, C, d]
        logit_c = (lam * self.head).sum(-1) + self.bias        # [B, A, C]
        return F.softplus(logit_c).add(1e-6)

    def predict_days(self, wd, day_indices, graphs=None):
        import numpy as np

        self.eval()
        device = next(self.parameters()).device
        out = []
        with torch.no_grad():
            for lo in range(0, len(day_indices), 32):        # chunked: full-batch
                idx = day_indices[lo:lo + 32]                  # tensors ~60 GB otherwise
                b, cw = wd.batch(idx), wd.batch_cat(idx)
                out.append(self(torch.from_numpy(b["dyn"]).to(device),
                                torch.from_numpy(b["static"]).to(device),
                                torch.from_numpy(b["cal"]).to(device), graphs=graphs,
                                cat_win=torch.from_numpy(cw).to(device)).cpu().numpy())
        return np.concatenate(out)


def edge_index_from(adj: torch.Tensor) -> torch.Tensor:
    """[2, M] directed edge list (source j, target i) from a symmetric adjacency."""
    idx = adj.nonzero(as_tuple=False)
    return idx.t().contiguous()                                # [2, M]: [j, i]


def norm_edges(ei: torch.Tensor, n: int, self_loops: bool = True):
    """Symmetric normalisation D^-1/2 A D^-1/2 (Gamma of the temporal shift)."""
    if self_loops:
        ei = torch.cat([ei, torch.arange(n).repeat(2, 1)], dim=1)
    deg = torch.zeros(n).index_add_(0, ei[1], torch.ones(ei.shape[1]))
    return ei, (deg[ei[0]] * deg[ei[1]]).clamp_min(1).rsqrt()


def psi_from_poi(static: torch.Tensor, n_hyper: int, iters: int = 20, tau: float = 1.0,
                 seed: int = 0) -> torch.Tensor:
    """Soft k-means initialisation of Psi over standardized static features."""
    g = torch.Generator().manual_seed(seed)
    z = (static - static.mean(0)) / static.std(0).clamp_min(1e-6)
    mu = z[torch.randperm(len(z), generator=g)[:n_hyper]].clone()
    for _ in range(iters):
        a = torch.cdist(z, mu).argmin(1)
        for e in range(n_hyper):
            if (a == e).any():
                mu[e] = z[a == e].mean(0)
    return torch.softmax(-torch.cdist(z, mu) ** 2 / (tau * z.shape[1]), dim=1).t().contiguous()
