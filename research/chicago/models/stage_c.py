"""Stage-C v1 models (§6.4): multi-category next-day outputs over the 26-channel
train-only crime vocabulary (dataset `Y_counts`).

`MultiCatGRU`: the Stage-A GRU backbone with a per-channel linear head — shared
temporal encoder, no category coupling (the "single target vs categories" and
"no category coupling" comparators).

`HAGEN` (`chi_hagen`, paper #6): adaptive region graph learned from area
embeddings with a homophily regularizer toward TRAIN-ONLY crime-pattern
similarity, a DCGRU encoder over [fixed adjacency + learned graph], and a
region–crime dependency head (area hidden state + category embedding ->
per-channel counts). Adaptation to 77 areas and our one-step contract; paper's
original grid differs (documented in docs/chicago_graph_research.md §6.4).
"""
from __future__ import annotations

import torch
from torch import nn

from .common import predict_days
from .graphs import DCGRUCell, LearnedDirectedGraph


class MultiCatGRU(nn.Module):
    name = "mc_gru"
    multi_channel = True
    uses_graph = False

    def __init__(self, n_dynamic: int, n_static: int, n_cal: int, hidden: int = 32,
                 n_categories: int = 26):
        super().__init__()
        self.rnn = nn.GRU(n_dynamic, hidden, batch_first=True)
        self.head = nn.Linear(hidden + n_static + n_cal, n_categories)
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn, static, cal, graphs=None):
        b, l, a, f = dyn.shape
        seq = dyn.permute(0, 2, 1, 3).reshape(b * a, l, f)
        h, _ = self.rnn(seq)
        last = h[:, -1]
        stat = static.unsqueeze(0).expand(b, a, -1).reshape(b * a, -1)
        c = cal.unsqueeze(1).expand(b, a, -1).reshape(b * a, -1)
        out = self.head(torch.cat([last, stat, c], dim=-1))
        return nn.functional.softplus(out).add(1e-6).reshape(b, a, -1)

    predict_days = predict_days


class StaticBaseline(nn.Module):
    """Static+calendar-only control (§6.4 ablation): no temporal history at all.

    If it reproduces the category models' PAI, the observed gain is territorial
    selection driven by static area features, not temporal dynamics."""

    name = "static"
    multi_channel = True
    uses_graph = False

    def __init__(self, n_dynamic: int, n_static: int, n_cal: int, hidden: int = 32,
                 n_categories: int = 26):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_static + n_cal, hidden), nn.ReLU(),
                                 nn.Linear(hidden, n_categories))
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn, static, cal, graphs=None):
        b, _, a, _ = dyn.shape
        x = torch.cat([static.unsqueeze(0).expand(b, a, -1),
                       cal.unsqueeze(1).expand(b, a, -1)], dim=-1)
        return nn.functional.softplus(self.net(x)).add(1e-6)

    predict_days = predict_days


class HAGEN(nn.Module):
    name = "hagen"
    multi_channel = True
    uses_graph = True

    def __init__(self, n_dynamic: int, n_static: int, n_cal: int, hidden: int = 32,
                 n_categories: int = 26, use_adaptive: bool = True,
                 homophily_weight: float = 0.1, n_supports: int = 1, n_areas: int = 77,
                 category_head: bool = True):
        super().__init__()
        self.cell = DCGRUCell(n_dynamic, hidden, n_supports + (1 if use_adaptive else 0),
                              max_diffusion=2)
        self.category_emb = nn.Parameter(torch.randn(n_categories, hidden) * 0.05)
        self.emb_proj = nn.Linear(hidden, hidden)
        self.dep = nn.Linear(hidden + n_static + n_cal, hidden)
        self.category_head = category_head
        if category_head:
            # multiplicative context-category interaction: ctx * proj(emb)
            self.out = nn.Linear(2 * hidden, 1)
        else:
            # matched plain multichannel head on the same backbone
            self.out = nn.Linear(hidden + n_static + n_cal, n_categories)
        self.use_adaptive = use_adaptive
        self.homophily_weight = homophily_weight
        if use_adaptive:
            self.graph_learner = LearnedDirectedGraph(n_areas, dim=10, k=8)
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn, static, cal, graphs=None):
        b, l, a, _ = dyn.shape
        supports = graphs["supports"]
        if self.use_adaptive:
            learned = self.graph_learner()
            supports = torch.cat([supports, learned.unsqueeze(0)], dim=0)
        h = dyn.new_zeros(b, a, self.cell.hidden)
        for t in range(l):
            h = self.cell(dyn[:, t], h, supports)
        stat = static.unsqueeze(0).expand(b, a, -1)
        c = cal.unsqueeze(1).expand(b, a, -1)
        base = torch.cat([h, stat, c], dim=-1)                     # [B, A, base_dim]
        if not self.category_head:
            out = self.out(base)                                    # [B, A, C]
        else:
            ctx = torch.relu(self.dep(base))                       # [B, A, H]
            emb = self.emb_proj(self.category_emb)                 # [C, H]
            c_n = emb.shape[0]
            ctx_e = ctx.unsqueeze(2).expand(-1, -1, c_n, -1)       # [B, A, C, H]
            prod = ctx_e * emb.unsqueeze(0).unsqueeze(0)           # interaction term
            out = self.out(torch.relu(torch.cat([ctx_e, prod], dim=-1))).squeeze(-1)
        return nn.functional.softplus(out).add(1e-6)

    def homophily_loss(self, graphs) -> torch.Tensor:
        """Edges of the learned graph should connect areas with similar TRAIN-only
        crime-pattern profiles (graphs['homophily_sim']); train labels only."""
        if not self.use_adaptive or self.homophily_weight <= 0:
            return torch.zeros((), device=self.category_emb.device)
        adj = self.graph_learner()
        sim = graphs["homophily_sim"]
        total = adj.sum().clamp(min=1e-9)
        return -((adj * sim).sum() / total)

    predict_days = predict_days
