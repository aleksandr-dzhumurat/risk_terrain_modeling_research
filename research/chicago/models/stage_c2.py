"""Stage-C models 2/2 (§6.4): ST-HSL (paper #9) and MiST (paper #10), adapted
to the 77-area / 26-category research contract.

`STHSL` (`chi_sthsl`): local spatial-temporal-category encoder (per-area GRU over
the category window with static/calendar context) + global area hypergraph
(POI-initialized Psi, gated) + a DGI-style infomax objective: the local area
embedding must be distinguishable from the hypergraph-context embedding of the
same area against shuffled negatives. SSL is auxiliary (`ssl_weight`); ranking
trains on Poisson NLL.

`MiST` (`chi_mist_area`): context-aware recurrent encoder (GRU over the window
with static+calendar context at every step), spatial-categorical attention
(neighbor messages scored by category-context affinity, per-target softmax over
incoming edges), and a conclusive GRU pass. Both models use the multiplicative
context-category interaction head (review requirement: real interaction, never
additive scores).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def interaction_head(ctx: torch.Tensor, emb: torch.Tensor, out: nn.Linear) -> torch.Tensor:
    """ctx [B, A, H] x emb [C, H] -> [B, A, C] via multiplicative interaction."""
    c = emb.shape[0]
    ctx_e = ctx.unsqueeze(2).expand(-1, -1, c, -1)
    prod = ctx_e * emb.unsqueeze(0).unsqueeze(0)
    return out(F.relu(torch.cat([ctx_e, prod], dim=-1))).squeeze(-1)


def segmented_softmax(logits: torch.Tensor, index: torch.Tensor, n: int) -> torch.Tensor:
    """Softmax over edges sharing the same target node; logits [B, M, 1]."""
    exp = logits.exp()
    sums = torch.zeros(logits.shape[0], n, 1, device=logits.device).index_add(1, index, exp)
    return exp / sums.index_select(1, index).clamp_min(1e-9)


class STHSL(nn.Module):
    name = "sthsl"
    multi_channel = True
    uses_graph = True
    needs_cat_window = True

    def __init__(self, n_dynamic: int, n_static: int, n_cal: int, hidden: int = 32,
                 n_categories: int = 26, n_hyper: int = 64, ssl_weight: float = 0.1,
                 dropout: float = 0.1, psi_init: torch.Tensor | None = None,
                 n_areas: int = 77):
        super().__init__()
        self.local_rnn = nn.GRU(n_categories, hidden, batch_first=True)
        self.context = nn.Linear(n_static + n_cal, hidden)
        self.hyper_gate = nn.Parameter(torch.zeros(()))     # tanh(0)=0: start local-only
        if n_hyper:
            psi = psi_init if psi_init is not None else torch.randn(n_hyper, n_areas) * 0.1
            self.psi = nn.Parameter(psi.clone().float())
        else:
            self.psi = None
        self.disc = nn.Bilinear(hidden, hidden, 1)          # infomax discriminator
        self.ssl_weight = ssl_weight
        self.category_emb = nn.Parameter(torch.randn(n_categories, hidden) * 0.05)
        self.emb_proj = nn.Linear(hidden, hidden)
        self.head = nn.Linear(2 * hidden, 1)
        self.drop = nn.Dropout(dropout)
        self.n_params = sum(p.numel() for p in self.parameters())

    def _local(self, cat_win, static, cal):
        b, l, a, c = cat_win.shape
        seq = cat_win.permute(0, 2, 1, 3).reshape(b * a, l, c)
        h, _ = self.local_rnn(seq)                          # [B*A, L, H]
        h = h[:, -1].reshape(b, a, -1)
        ctx = self.context(torch.cat(
            [static.unsqueeze(0).expand(b, a, -1), cal.unsqueeze(1).expand(b, a, -1)], -1))
        return torch.tanh(h + ctx)                           # [B, A, H]

    def hyper(self, e):
        p = self.psi.abs()
        to_edge = p / p.sum(1, keepdim=True).clamp_min(1e-6)
        to_node = (p / p.sum(0, keepdim=True).clamp_min(1e-6)).t()
        return F.leaky_relu(torch.einsum("re,bteh->btrh", to_node,
                              F.leaky_relu(torch.einsum("er,btrh->bteh", to_edge, e))))

    def forward(self, dyn, static, cal, graphs=None, cat_win=None):
        if cat_win is None:
            raise ValueError("chi_sthsl requires the category window tensor")
        e = self._local(cat_win, static, cal)
        if self.psi is not None:
            e = e + torch.tanh(self.hyper_gate) * self.hyper(e.unsqueeze(1)).squeeze(1)
        emb = self.emb_proj(self.category_emb)
        return F.softplus(interaction_head(self.drop(e), emb, self.head)).add(1e-6)

    def ssl_loss(self, cat_win, static, cal):
        """DGI-style infomax: local vs hypergraph-context, positives vs shuffled."""
        if self.psi is None or self.ssl_weight <= 0:
            return torch.zeros((), device=self.category_emb.device)
        e = self._local(cat_win, static, cal)
        g = self.hyper(e.unsqueeze(1)).squeeze(1)
        pos = self.disc(e, g).squeeze(-1)
        idx = torch.randperm(e.shape[1], device=e.device)
        neg = self.disc(e, g[:, idx]).squeeze(-1)
        return -(F.binary_cross_entropy_with_logits(pos, torch.ones_like(pos))
                 + F.binary_cross_entropy_with_logits(neg, torch.zeros_like(neg))) / 2

    def predict_days(self, wd, day_indices, graphs=None):
        import numpy as np

        self.eval()
        device = next(self.parameters()).device
        out = []
        with torch.no_grad():
            for lo in range(0, len(day_indices), 32):
                idx = day_indices[lo:lo + 32]
                b, cw = wd.batch(idx), wd.batch_cat(idx)
                out.append(self(torch.from_numpy(b["dyn"]).to(device),
                                torch.from_numpy(b["static"]).to(device),
                                torch.from_numpy(b["cal"]).to(device), graphs=graphs,
                                cat_win=torch.from_numpy(cw).to(device)).cpu().numpy())
        return np.concatenate(out)


class MiST(nn.Module):
    name = "mist"
    multi_channel = True
    uses_graph = True
    needs_cat_window = True

    def __init__(self, n_dynamic: int, n_static: int, n_cal: int, hidden: int = 32,
                 n_categories: int = 26, use_attention: bool = True, dropout: float = 0.1):
        super().__init__()
        self.use_attention = use_attention
        self.ctx_rnn = nn.GRU(n_categories + n_static + n_cal, hidden, batch_first=True)
        self.att = nn.Linear(2 * hidden, 1)                  # neighbor-attention logits
        self.final_rnn = nn.GRU(hidden, hidden, batch_first=True)  # conclusive pass
        self.category_emb = nn.Parameter(torch.randn(n_categories, hidden) * 0.05)
        self.emb_proj = nn.Linear(hidden, hidden)
        self.head = nn.Linear(2 * hidden, 1)
        self.drop = nn.Dropout(dropout)
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn, static, cal, graphs=None, cat_win=None):
        if cat_win is None:
            raise ValueError("chi_mist requires the category window tensor")
        b, l, a, c = cat_win.shape
        ctx = torch.cat([static.unsqueeze(0).expand(b, a, -1),
                         cal.unsqueeze(1).expand(b, a, -1)], -1)       # [B, A, S+C]
        ctx_seq = ctx.unsqueeze(1).expand(-1, l, -1, -1)                # [B, A, L, S+C]
        x = torch.cat([cat_win, ctx_seq], dim=-1)                       # [B, A, L, F]
        h1, _ = self.ctx_rnn(x.reshape(b * a, l, -1))                   # [B*A, L, H]
        h_last = h1[:, -1].reshape(b, a, -1)                             # [B, A, H]
        if self.use_attention and graphs is not None:
            j, i = graphs["edge_index"]
            src, tgt = h_last[:, j], h_last[:, i]                        # [B, M, H]
            logits = self.att(torch.cat([tgt, src], dim=-1))            # [B, M, 1]
            alpha = segmented_softmax(logits, i, a)                      # per-target softmax
            msg = torch.zeros_like(h_last).index_add(1, i, alpha * src)  # [B, A, H]
            h1 = h1 + msg.unsqueeze(1).expand(-1, l, -1, -1).reshape(b * a, l, -1)
        h2, _ = self.final_rnn(h1)                                       # conclusive RNN
        e = torch.tanh(h2[:, -1].reshape(b, a, -1))                       # [B, A, H]
        emb = self.emb_proj(self.category_emb)
        return F.softplus(interaction_head(self.drop(e), emb, self.head)).add(1e-6)

    def predict_days(self, wd, day_indices, graphs=None):
        import numpy as np

        self.eval()
        device = next(self.parameters()).device
        out = []
        with torch.no_grad():
            for lo in range(0, len(day_indices), 32):
                idx = day_indices[lo:lo + 32]
                b, cw = wd.batch(idx), wd.batch_cat(idx)
                out.append(self(torch.from_numpy(b["dyn"]).to(device),
                                torch.from_numpy(b["static"]).to(device),
                                torch.from_numpy(b["cal"]).to(device), graphs=graphs,
                                cat_win=torch.from_numpy(cw).to(device)).cpu().numpy())
        return np.concatenate(out)
