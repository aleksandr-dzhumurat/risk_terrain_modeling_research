"""`chi_hetero_temporal` (§4 extension, stage C): typed heterogeneous graph with
temporal encoder over the area / crime-type node types.

Nodes: 77 community areas + 26 crime-type nodes. Typed, train-only relations
precomputed as fixed matrices (no future data):
  - area-area: boundary adjacency (row-normalized);
  - area-type: train profile association (log1p train counts, row-normalized);
  - type nodes hold a state updated by messages from their associated areas.
Per window step: GRU cell over area states receives typed messages (self,
area-area, area<-type), and the type states are updated from the area states
through the profile relation. The prediction head is the multiplicative
context-category interaction where the category side is the *dynamic* type
state (context-dependent category representations), not a static embedding.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def train_profile(y_categories: torch.Tensor, train_labels) -> torch.Tensor:
    """Row-normalized log1p train-count association matrix [A, C], train-only."""
    idx = [i for i, s in enumerate(train_labels) if s == "train"]
    prof = torch.log1p(y_categories[idx].sum(0).float())        # [A, C]
    return prof / prof.sum(1, keepdim=True).clamp_min(1e-9)


class HeteroTemporal(nn.Module):
    name = "hetero_temporal"
    multi_channel = True
    uses_graph = True
    needs_cat_window = True

    def __init__(self, n_dynamic: int, n_static: int, n_cal: int, hidden: int = 32,
                 n_categories: int = 26, dropout: float = 0.1):
        super().__init__()
        self.cell = nn.GRUCell(n_categories, hidden)
        self.context = nn.Linear(n_static + n_cal, hidden)
        self.w_self = nn.Linear(hidden, hidden)
        self.w_area = nn.Linear(hidden, hidden)                 # area-area messages
        self.w_type_from_area = nn.Linear(hidden, hidden)      # type nodes <- areas
        self.w_area_from_type = nn.Linear(hidden, hidden)      # areas <- type nodes
        self.type_emb = nn.Parameter(torch.randn(n_categories, hidden) * 0.05)
        self.emb_proj = nn.Linear(hidden, hidden)
        self.head = nn.Linear(2 * hidden, 1)
        self.drop = nn.Dropout(dropout)
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn, static, cal, graphs=None, cat_win=None):
        if cat_win is None:
            raise ValueError("chi_hetero_temporal requires the category window tensor")
        b, l, a, c = cat_win.shape
        adj, profile = graphs["supports"][0], graphs["profile"]   # [A,A], [A,C]
        e = self.type_emb.unsqueeze(0).expand(b, -1, -1)            # [B, C, H]
        h = cat_win.new_zeros(b, a, self.cell.hidden_size)
        ctx = self.context(torch.cat(
            [static.unsqueeze(0).expand(b, a, -1), cal.unsqueeze(1).expand(b, a, -1)], -1))
        for t in range(l):
            area_msg = torch.einsum("nm,bmh->bnh", adj, h)                  # area-area
            type_msg = torch.einsum("ac,bch->bah", profile, e)              # areas <- types
            e = e + F.relu(self.w_type_from_area(
                torch.einsum("ac,bah->bch", profile, h)))                    # types <- areas
            hh = self.w_self(h) + self.w_area(area_msg) + self.w_area_from_type(type_msg)
            h = self.cell(cat_win[:, t].reshape(b * a, c),
                          (hh + ctx).reshape(b * a, -1)).reshape(b, a, -1)
        emb = self.emb_proj(self.drop(e))                                   # [B, C, H]
        ctx_e = self.drop(h).unsqueeze(2)                                   # [B, A, 1, H]
        prod = ctx_e * emb.unsqueeze(1)                                      # [B, A, C, H]
        feat = torch.cat([ctx_e.expand(-1, -1, c, -1), prod], dim=-1)
        out = self.head(F.relu(feat)).squeeze(-1)                            # [B, A, C]
        return F.softplus(out).add(1e-6)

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
