"""Crime-only Chicago adaptation of DeepCrime (Huang et al., CIKM 2018).

Target-specific gates weight historical crime channels before a shared Crime-GRU.
A second GRU refines the crime states, and additive attention pools past days.
Unlike the paper's Anomaly-/Inter-GRU, the second GRU has no anomaly input.
The decoder uses projected POI features instead of the paper's POI embedding
regularizer, plus target-category embeddings and the known forecast calendar.
This is a count model with a Poisson objective, not the original binary classifier.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..datasets.windows import CRIME_COL


class DeepCrimeCrimeOnly(nn.Module):
    name = "deepcrime_crime_only"
    multi_channel = True
    uses_graph = False
    needs_cat_window = True

    def __init__(self, n_dynamic: int, n_static: int, n_cal: int, hidden: int = 32,
                 n_categories: int = 26, use_attention: bool = True,
                 category_coupling: bool = True):
        super().__init__()
        # WindowData appends one missingness flag per raw dynamic feature.
        self.crime_missing_col = n_dynamic // 2 + CRIME_COL
        self.use_attention = use_attention
        self.category_gate = (nn.Parameter(torch.zeros(n_categories, n_categories))
                              if category_coupling else None)
        self.register_buffer("own_channel", torch.eye(n_categories), persistent=False)
        self.crime_rnn = nn.GRU(n_categories + 1, hidden, batch_first=True)
        self.refine_rnn = nn.GRU(hidden, hidden, batch_first=True)
        if use_attention:
            self.attention = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(),
                                           nn.Linear(hidden, 1, bias=False))
        self.region = nn.Linear(n_static, hidden)
        self.category = nn.Embedding(n_categories, hidden)
        self.head = nn.Sequential(nn.Linear(3 * hidden + n_cal, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn, static, cal, graphs=None, *, cat_win):
        b, length, areas, channels = cat_win.shape
        gates = (2 * self.category_gate.sigmoid() if self.category_gate is not None
                 else self.own_channel)
        # [B, A, target category, L, source category]
        crime = cat_win.permute(0, 2, 1, 3).unsqueeze(2) * gates[None, None, :, None, :]
        missing = dyn[..., self.crime_missing_col].transpose(1, 2)
        missing = missing[:, :, None, :, None].expand(-1, -1, channels, -1, -1)
        x = torch.cat((crime, missing), dim=-1).reshape(-1, length, channels + 1)
        h, _ = self.crime_rnn(x)
        h, _ = self.refine_rnn(h)
        if self.use_attention:
            weights = self.attention(h).softmax(dim=1)
            ctx = (weights * h).sum(dim=1)
        else:
            ctx = h[:, -1]
        ctx = ctx.reshape(b, areas, channels, -1)
        region = torch.tanh(self.region(static))[None, :, None, :].expand(b, -1, channels, -1)
        category = self.category.weight[None, None, :, :].expand(b, areas, -1, -1)
        calendar = cal[:, None, None, :].expand(-1, areas, channels, -1)
        return F.softplus(self.head(torch.cat((ctx, region, category, calendar), dim=-1))
                          .squeeze(-1)).add(1e-6)

    @torch.no_grad()
    def predict_days(self, wd, day_indices, graphs=None):
        self.eval()
        device = next(self.parameters()).device
        if not len(day_indices):
            return np.empty((0, wd.static.shape[0], wd.n_categories), dtype=np.float32)
        preds = []
        for start in range(0, len(day_indices), 8):
            idx = day_indices[start:start + 8]
            batch = wd.batch(idx)
            inputs = (torch.from_numpy(batch[k]).to(device) for k in ("dyn", "static", "cal"))
            cat_win = torch.from_numpy(wd.batch_cat(idx)).to(device)
            preds.append(self(*inputs, graphs=graphs, cat_win=cat_win).cpu().numpy())
        return np.concatenate(preds)
