"""Step 8.1: ST-GNN MVP — static/context MLP + per-step GATv2 over the cell graph + GRU over history."""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn import GATv2Conv


class STCrimeGNN(nn.Module):
    def __init__(self, f_ctx: int, f_dyn: int, d: int = 64, horizon: int = 4, heads: int = 4,
                 n_slot_types: int = 28, dropout: float = 0.1):
        super().__init__()
        self.ctx_enc = nn.Sequential(nn.Linear(f_ctx, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.dyn_enc = nn.Linear(f_dyn, d)
        self.gat = GATv2Conv(2 * d, d // heads, heads=heads, edge_dim=1, dropout=dropout)
        self.gru = nn.GRUCell(d, d)
        self.slot_emb = nn.Embedding(n_slot_types, 16)
        self.head = nn.Sequential(nn.Linear(2 * d + 16, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, horizon))

    def forward(self, x_dyn, ctx, edge_index, edge_weight, slot_type):
        # x_dyn [T, N, Fd], ctx [N, Fc], slot_type [N]
        hs = self.ctx_enc(ctx)
        h = torch.zeros_like(hs)
        ew = edge_weight.unsqueeze(-1)
        for t in range(x_dyn.shape[0]):
            z = torch.cat([self.dyn_enc(x_dyn[t]), hs], -1)
            z = torch.relu(self.gat(z, edge_index, edge_attr=ew))
            h = self.gru(z, h)
        return self.head(torch.cat([h, hs, self.slot_emb(slot_type)], -1))     # logits [N, H]
