"""`chi_mtgnn` (§6.3, paper #22): MTGNN — learned directed sparse graph,
mix-hop propagation and dilated inception temporal modules.

Author code (references/MTGNN/layer.py): graph_constructor with the
antisymmetric tanh embedding product and top-k mask; mixprop with alpha mixing
over (graph + I) row-normalized. Adaptation: one-step-ahead output on our
window; learned graph vs observed OD (fixed supports), and depth-0 mix-hop
(no propagation) are config-controlled ablations on the same backbone.
"""
from __future__ import annotations

import torch
from torch import nn

from .common import predict_days
from .graphs import LearnedDirectedGraph, MixHopPropagation
from .gru import make_head


class InceptionTemporal(nn.Module):
    """Dilated inception conv (kernels 2 and 3) over time on [B, C, A, T]."""

    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1):
        super().__init__()
        self.kernels = nn.ModuleList(
            [nn.Conv2d(in_ch, out_ch // 2, (1, k), padding=(0, (k - 1) * dilation),
                       dilation=(1, dilation)) for k in (2, 3)])
        self.res = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):  # [B, C, A, T]
        parts = []
        for conv in self.kernels:
            pad = conv.padding[1]
            parts.append(conv(x)[..., : -pad if pad else None])
        return torch.relu(torch.cat(parts, dim=1) + self.res(x))


class MTGNN(nn.Module):
    name = "mtgnn"
    uses_graph = True

    def __init__(self, n_dynamic: int, n_static: int, n_cal: int, hidden: int = 32,
                 channels: int = 32, dilations=(1, 2, 4, 8), learn_graph: bool = True,
                 n_supports: int = 0, mix_depth: int = 3, topk: int = 8, n_areas: int = 77):
        super().__init__()
        self.start = nn.Linear(n_dynamic, channels)
        self.temporal = nn.ModuleList([InceptionTemporal(channels, channels, d) for d in dilations])
        self.graphs = nn.ModuleList([MixHopPropagation(channels, channels, mix_depth)
                                     for _ in dilations])
        self.learn_graph = learn_graph
        self.uses_fixed = n_supports > 0
        if learn_graph:
            self.graph_learner = LearnedDirectedGraph(n_areas, dim=10, k=topk)
        self.norms = nn.ModuleList([nn.LayerNorm(channels) for _ in dilations])
        self.head = make_head(channels, n_static, n_cal)
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn, static, cal, graphs=None):
        b, l, a, f = dyn.shape
        x = self.start(dyn).permute(0, 3, 2, 1)          # [B, C, A, L]
        supports = graphs["supports"] if (graphs and self.uses_fixed) else []
        skip = 0
        for i, (temp, mix, norm) in enumerate(zip(self.temporal, self.graphs, self.norms)):
            r = temp(x)                                  # [B, C, A, L]
            skip = skip + r[:, :, :, -1]                  # [B, C, A]
            h = r[:, :, :, -1].permute(0, 2, 1)           # [B, A, C]
            if self.learn_graph:
                h = mix(h, self.graph_learner())
            else:
                for s in supports:
                    h = mix(h, s)
            x = r + h.permute(0, 2, 1).unsqueeze(-1)     # [B, C, A, L]
            x = norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)  # LayerNorm over channels
            x = torch.relu(x)
        z = torch.relu(skip).permute(0, 2, 1)             # [B, A, C]
        stat = static.unsqueeze(0).expand(b, a, -1)
        c = cal.unsqueeze(1).expand(b, a, -1)
        out = self.head(torch.cat([z, stat, c], dim=-1)).squeeze(-1)
        return nn.functional.softplus(out).add(1e-6)

    predict_days = predict_days
