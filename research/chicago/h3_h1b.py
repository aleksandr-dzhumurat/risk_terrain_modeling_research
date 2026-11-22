"""H3 H1b: chunked top-k graph selection and sparse learned message passing."""
from __future__ import annotations

import argparse
from functools import partial
import logging
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .h3_h1 import H3WaveNet, run, verify_run
from .models.graphs import graph_mm
from .models.mtgnn import MTGNN

TOPK, CHUNK, DIM = 8, 256, 10
MODES = ("learned", "h3", "self")


class TopKGraph(nn.Module):
    def __init__(self, n_nodes, kind, *, k=TOPK, chunk=CHUNK):
        super().__init__()
        if kind not in ("wave", "mtgnn") or n_nodes < 2 or min(k, chunk) < 1:
            raise ValueError("invalid learned support configuration")
        self.k, self.chunk, self.kind = min(k, n_nodes - 1), chunk, kind
        self.a = nn.Parameter(torch.randn(n_nodes, DIM) * .05)
        self.b = nn.Parameter(torch.randn(n_nodes, DIM) * .05)
        if kind == "mtgnn":
            self.a_proj = nn.Linear(DIM, DIM)
            self.b_proj = nn.Linear(DIM, DIM)

    def forward(self):
        a, b = self.a, self.b
        if self.kind == "mtgnn":
            a, b = torch.tanh(3 * self.a_proj(a)), torch.tanh(3 * self.b_proj(b))
        n = len(a)
        with torch.no_grad():
            parts = []
            for start in range(0, n, self.chunk):
                q, r = a[start:start+self.chunk], b[start:start+self.chunk]
                score = q @ b.T
                if self.kind == "mtgnn":
                    score = score - r @ a.T
                row = torch.arange(len(q), device=a.device)
                score[row, start + row] = -torch.inf
                # Rank pre-ReLU scores to resolve the zero-score plateau by raw affinity.
                parts.append(score.topk(self.k, dim=1).indices)
            src = torch.cat(parts)
        logits = (a[:, None] * b[src]).sum(-1)
        if self.kind == "mtgnn":
            logits = logits - (b[:, None] * a[src]).sum(-1)
            w = torch.tanh(3 * logits).relu()
            total = w.sum(1, keepdim=True)
            weights = torch.where(total > 0, w / total.clamp_min(1e-12), 1. / self.k)
        else:
            weights = logits.relu().softmax(dim=1)
        return src, weights


def learned_message(x, src, weights):
    return (x[:, src, :] * weights[None, :, :, None]).sum(2)


class WaveTopK(H3WaveNet):
    def __init__(self, *args, learn, n_nodes, **kwargs):
        super().__init__(*args, **kwargs, channels=16, adaptive=False)
        if learn:
            self.graph_learner = TopKGraph(n_nodes, "wave")
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn, static, cal, graphs=None):
        if hasattr(self, "graph_learner"):
            src, weights = self.graph_learner()
            graphs = {"supports": (partial(learned_message, src=src, weights=weights),)}
        return super().forward(dyn, static, cal, graphs)


class MTGNNTopK(MTGNN):
    """Fixed and learned arms share inception/mix-hop and post-graph readout."""
    def __init__(self, *args, learn, n_nodes, **kwargs):
        super().__init__(*args, **kwargs, channels=16, learn_graph=False, mix_depth=3)
        if learn:
            self.graph_learner = TopKGraph(n_nodes, "mtgnn")
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn, static, cal, graphs=None):
        b, _, a, _ = dyn.shape
        x = self.start(dyn).permute(0, 3, 2, 1)
        if hasattr(self, "graph_learner"):
            src, weights = self.graph_learner()
            support = partial(learned_message, src=src, weights=weights)
        else:
            support = graphs["supports"][0]
        skip = 0
        for temp, mix, norm in zip(self.temporal, self.graphs, self.norms):
            r = temp(x)
            root = r[..., -1].transpose(1, 2)
            h, terms = root, [root]
            for _ in range(mix.depth):
                # Each support is row stochastic, so normalize (A + I) by 2.
                h = mix.alpha * root + (1 - mix.alpha) * .5 * (h + graph_mm(support, h))
                terms.append(h)
            z = mix.linear(torch.cat(terms, dim=-1))
            x = F.relu(norm((r + z.transpose(1, 2).unsqueeze(-1)).permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
            skip = skip + x[..., -1].transpose(1, 2)
        features = torch.cat((F.relu(skip), static.expand(b, -1, -1), cal[:, None].expand(-1, a, -1)), dim=-1)
        return F.softplus(self.head(features).squeeze(-1)).add(1e-6)


BUILDERS = {"gwnet_adaptive": WaveTopK, "mtgnn": MTGNNTopK}


def export_graph(model, directory):
    model.eval()
    with torch.no_grad():
        src, weights = model.graph_learner()
    np.savez_compressed(directory / "learned_edges.npz", src=src.cpu().numpy(), weights=weights.cpu().numpy())


def verify_h1b(out, folder):
    verify_run(out, folder, builders=BUILDERS, modes=MODES)
    for family in BUILDERS:
        with np.load(folder / f"chi_h3_{family}_learned/learned_edges.npz") as f:
            src, w = f["src"], f["weights"]
            if (src.shape != (2848, TOPK) or w.shape != src.shape or not ((src >= 0) & (src < len(src))).all()
                    or np.any(src == np.arange(len(src))[:, None]) or np.any(np.diff(np.sort(src, axis=1), axis=1) == 0)
                    or not np.isfinite(w).all() or np.any(w < 0)):
                raise ValueError(f"invalid learned graph for {family}")
            np.testing.assert_allclose(w.sum(1), 1, atol=1e-6)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/chicago"))
    parser.add_argument("--verify", type=Path)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = parser.parse_args()
    if args.verify:
        verify_h1b(args.out.resolve(), args.verify)
    else:
        run(args.out.resolve(), builders=BUILDERS, modes=MODES, primary="learned", track="geo_h3_h1b",
            title="learned-support architecture matrix (H1b)", learned=True,
            extra_sources=(Path(__file__), Path(__file__).with_name("models") / "mtgnn.py"),
            extra_manifest={"topk": TOPK, "graph_embedding_dim": DIM, "score_row_chunk": CHUNK}, export=export_graph)
