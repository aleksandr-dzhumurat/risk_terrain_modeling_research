"""Shared graph layers for stage-B models (docs/chicago_graph_research.md §6.3).

Reference semantics, verified against the cloned author code:
- DiffusionConv / DCGRU follow references/DCRNN (dual random walk supports,
  Chebyshev-style x_k = 2 P x_{k-1} - x_{k-2}, gate bias starts at 1.0).
- graph learning and mix-hop propagation follow references/MTGNN (layer.py:
  antisymmetric tanh embedding product, top-k mask, alpha-mixprop).
- Chebyshev spectral conv (STGCN) and adaptive adjacency (Graph WaveNet) follow
  the papers; directed OD supports are never passed to the symmetric operator.
All outputs stay nonnegative via the model heads (softplus + eps).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def graph_mm(s, x):
    """Apply [target, source] support to [batch, node, feature]."""
    if callable(s):
        return s(x)
    if s.layout == torch.strided:
        return torch.einsum("nm,bmf->bnf", s, x)
    b, n, f = x.shape
    return torch.sparse.mm(s, x.transpose(0, 1).reshape(n, b * f)).reshape(n, b, f).transpose(0, 1)


def row_normalize(a: np.ndarray | torch.Tensor) -> torch.Tensor:
    t = torch.as_tensor(np.asarray(a, dtype=np.float32))
    return t / torch.clamp(t.sum(-1, keepdim=True), min=1e-9)


class DiffusionConv(nn.Module):
    """DCRNN diffusion convolution over fixed directed supports (row-normalized)."""

    def __init__(self, in_features: int, out_features: int, n_supports: int, max_diffusion: int = 2):
        super().__init__()
        self.k, self.supports = max_diffusion, n_supports
        n_terms = n_supports * max_diffusion + 1
        self.linear = nn.Linear(in_features * n_terms, out_features)

    def forward(self, x: torch.Tensor, supports: torch.Tensor) -> torch.Tensor:
        # x [B, N, F]; supports [S, N, N]
        b, n, f = x.shape
        terms = [x]
        for support in supports:
            x0 = x
            x1 = graph_mm(support, x)
            terms.append(x1)
            for _ in range(2, self.k + 1):
                x2 = 2 * graph_mm(support, x1) - x0
                terms.append(x2)
                x0, x1 = x1, x2
        out = torch.cat(terms, dim=-1)
        return self.linear(out)


class DCGRUCell(nn.Module):
    """Graph-convolution GRU cell; gates computed by diffusion conv (DCRNN)."""

    def __init__(self, input_size: int, hidden: int, n_supports: int, max_diffusion: int = 2):
        super().__init__()
        self.hidden = hidden
        self.gates = DiffusionConv(input_size + hidden, 2 * hidden, n_supports, max_diffusion)
        self.candidate = DiffusionConv(input_size + hidden, hidden, n_supports, max_diffusion)
        nn.init.constant_(self.gates.linear.bias, 1.0)   # don't reset / don't update at start
        nn.init.constant_(self.candidate.linear.bias, 0.0)

    def forward(self, x, h, supports):
        z = self.gates(torch.cat([x, h], dim=-1), supports)
        r, u = torch.chunk(z, 2, dim=-1)
        r, u = torch.sigmoid(r), torch.sigmoid(u)
        c = torch.tanh(self.candidate(torch.cat([x, r * h], dim=-1), supports))
        return u * h + (1 - u) * c


class FixedGraphConv(nn.Module):
    """Graph WaveNet fixed graph conv: linear over [x, P_s x] for each support."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x, supports):
        terms = [x] + [torch.einsum("nm,bmf->bnf", s, x) for s in supports]
        return self.linear(torch.cat(terms, dim=-1))


class AdaptiveAdjacency(nn.Module):
    """Graph WaveNet adaptive adjacency: softmax(relu(E1 @ E2^T)) per node pair."""

    def __init__(self, n_nodes: int, dim: int = 10):
        super().__init__()
        self.e1 = nn.Parameter(torch.randn(n_nodes, dim) * 0.05)
        self.e2 = nn.Parameter(torch.randn(n_nodes, dim) * 0.05)

    def forward(self) -> torch.Tensor:
        a = torch.relu(self.e1 @ self.e2.T).softmax(dim=-1)
        a = a.clone().fill_diagonal_(0.0)
        return a / torch.clamp(a.sum(-1, keepdim=True), min=1e-9)


class LearnedDirectedGraph(nn.Module):
    """MTGNN graph_constructor: antisymmetric embedding product, top-k mask."""

    def __init__(self, n_nodes: int, dim: int = 10, k: int = 3, alpha: float = 3.0):
        super().__init__()
        self.lin1, self.lin2 = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.emb1 = nn.Parameter(torch.randn(n_nodes, dim) * 0.05)
        self.emb2 = nn.Parameter(torch.randn(n_nodes, dim) * 0.05)
        self.k, self.alpha = k, alpha

    def forward(self) -> torch.Tensor:
        e1 = torch.tanh(self.alpha * self.lin1(self.emb1))
        e2 = torch.tanh(self.alpha * self.lin2(self.emb2))
        a = e1 @ e2.T - e2 @ e1.T
        adj = torch.relu(torch.tanh(self.alpha * a))
        adj = adj.clone().fill_diagonal_(0.0)  # no self loops before top-k
        scores = adj + torch.rand_like(adj) * 0.01
        scores = scores.clone().fill_diagonal_(-1e9)      # never select the diagonal
        _, idx = torch.topk(scores, min(self.k, scores.shape[-1] - 1), dim=-1)
        mask = torch.zeros_like(adj).scatter(-1, idx, 1.0)
        adj = adj * mask
        sums = adj.sum(-1, keepdim=True)
        fallback = mask / torch.clamp(mask.sum(-1, keepdim=True), min=1.0)  # uniform on kept edges
        return torch.where(sums > 0, adj / torch.clamp(sums, min=1e-9), fallback)


class MixHopPropagation(nn.Module):
    """MTGNN mixprop: alpha-mix powers of the (self-looped, row-normalized) graph."""

    def __init__(self, in_features: int, out_features: int, depth: int = 3, alpha: float = 0.05):
        super().__init__()
        self.depth, self.alpha = depth, alpha
        self.linear = nn.Linear((depth + 1) * in_features, out_features)

    def forward(self, x, adj):
        n = adj.shape[-1]
        adj = adj + torch.eye(n, device=x.device, dtype=adj.dtype)
        adj = adj / torch.clamp(adj.sum(-1, keepdim=True), min=1e-9)
        h, out = x, [x]
        for _ in range(self.depth):
            h = self.alpha * x + (1 - self.alpha) * torch.einsum("nm,bmf->bnf", adj, h)
            out.append(h)
        return self.linear(torch.cat(out, dim=-1))


class ChebConv(nn.Module):
    """STGCN Chebyshev spectral conv; requires a symmetric normalized adjacency."""

    def __init__(self, in_features: int, out_features: int, order: int = 3):
        super().__init__()
        self.order = order
        self.linear = nn.Linear(in_features * order, out_features)

    @staticmethod
    def scaled_laplacian(adj: np.ndarray) -> torch.Tensor:
        a = np.asarray(adj, np.float64)
        if not np.allclose(a, a.T):
            raise ValueError("ChebConv requires a symmetric adjacency (plan: directed OD "
                             "must not be passed as the spectral operator)")
        np.fill_diagonal(a, 0.0)
        d = a.sum(1)
        d = np.where(d > 0, d, 1.0)
        l = np.diag(d) - a
        lam = np.linalg.eigvalsh(l).max()
        return torch.tensor((2.0 / max(lam, 1e-9)) * l - np.eye(len(d)), dtype=torch.float32)

    def forward(self, x, lap: torch.Tensor):
        # x [B, N, F]; lap [N, N] = scaled Laplacian. T_k recursion, T_0 = I.
        t0 = x
        t1 = graph_mm(lap, x)
        terms = [t0, t1]
        for _ in range(2, self.order):
            terms.append(2 * graph_mm(lap, terms[-1]) - terms[-2])
        return self.linear(torch.cat(terms, dim=-1))


def gaussian_distance_graph(centroids: np.ndarray, sigma: float | None = None) -> torch.Tensor:
    """CrimeForecaster distance graph: exp(-d^2 / (2 sigma^2)), zero diagonal."""
    c = np.asarray(centroids, np.float64)
    d2 = ((c[:, None, :] - c[None, :, :]) ** 2).sum(-1)
    sigma = sigma or float(np.sqrt(np.median(d2[d2 > 0])))
    a = np.exp(-d2 / (2 * sigma ** 2))
    np.fill_diagonal(a, 0.0)
    return torch.tensor(a, dtype=torch.float32)


def permute_adjacency(adj: np.ndarray, seed: int = 7) -> np.ndarray:
    """Degree-preserving node relabeling for the STGCN permutation control."""
    rng = np.random.default_rng(seed)
    p = rng.permutation(len(adj))
    return adj[np.ix_(p, p)]
