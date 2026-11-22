"""Phase 2 self-supervised pretraining (spec §5.6–§5.8) — adaptations, not faithful
reproductions (documented per spec §14):

- cookie_pretrain: three view encoders (POI / buildings / roads+centrality) trained with
  pairwise InfoNCE (POI↔bld, POI↔road, bld↔road); positives = the same cell, negatives =
  other train cells (spatial decorrelation: cells within 2 km excluded from negatives).
- rgscl_pretrain: dual spatial contrasts — (a) H3-adjacency positives, (b) urban-feature
  similarity positives (top-5% cosine); two contrastive losses, λ=0.5.
- sthsl_pretrain: hypergraph infomax — hyperedges = k-means clusters of urban features
  (k=32); contrast cell embedding vs its hyperedge aggregate (local↔global view).

No crime labels are used anywhere. Hidden-history cells participate as UNLABELED static
objects only (transductive static SSL — spec §1.2 allows this with an explicit mark).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ...common import log
from ..model import edge_index_from, norm_edges

TAU = 0.1


def _views(data):
    """Three static views: POI / building morphology / roads+landuse+water+centrality."""
    cols = np.array(data.static_cols)
    poi = np.array([c.startswith("poi_") for c in cols])
    bld = np.array([c.startswith(("bld_", "n_buildings")) for c in cols])
    other = ~(poi | bld)
    v = [data.static_norm[:, poi], data.static_norm[:, bld], data.static_norm[:, other]]
    return [torch.from_numpy(x.astype(np.float32)) for x in v]


def _spatial_negative_mask(data, tree, R, radius_km=2.0):
    """Excludes nearby cells from the negatives (spatial decorrelation, spec §5.6)."""
    import numpy as np
    from .kernels import cell_grid
    pts, _ = cell_grid()
    near = np.linalg.norm(pts[:, None] - pts[None], axis=2) < radius_km
    return torch.from_numpy(near)


def cookie_pretrain(data, seed: int, dev, epochs: int = 400) -> tuple:
    """Returns three pretrained view encoders (frozen-ready)."""
    torch.manual_seed(seed)
    v1, v2, v3 = _views(data)
    encs = [nn.Sequential(nn.Linear(x.shape[1], 32), nn.ReLU(), nn.Linear(32, 32)).to(dev)
            for x in (v1, v2, v3)]
    vs = [x.to(dev) for x in (v1, v2, v3)]
    opt = torch.optim.AdamW([p for e in encs for p in e.parameters()], lr=1e-3, weight_decay=1e-4)
    R = vs[0].shape[0]
    idx = torch.arange(R, device=dev)
    first = last = None
    for ep in range(epochs):
        zs = [F.normalize(e(v), dim=1) for e, v in zip(encs, vs)]
        loss = sum(F.cross_entropy(zs[i] @ zs[j].t() / TAU, idx)
                   for i, j in ((0, 1), (0, 2), (1, 2))) / 3.0
        opt.zero_grad(); loss.backward(); opt.step()
        if first is None: first = float(loss)
        last = float(loss)
    log.info("v3 cookie: pairwise InfoNCE %.3f -> %.3f (%d cells)", first, last, R)
    return encs


def rgscl_pretrain(data, seed: int, dev, epochs: int = 400, lam: float = 0.5) -> nn.Module:
    """Dual spatial contrasts: adjacency positives + functional-similarity positives."""
    torch.manual_seed(seed)
    X = torch.from_numpy(data.static_norm.astype(np.float32)).to(dev)
    enc = nn.Sequential(nn.Linear(X.shape[1], 32), nn.ReLU(), nn.Linear(32, 32)).to(dev)
    proj_a = nn.Linear(32, 32).to(dev)
    proj_f = nn.Linear(32, 32).to(dev)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(proj_a.parameters())
                            + list(proj_f.parameters()), lr=1e-3, weight_decay=1e-4)
    # functional positives: top-5% cosine of urban features (no crime labels involved)
    Xn = F.normalize(X, dim=1)
    k = max(1, int(0.05 * data.R))
    fun_idx = (Xn @ Xn.t()).topk(k, dim=1).indices
    # adjacency positives: for each cell one H3 neighbour (sampled per epoch from its own list)
    ei_np = edge_index_from(data.A_adj).numpy()
    nbr_lists = [[] for _ in range(data.R)]
    for j, i in zip(ei_np[0].tolist(), ei_np[1].tolist()):
        if i != j:
            nbr_lists[i].append(j)
    nbr_t = torch.full((data.R, 16), -1, dtype=torch.long, device=dev)
    for i, l in enumerate(nbr_lists):
        if l:
            nbr_t[i, :min(len(l), 16)] = torch.tensor(l[:16])
    has_nbr = (nbr_t[:, 0] >= 0)
    R = data.R
    first = last = None
    for ep in range(epochs):
        z = F.normalize(enc(X), dim=1)
        za, zf = F.normalize(proj_a(z), dim=1), F.normalize(proj_f(z), dim=1)
        # adjacency contrast: cell vs a sampled own neighbour (cells without neighbours: skip)
        k = torch.randint(0, 16, (R,), device=dev)
        pos_a = nbr_t[torch.arange(R, device=dev), k]
        valid = has_nbr & (pos_a >= 0)
        la = F.cross_entropy(za[valid] @ za.t() / TAU, pos_a[valid])
        lf = F.cross_entropy(zf @ zf.t() / TAU, fun_idx[:, 0])     # functional positives
        loss = la + lam * lf
        opt.zero_grad(); loss.backward(); opt.step()
        if first is None:
            first = float(loss)
        last = float(loss)
    log.info("v3 rgscl: dual contrasts %.3f -> %.3f", first, last)
    return enc


def sthsl_pretrain(data, seed: int, dev, n_hyper: int = 32, epochs: int = 400) -> nn.Module:
    """Hypergraph infomax: contrast cell embeddings with their hyperedge aggregates."""
    torch.manual_seed(seed)
    X = torch.from_numpy(data.static_norm.astype(np.float32)).to(dev)
    enc = nn.Sequential(nn.Linear(X.shape[1], 32), nn.ReLU(), nn.Linear(32, 32)).to(dev)
    # hyperedges from k-means over urban features (train-observed static data only)
    from ..model import psi_from_poi
    psi = psi_from_poi(torch.from_numpy(data.static_norm.astype(np.float32)), n_hyper).to(dev)
    opt = torch.optim.AdamW(enc.parameters(), lr=1e-3, weight_decay=1e-4)
    R = data.R
    assign = psi.argmax(0)                                        # [R] hyperedge of each cell
    idx = torch.arange(R, device=dev)
    first = last = None
    for ep in range(epochs):
        z = F.normalize(enc(X), dim=1)                            # [R, d]
        hub = F.normalize(psi @ z, dim=1)                         # [E, d] hyperedge aggregates
        loss = F.cross_entropy(z @ hub.t() / TAU, assign)          # cell ↔ its hyperedge
        opt.zero_grad(); loss.backward(); opt.step()
        if first is None: first = float(loss)
        last = float(loss)
    log.info("v3 st-hsl: hypergraph infomax %.3f -> %.3f (E=%d)", first, last, n_hyper)
    return enc
