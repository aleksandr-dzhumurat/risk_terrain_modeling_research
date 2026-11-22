"""Step 5: cell graph → A_adj.npz, A_road.npz, A_sim.npz (rows/cols in cells.parquet order).

  adj   H3 neighbours (grid_disk 1, 6 per cell)
  road  drive-network length crossing between two neighbouring cells (rivers/highways cut plain adjacency)
  sim   kNN (cosine) on standardised static OSM features: functionally similar areas
"""
from __future__ import annotations

import h3
import numpy as np
import polars as pl
import scipy.sparse as sp
from pyrosm import OSM
from sklearn.neighbors import NearestNeighbors

from .common import cfg, kring_matrix, log, osm_pbf, path


def road_adjacency(cells: list[str], res: int) -> sp.csr_matrix:
    idx = {c: i for i, c in enumerate(cells)}
    nodes, edges = OSM(str(osm_pbf())).get_network(network_type="driving", nodes=True)
    node_cell = dict(zip(nodes["id"], (h3.latlng_to_cell(a, b, res) for a, b in zip(nodes["lat"], nodes["lon"]))))
    r, c, w = [], [], []
    for u, v, length in zip(edges["u"], edges["v"], edges["length"]):
        cu, cv = node_cell.get(u), node_cell.get(v)
        if cu is None or cv is None or cu == cv or cu not in idx or cv not in idx:
            continue
        if not h3.are_neighbor_cells(cu, cv):
            continue
        r += [idx[cu], idx[cv]]
        c += [idx[cv], idx[cu]]
        w += [float(length)] * 2
    n = len(cells)
    return sp.coo_matrix((w, (r, c)), shape=(n, n)).tocsr()   # duplicates are summed


def similarity_knn(static: np.ndarray, k: int) -> sp.csr_matrix:
    x = (static - static.mean(0)) / (static.std(0) + 1e-6)
    nn = NearestNeighbors(n_neighbors=k + 1, metric="cosine").fit(x)
    dist, nbr = nn.kneighbors(x)
    n = len(x)
    rows = np.repeat(np.arange(n), k)
    cols = nbr[:, 1:].ravel()
    w = np.clip(1 - dist[:, 1:].ravel(), 0, None)
    a = sp.coo_matrix((w, (rows, cols)), shape=(n, n)).tocsr()
    return a.maximum(a.T).tocsr()                               # symmetric


def run() -> None:
    res = cfg()["h3_res"]
    cells = pl.read_parquet(path("cells.parquet"))["cell"].to_list()
    static = pl.read_parquet(path("static_features.parquet"))
    assert static["cell"].to_list() == cells, "static features and cells out of order"

    a_adj = kring_matrix(cells, 1, include_self=False)
    a_road = road_adjacency(cells, res)
    a_sim = similarity_knn(static.drop("cell").to_numpy(), cfg()["sim_knn"])
    for name, a in [("A_adj", a_adj), ("A_road", a_road), ("A_sim", a_sim)]:
        sp.save_npz(path(f"{name}.npz"), a)
    road_cover = (a_road > 0).multiply(a_adj).nnz / max(a_adj.nnz, 1)
    log.info("graph: %d nodes; adj %d edges, road %d (%.0f%% of adj pairs), sim %d",
             len(cells), a_adj.nnz, a_road.nnz, 100 * road_cover, a_sim.nnz)
