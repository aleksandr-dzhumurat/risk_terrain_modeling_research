"""Phase 2 feature kernels (spec §3.3–§3.4): near-repeat event kernels, SSRS risk fields,
road-network cell distances. All strictly causal: features for day d use events with day < d.

Distances: Euclidean over a local metric grid (cos-lat corrected); p2 uses the road network
from the OSM snapshot — nodes mapped to H3, multi-source Dijkstra with a 5 km cutoff,
cell-to-cell distance = min over node pairs (bounded approximation, snap/coverage QC logged).
"""
from __future__ import annotations

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.sparse.csgraph import dijkstra

from ...common import OSM_BRONZE, cfg, date, log, path
from ...osm_features import PYROSM_FILTER
from ..categories import CHANNELS
from .. import spath

KM = 111.32                                            # ~km per degree latitude
CEN = (-12.05, -77.05)                                  # Lima centre for the local metric grid
COSLAT = float(np.cos(np.radians(abs(CEN[0]))))


def _cells() -> list:
    return pl.read_parquet(path("cells.parquet"))["cell"].to_list()


def load_events() -> pl.DataFrame:
    """Located, in-range, exclude-filtered events: day index, local-metric coords, channel id."""
    import h3
    ev = pl.read_parquet(path("crimes_clean.parquet"))
    ev = ev.filter(~pl.col("categoria").is_in(cfg()["stshn_exclude_categories"]))
    idx = {c: i for i, c in enumerate(_cells())}
    from ..categories import channel
    ev = ev.with_columns(
        day=(pl.col("date") - date("data_start")).dt.total_days().cast(pl.Int32),
        cx=(pl.col("longitud") - CEN[1]) * COSLAT * KM,
        cy=(pl.col("latitud") - CEN[0]) * KM,
        chan=pl.col("modalidad_hecho").map_elements(channel, return_dtype=pl.String)
        .replace_strict({ch: i for i, ch in enumerate(CHANNELS)},
                        default=len(CHANNELS) - 1, return_dtype=pl.Int32))
    ev = ev.filter(pl.col("day").is_not_null() & pl.col("cell").is_in(idx))
    ev = ev.with_columns(cell_idx=pl.col("cell").replace_strict(idx, return_dtype=pl.Int64))
    return ev.select("day", "cx", "cy", "chan", "cell_idx")


def cell_grid() -> tuple[np.ndarray, cKDTree]:
    """Local-metric centroids of the study cells + KDTree."""
    import h3
    latlon = np.array([h3.cell_to_latlng(c) for c in _cells()])
    pts = np.stack([(latlon[:, 1] - CEN[1]) * COSLAT * KM, (latlon[:, 0] - CEN[0]) * KM], 1)
    return pts, cKDTree(pts)


def near_repeat(tau_d: float, sigma_km: float, horizon: int = 90, cut_sigma: float = 3.0) -> np.ndarray:
    """NR(i,d) = Σ_{e: d-horizon ≤ t_e < d} exp(-(d-t_e)/τ)·exp(-dist(i,e)/σ).
    Vectorised; chunked over events to bound memory. Returns [D, R] float32."""
    ev = load_events()
    days, coords = ev["day"].to_numpy(), np.stack([ev["cx"].to_numpy(), ev["cy"].to_numpy()], 1)
    pts, _ = cell_grid()
    D = (date("data_end") - date("data_start")).days + 1
    R = pts.shape[0]
    nr = np.zeros((D, R), np.float32)
    lim = cut_sigma * sigma_km
    ev_order = np.argsort(days)
    days_s, coords_s = days[ev_order], coords[ev_order]
    for d in range(D):
        lo = np.searchsorted(days_s, d - horizon, "left")
        hi = np.searchsorted(days_s, d, "left")          # strictly < d
        if hi <= lo:
            continue
        c, t = coords_s[lo:hi], days_s[lo:hi]
        tw = np.exp(-(d - t) / tau_d).astype(np.float32)
        for s in range(0, len(c), 512):
            cs, ts = c[s:s + 512], tw[s:s + 512]
            dist = np.linalg.norm(pts[None] - cs[:, None], axis=2)      # [chunk, R]
            nr[d] += (np.exp(-dist / sigma_km) * (dist < lim) * ts[:, None]).sum(0).astype(np.float32)
    return nr


def road_cell_distances(max_km: float = 5.0, cache: str = "road_cell_dist.npz") -> np.ndarray:
    """Cell-to-cell road distances [R, R] km from the frozen drive-network snapshot.
    Nodes → nearest H3 cell; multi-source Dijkstra per cell with cutoff; entries beyond the
    cutoff are +inf (network_unreachable), kept as a separate status by callers."""
    import h3
    from pyrosm import OSM
    f = path(cache)
    if f.exists():
        return sp.load_npz(f).toarray().astype(np.float32)
    osm = OSM(sorted(OSM_BRONZE.glob("snapshot=*/lima.osm.pbf"))[-1])
    net = osm.get_network("driving")                     # edges with `length` in metres
    log.info("phase2 road graph: %d edges", len(net))
    # This pyrosm version exposes no u/v node ids: split each edge polyline into consecutive
    # segments; a node IS its (lon, lat) tuple (shared coordinate = shared OSM node in practice).
    # Documented approximation; segment lengths split proportionally to geodesic segment length.
    pts, tree = cell_grid()
    node_pos: dict[tuple, int] = {}
    segs: list[tuple[int, int, float]] = []

    def nid(xy: tuple) -> int:
        if xy not in node_pos:
            node_pos[xy] = len(node_pos)
        return node_pos[xy]

    for k in range(len(net)):
        cs = net.geometry.iloc[k].coords
        total = sum(np.hypot(cs[i + 1][0] - cs[i][0], cs[i + 1][1] - cs[i][1])
                    for i in range(len(cs) - 1)) or 1.0
        L = float(net["length"].iloc[k])
        for i in range(len(cs) - 1):
            a, b = nid(cs[i]), nid(cs[i + 1])
            frac = (np.hypot(cs[i + 1][0] - cs[i][0], cs[i + 1][1] - cs[i][1])) / total
            segs.append((a, b, max(L * frac, 0.1)))
        if k % 20000 == 0:
            log.info("phase2 road graph: %d/%d edges parsed", k, len(net))
    node_ids = np.arange(len(node_pos))
    xy = np.array(list(node_pos))
    npts = np.stack([(xy[:, 0] - CEN[1]) * COSLAT * KM, (xy[:, 1] - CEN[0]) * KM], 1)
    node_cell = tree.query(npts)[1]                      # nearest cell index per node
    snap_km = np.linalg.norm(npts - pts[node_cell], axis=1)
    log.info("phase2 road graph: %d nodes, %d segments", len(node_pos), len(segs))
    R = pts.shape[0]
    # node-level sparse graph with metre lengths over coordinate nodes
    su = np.array([s[0] for s in segs], np.int32)
    sv = np.array([s[1] for s in segs], np.int32)
    sw = np.array([s[2] for s in segs], np.float64)
    n_nodes = len(node_pos)
    G = sp.coo_matrix((sw, (su, sv)), shape=(n_nodes, n_nodes)).tocsr()
    G = G.maximum(G.T)                                             # undirected
    D = np.full((R, R), np.inf, np.float32)
    # per-cell multi-source dijkstra over the node graph, then min over target-cell nodes
    cell_nodes = [np.where(node_cell == i)[0] for i in range(R)]
    for i in range(R):
        if len(cell_nodes[i]) == 0:
            continue
        dist = dijkstra(G, directed=False, indices=cell_nodes[i], limit=max_km * 1000.0,
                        min_only=True)
        d_cells = np.full(R, np.inf, np.float64)      # min over each cell's own nodes
        np.minimum.at(d_cells, node_cell, dist)
        ok = np.isfinite(d_cells)
        D[i, ok] = (d_cells[ok] / 1000.0).astype(np.float32)
        if i % 400 == 0:
            log.info("phase2 road distances: %d/%d cells", i, R)
    sp.save_npz(f, sp.csr_matrix(D))
    qc = {"mean_snap_km": float(snap_km.mean()), "p95_snap_km": float(np.quantile(snap_km, .95)),
          "nodes": int(n_nodes), "edges": int(len(net)),
          "nodes_far_from_cell": int((snap_km > 2.0).sum()), "max_km": max_km}
    from .. import save_json as _sj
    _sj(qc, spath("road_dist_qc.json"))
    log.info("phase2 road QC: %s", qc)
    return D


def ssrs_fields(bandwidths_km=(0.25, 0.5, 1.0, 2.0)) -> pl.DataFrame:
    """SSRS(i) per POI group per bandwidth (spec §3.3): SSRS = Σ_{p∈group} exp(-d²/2b²).
    Static fields from the frozen POI snapshot; keyed h3_cell + group + bandwidth."""
    import h3
    from pyrosm import OSM
    f = spath("ssrs_fields.parquet")
    if f.exists():
        return pl.read_parquet(f)
    osm = OSM(sorted(OSM_BRONZE.glob("snapshot=*/lima.osm.pbf"))[-1])
    pois = osm.get_pois(custom_filter=PYROSM_FILTER)
    lat_np = pois.geometry.representative_point().y.to_numpy()
    lon_np = pois.geometry.representative_point().x.to_numpy()
    pts, _ = cell_grid()
    pcoords = np.stack([(lon_np - CEN[1]) * COSLAT * KM, (lat_np - CEN[0]) * KM], 1)
    # group assignment mirrors POI_GROUPS first-match (osm_features.py); default = other
    from ...osm_features import POI_GROUPS
    order = list(POI_GROUPS)
    other_i = order.index("shop_other") if "shop_other" in order else len(order) - 1
    grp = np.full(len(pois), other_i, np.int32)
    for gi, name in enumerate(order):
        if gi == other_i:
            continue
        rule = POI_GROUPS[name]
        m = np.zeros(len(pois), bool)
        for k, vals in rule.items():
            if k not in pois.columns:
                continue
            col = pois[k]
            m |= (col.notnull() if vals is None else col.isin(list(vals))).to_numpy()
        grp[m] = gi
    cells = _cells()
    rows: dict = {"h3_cell": [], "group": [], "bw": [], "ssrs": []}
    for bw in bandwidths_km:
        for gi, name in enumerate(order):
            sel = grp == gi
            if sel.sum() == 0:
                continue
            pc = pcoords[sel]
            # chunked Gaussian accumulation
            val = np.zeros(len(cells), np.float32)
            for s in range(0, len(pc), 512):
                d = np.linalg.norm(pts[None] - pc[s:s + 512, None], axis=2)
                val += np.exp(-0.5 * (d / bw) ** 2).sum(0).astype(np.float32)
            rows["h3_cell"] += cells
            rows["group"] += [name] * len(cells)
            rows["bw"] += [bw] * len(cells)
            rows["ssrs"] += val.tolist()
    df = pl.DataFrame(rows)
    df.write_parquet(f)
    return df
