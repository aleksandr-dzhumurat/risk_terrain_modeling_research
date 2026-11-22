"""Step 4: static OSM context per H3 cell → static_features.parquet, and the final (non-empty) cells.parquet.

Feature blocks (plan §4):
  poi_<group>_k{0,1,2}   POI counts in the cell and its k-rings (Routine-Activity groups, §4.2)
  poi_entropy            POI diversity (mixed use)
  road_len_<class>       road length in the cell by class, metres
  n_buildings, bld_area, bld_area_mean, bld_coverage
  lu_<class>             land-use share of the cell area
  water_share, waterway_len   surface water share / stream-channel length (periphery boundaries)
  bc_max, bc_mean        approximate betweenness of drive-network nodes (sampled sources)
  n_intersections        drive-network nodes of degree ≥ 3
Counts/lengths/areas are log1p-transformed. Cells with no buildings and no roads (desert, hills, sea) are
dropped from the final grid.
"""
from __future__ import annotations

import time

import geopandas as gpd
import h3
import igraph as ig
import numpy as np
import pandas as pd
import polars as pl
from pyrosm import OSM
from shapely.geometry import Polygon

from .common import cfg, kring_matrix, log, osm_pbf, path

UTM = 32718

# ordered: first match wins (plan §4.2)
POI_GROUPS = {
    "nightlife":    {"amenity": ["bar", "pub", "nightclub", "casino", "stripclub"]},
    "food":         {"amenity": ["restaurant", "fast_food", "cafe", "food_court"]},
    "alcohol_shop": {"shop": ["alcohol", "kiosk", "convenience"]},
    "retail":       {"shop": ["supermarket", "mall", "clothes", "mobile_phone", "electronics", "department_store"]},
    "market":       {"amenity": ["marketplace"]},
    "atm_bank":     {"amenity": ["atm", "bank", "bureau_de_change"]},
    "transit":     {"amenity": ["bus_station"], "public_transport": ["station", "platform", "stop_position"],
                     "highway": ["bus_stop"], "railway": ["station"]},   # + railway=station (Línea 1 / Metropolitano)
    "school":      {"amenity": ["school", "university", "college", "kindergarten"]},
    "health":      {"amenity": ["hospital", "clinic", "pharmacy", "doctors"], "shop": ["chemist"]},
    "police":      {"amenity": ["police"]},
    "worship":     {"amenity": ["place_of_worship"]},
    "parking":     {"amenity": ["parking", "parking_entrance"]},
    "fuel":        {"amenity": ["fuel"]},
    "hotel":       {"tourism": ["hotel", "hostel", "guest_house", "motel"]},
    "park":        {"leisure": ["park", "playground", "pitch", "sports_centre", "fitness_centre",
                                "swimming_pool"]},   # sports incl. pools: mapped also on the periphery
    "office":      {"office": None},       # None = any value
    "shop_other":   {"shop": None},
}
PYROSM_FILTER = {"amenity": True, "shop": True, "tourism": True, "leisure": True,
                 "public_transport": True, "office": True, "highway": ["bus_stop"],
                 "railway": ["station"]}

ROAD_CLASSES = {
    "major": ["motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link"],
    "secondary": ["secondary", "secondary_link", "tertiary", "tertiary_link"],
    "residential": ["residential", "living_street", "unclassified", "road"],
    "service": ["service"],
    "pedestrian": ["footway", "pedestrian", "path", "steps", "cycleway"],
    "track": ["track"],
}
LANDUSE_CLASSES = {
    "residential": ["residential"], "commercial": ["commercial", "retail"], "industrial": ["industrial"],
    "green": ["grass", "forest", "meadow", "recreation_ground", "village_green"],
    "farm": ["farmland", "farmyard", "orchard", "greenhouse_horticulture"],
    "construction": ["construction", "brownfield", "greenfield"],
    # periphery landmarks (large, well-mapped objects on the outskirts)
    "cemetery": ["cemetery"], "quarry": ["quarry"], "landfill": ["landfill"], "military": ["military"],
}


def _hexes(cells: list[str]) -> gpd.GeoDataFrame:
    polys = [Polygon([(lng, lat) for lat, lng in h3.cell_to_boundary(c)]) for c in cells]
    return gpd.GeoDataFrame({"cell": cells}, geometry=polys, crs=4326).to_crs(UTM)


def _to_cell(geoms: gpd.GeoSeries, res: int) -> np.ndarray:
    pts = geoms.to_crs(4326)
    return np.array([h3.latlng_to_cell(y, x, res) for x, y in zip(pts.x, pts.y)])


def poi_block(osm: OSM, cells: list[str], res: int) -> pd.DataFrame:
    pois = osm.get_pois(custom_filter=PYROSM_FILTER)
    group = pd.Series(pd.NA, index=pois.index, dtype="object")
    for g, rule in POI_GROUPS.items():
        for key, vals in rule.items():
            if key not in pois:
                continue
            m = pois[key].notna() if vals is None else pois[key].isin(vals)
            group = group.mask(group.isna() & m, g)
    pois = pois.assign(group=group.fillna("other"))
    pts = pois.to_crs(UTM).geometry.representative_point()
    pois["cell"] = _to_cell(gpd.GeoSeries(pts, crs=UTM), res)
    log.info("osm: %d POIs, groups: %s", len(pois), pois["group"].value_counts().to_dict())

    cnt = (pois.groupby(["cell", "group"]).size().unstack(fill_value=0)
           .reindex(index=cells, columns=list(POI_GROUPS) + ["other"], fill_value=0).astype(np.float32))
    blocks = [cnt.add_prefix("poi_").add_suffix("_k0")]
    for k in cfg()["poi_radii_k"]:
        if k == 0:
            continue
        a = kring_matrix(cells, k)
        blocks.append(pd.DataFrame(a @ cnt.values, index=cells, columns=cnt.columns).add_prefix("poi_")
                      .add_suffix(f"_k{k}"))
    out = pd.concat(blocks, axis=1)
    p = cnt.div(cnt.sum(1).replace(0, np.nan), axis=0)
    out["poi_total_k0"] = cnt.sum(1)
    out["poi_entropy"] = (-(p * np.log(p)).sum(1)).fillna(0)
    return out


def road_block(osm: OSM, hexes: gpd.GeoDataFrame) -> pd.DataFrame:
    roads = osm.get_network(network_type="all")[["highway", "geometry"]].to_crs(UTM)
    cls = {v: c for c, vs in ROAD_CLASSES.items() for v in vs}
    roads["cls"] = roads["highway"].astype(str).str.split(";").str[0].map(cls).fillna("other")
    inter = gpd.overlay(roads, hexes, how="intersection", keep_geom_type=True)
    inter["len"] = inter.length
    feat = inter.pivot_table(index="cell", columns="cls", values="len", aggfunc="sum", fill_value=0)
    feat = feat.reindex(index=hexes["cell"], columns=list(ROAD_CLASSES) + ["other"], fill_value=0)
    feat = feat.add_prefix("road_len_")
    feat["road_len"] = feat.sum(1)
    return feat


def building_block(osm: OSM, hexes: gpd.GeoDataFrame, res: int) -> pd.DataFrame:
    b = osm.get_buildings()[["geometry"]].to_crs(UTM)
    b = b[b.geometry.notna() & b.geom_type.isin(["Polygon", "MultiPolygon"])]
    b["area"] = b.area
    b["cell"] = _to_cell(gpd.GeoSeries(b.geometry.centroid, crs=UTM), res)
    feat = b.groupby("cell").agg(n_buildings=("area", "size"), bld_area=("area", "sum"),
                                 bld_area_mean=("area", "mean")).reindex(hexes["cell"], fill_value=0)
    feat["bld_coverage"] = (feat["bld_area"] / hexes.set_index("cell").area).clip(0, 1)
    log.info("osm: %d buildings", len(b))
    return feat


def landuse_block(osm: OSM, hexes: gpd.GeoDataFrame) -> pd.DataFrame:
    lu = osm.get_landuse()[["landuse", "geometry"]].to_crs(UTM)
    cls = {v: c for c, vs in LANDUSE_CLASSES.items() for v in vs}
    lu["cls"] = lu["landuse"].map(cls)
    lu = lu[lu["cls"].notna() & lu.geom_type.isin(["Polygon", "MultiPolygon"])]
    lu["geometry"] = lu.geometry.make_valid()
    inter = gpd.overlay(lu[["cls", "geometry"]], hexes, how="intersection", keep_geom_type=True)
    inter["a"] = inter.area
    feat = inter.pivot_table(index="cell", columns="cls", values="a", aggfunc="sum", fill_value=0)
    feat = feat.reindex(index=hexes["cell"], columns=list(LANDUSE_CLASSES), fill_value=0)
    return (feat.div(hexes.set_index("cell").area, axis=0)).clip(0, 1).add_prefix("lu_")


def water_block(osm: OSM, hexes: gpd.GeoDataFrame) -> pd.DataFrame:
    """Surface water: `water_share` = natural=water/wetland polygon share of the cell area,
    `waterway_len` = length of waterway (stream/canal/river) lines inside the cell. Rivers and
    canals structure crime geography and are among the few well-mapped features on the periphery."""
    w = osm.get_pois(custom_filter={"natural": ["water", "wetland"], "waterway": True})[["geometry"]].to_crs(UTM)
    area = hexes.set_index("cell").area
    feat = pd.DataFrame({"water_share": 0.0, "waterway_len": 0.0}, index=hexes["cell"])
    polys = w[w.geom_type.isin(["Polygon", "MultiPolygon"])].assign(kind="w")
    lines = w[w.geom_type.isin(["LineString", "MultiLineString"])].assign(kind="w")
    if len(polys):
        polys["geometry"] = polys.geometry.make_valid()
        inter = gpd.overlay(polys[["kind", "geometry"]], hexes, how="intersection", keep_geom_type=True)
        a = inter.assign(a=inter.area).groupby("cell")["a"].sum()
        feat.loc[a.index, "water_share"] = (a / area).clip(0, 1)
    if len(lines):
        inter = gpd.overlay(lines[["kind", "geometry"]], hexes, how="intersection", keep_geom_type=True)
        ln = inter.assign(l=inter.length).groupby("cell")["l"].sum()
        feat.loc[ln.index, "waterway_len"] = ln
    return feat


def centrality_block(osm: OSM, cells: list[str], res: int) -> pd.DataFrame:
    """Approximate betweenness on the drive network (plan §4.5) with igraph and sampled sources."""
    nodes, edges = osm.get_network(network_type="driving", nodes=True)
    ids = nodes["id"].to_numpy()
    pos = {v: i for i, v in enumerate(ids)}
    e = edges[edges["u"].isin(pos) & edges["v"].isin(pos)]
    g = ig.Graph(n=len(ids), edges=list(zip(e["u"].map(pos), e["v"].map(pos))), directed=False)
    g.es["w"] = e["length"].astype(float).to_numpy()
    g.simplify(combine_edges="min")
    rng = np.random.default_rng(cfg()["seed"])
    n_src = min(cfg()["centrality_sources"], g.vcount())
    src = rng.choice(g.vcount(), n_src, replace=False).tolist()
    t = time.perf_counter()
    # igraph allows a source subset or a cutoff, not both: sampled sources, global paths
    bc = np.asarray(g.betweenness(directed=False, weights="w", sources=src, targets=None), dtype=float)
    bc *= g.vcount() / n_src                                  # scale sampled estimate to all sources
    log.info("osm: betweenness on %d nodes / %d edges, %d sources in %.0fs",
             g.vcount(), g.ecount(), n_src, time.perf_counter() - t)
    deg = np.asarray(g.degree())
    df = pd.DataFrame({"cell": [h3.latlng_to_cell(a, b, res) for a, b in zip(nodes["lat"], nodes["lon"])],
                       "bc": bc, "inter": (deg >= 3).astype(np.int32)})
    return (df.groupby("cell").agg(bc_max=("bc", "max"), bc_mean=("bc", "mean"), n_intersections=("inter", "sum"))
            .reindex(cells, fill_value=0))


def run() -> None:
    res = cfg()["h3_res"]
    cells_all = pl.read_parquet(path("cells_all.parquet"))
    cells = cells_all["cell"].to_list()
    osm = OSM(str(osm_pbf()))
    hexes = _hexes(cells)

    t = time.perf_counter()
    blocks = {}
    for name, fn in [("poi", lambda: poi_block(osm, cells, res)), ("road", lambda: road_block(osm, hexes)),
                     ("building", lambda: building_block(osm, hexes, res)), ("landuse", lambda: landuse_block(osm, hexes)),
                     ("water", lambda: water_block(osm, hexes)),
                     ("centrality", lambda: centrality_block(osm, cells, res))]:
        blocks[name] = fn()
        blocks[name].index = cells
        log.info("osm: %s block %s  (%.0fs)", name, blocks[name].shape, time.perf_counter() - t)
    static = pd.concat(blocks.values(), axis=1).fillna(0).astype(np.float32)

    keep = (static["n_buildings"] > 0) | (static["road_len"] > 0)
    shares = [c for c in static.columns if c.startswith("lu_") or c in ("bld_coverage", "poi_entropy",
                                                                        "water_share")]
    logged = static.drop(columns=shares).pipe(np.log1p).join(static[shares])[static.columns]
    logged = logged[keep.values]

    cells_all.filter(pl.Series(keep.values)).write_parquet(path("cells.parquet"))
    pl.from_pandas(logged.reset_index(names="cell")).write_parquet(path("static_features.parquet"))
    log.info("osm: %d / %d cells kept (non-empty), %d static features", int(keep.sum()), len(cells), logged.shape[1])
