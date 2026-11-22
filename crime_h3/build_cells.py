"""Step 3: H3 grid over the Lima province boundary (taken from OSM, admin_level 6).

Writes cells_all.parquet (every cell in the boundary) and boundary.geojson. The OSM step later drops
empty cells (no buildings and no roads) and writes the final cells.parquet.
"""
from __future__ import annotations

import h3
import polars as pl
from pyrosm import OSM

from .common import cfg, log, osm_pbf, path


def lima_boundary():
    b = OSM(str(osm_pbf())).get_boundaries(boundary_type="administrative")
    sel = b[(b["name"] == cfg()["boundary_name"]) & (b["admin_level"] == cfg()["boundary_admin_level"])]
    if len(sel) != 1:
        raise SystemExit(f"Expected one boundary {cfg()['boundary_name']!r}, got {len(sel)}")
    return sel


def run() -> None:
    res = cfg()["h3_res"]
    gdf = lima_boundary()
    geom = gdf.geometry.iloc[0]
    gdf[["name", "admin_level", "geometry"]].to_file(path("boundary.geojson"), driver="GeoJSON")

    polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
    cells: set[str] = set()
    for p in polys:
        cells |= set(h3.geo_to_cells(p.__geo_interface__, res))
    cells_sorted = sorted(cells)
    lat, lon = zip(*(h3.cell_to_latlng(c) for c in cells_sorted))
    df = pl.DataFrame({"cell": cells_sorted, "lat": lat, "lon": lon,
                       "parent": [h3.cell_to_parent(c, cfg()["spatial_holdout_res"]) for c in cells_sorted]})
    df.write_parquet(path("cells_all.parquet"))
    area_km2 = len(df) * h3.average_hexagon_area(res, unit="km^2")
    log.info("cells: %d res-%d cells in %s boundary (~%.0f km²)", len(df), res, cfg()["boundary_name"], area_km2)
