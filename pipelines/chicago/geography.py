"""Geometry and read-only access to the legacy Chicago H3 dataset."""

import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl
from shapely import make_valid
from shapely.geometry import shape


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hex_assign(lat: np.ndarray, lon: np.ndarray, res: int) -> list[str]:
    import h3

    return [h3.latlng_to_cell(float(a), float(o), res) for a, o in zip(lat, lon)]


def hex_area_mapping(events: pl.DataFrame) -> pl.DataFrame:
    """Modal localized area per hex; callers must pass only training events."""
    return (events.group_by("h3_cell", "area_from_point").agg(n=pl.len())
            .sort(["h3_cell", "n", "area_from_point"], descending=[False, True, False])
            .group_by("h3_cell", maintain_order=True).first())


def adjacency(boundaries):
    """Directed rook adjacency (positive shared boundary); exclude corner touches."""
    geoms = {}
    for f in boundaries["features"]:
        p = f["properties"]
        area = int(float(p.get("area_num_1") or p.get("area_numbe") or p.get("area_num")))
        if area in geoms:
            raise ValueError(f"duplicate area geometry {area}")
        geoms[area] = make_valid(shape(f["geometry"]))
    rows = []
    for a in sorted(geoms):
        for b in sorted(geoms):
            if a < b and geoms[a].boundary.intersection(geoms[b].boundary).length > 1e-9:
                rows.extend([(a, b, "shared_boundary"), (b, a, "shared_boundary")])
    return pl.DataFrame(rows, schema={"src_area_id": pl.Int64, "dst_area_id": pl.Int64,
                                      "boundary_relation": pl.String}, orient="row")


def load_geo(out: Path) -> dict:
    gdir = out / "graph_geo"
    manifest = json.loads((gdir / "manifest.json").read_text())
    for name, checksum in manifest["artifacts"].items():
        if digest(gdir / name) != checksum:
            raise ValueError(f"geo artifact changed: {name}; rebuild geo layer")
    hexes = pl.read_parquet(gdir / "hex_index.parquet").sort("hex_index")
    days = pl.read_parquet(gdir / "days.parquet").sort("day_index")
    return {"manifest": manifest, "hexes": hexes, "days": days,
            "X": np.load(gdir / "X.npy"), "adj": np.load(gdir / "graph_static.npz")["adjacency"],
            "targets_area": np.load(gdir / "targets_area.npy")}
