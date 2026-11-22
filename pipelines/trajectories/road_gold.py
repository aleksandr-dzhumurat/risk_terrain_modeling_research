"""Publish road-aware Gold from pinned GPS and GraphML; no network downloads."""

import argparse
import json
import re
import tempfile
from itertools import batched, islice
from pathlib import Path

import networkx as nx
import numpy as np
import polars as pl
import shapely
from pyproj import Transformer
from shapely.ops import transform

from .config import BOS, EOS
from .etl import DEFAULT_ROOT, REGIONS, _files, _sha256, verify_layer


FEATURES = ("roundabout", "signal", "motorway", "residential", "traffic_calming", "bridge")
CRS = {"porto": 32629, "beijing": 32650}


def tags(value):
    return set(re.findall(r"[a-z0-9_]+", str(value).lower())) - {"none", "nan", "no", "false", "0"}


class RoadIndex:
    """Nearest OSM edge in a metric CRS; use its nearest endpoint as a GAT node ID."""

    def __init__(self, graph, epsg):
        if not graph.is_directed() or not graph.number_of_edges():
            raise ValueError("Expected a nonempty directed graph")
        self.project = Transformer.from_crs(4326, epsg, always_xy=True).transform
        nodes = sorted(graph.nodes)
        indices = {node: i for i, node in enumerate(nodes, 1)}  # Zero means no road.
        lon, lat = zip(*[(float(graph.nodes[u]["x"]), float(graph.nodes[u]["y"])) for u in nodes])
        self.xy = np.vstack(([0, 0], np.column_stack(self.project(lon, lat))))
        features = np.zeros((len(nodes) + 1, len(FEATURES)), dtype=np.float32)
        degree = np.zeros(len(nodes) + 1, dtype=np.int64)
        geoms, pairs = [], []
        for u, v, _, attrs in sorted(graph.edges(keys=True, data=True), key=lambda e: (*e[:2], str(e[2]))):
            i, j = indices[u], indices[v]
            raw = attrs.get("geometry")
            geometry = transform(self.project, shapely.from_wkt(raw)) if raw else shapely.LineString(self.xy[[i, j]])
            if geometry.is_empty or not np.isfinite(geometry.bounds).all():
                raise ValueError(f"Invalid geometry for edge {u} → {v}")
            pairs.append((i, j))
            geoms.append(geometry)
            highway = tags(attrs.get("highway"))
            signal = "traffic_signals" in (highway | tags(graph.nodes[u].get("highway")) |
                                           tags(graph.nodes[v].get("highway")))
            vector = ("roundabout" in tags(attrs.get("junction")), signal, "motorway" in highway,
                      "residential" in highway, bool(tags(attrs.get("traffic_calming"))),
                      bool(tags(attrs.get("bridge"))))
            for node in {i, j}:
                features[node] += vector
                degree[node] += 1
        self.x = features / np.maximum(degree, 1).astype(np.float32)[:, None]
        self.pairs = np.asarray(pairs, dtype=np.int64)
        self.tree = shapely.STRtree(geoms)

    def match(self, lons, lats, distance):
        xy = np.column_stack(self.project(lons, lats))
        queries, edges = self.tree.query_nearest(shapely.points(xy), max_distance=distance)
        selected = np.full(len(xy), len(self.pairs), dtype=np.int64)
        np.minimum.at(selected, queries, edges)  # deterministic for coincident edges
        mask = selected < len(self.pairs)
        u, v = self.pairs[selected[mask]].T
        du = np.square(xy[mask] - self.xy[u]).sum(axis=1)
        dv = np.square(xy[mask] - self.xy[v]).sum(axis=1)
        result = np.zeros(len(xy), dtype=np.int32)
        result[mask] = np.where(du < dv, u, np.where(du > dv, v, np.minimum(u, v)))
        return result


def ordered(folder, prefix):
    return sorted(folder.glob(f"{prefix}_*.parquet"), key=lambda p: int(p.stem.split("_")[-1]))


def align_rows(gold, silver, roads, distance):
    lons, lats, sizes = [], [], []
    for row, gps in zip(gold, silver, strict=True):
        n = row["n_tokens"]
        if (row["trajectory_id"], row["region"]) != (gps["trajectory_id"], gps["region"]):
            raise ValueError("Silver/Gold row order differs")
        if not 2 < n <= gps["n_points"] + 2 or min(len(gps["lons"]), len(gps["lats"])) < n - 2 or any(
            len(row[k]) != n for k in ("h3_tokens", "dt_buckets", "min_of_day", "day_of_week")
        ) or row["h3_tokens"][0] != BOS or row["h3_tokens"][-1] != EOS:
            raise ValueError("Invalid Gold token alignment")
        sizes.append(n - 2)
        lons.extend(gps["lons"][:n - 2])
        lats.extend(gps["lats"][:n - 2])
    if len(lons) != sum(sizes) or len(lats) != len(lons):
        raise ValueError("Silver coordinate lengths differ from Gold")
    ids = roads.match(lons, lats, distance)
    cursor = 0
    values = []
    for n in sizes:
        values.append([0, *ids[cursor:cursor + n].tolist(), 0])
        cursor += n
    return values, len(ids), int(np.count_nonzero(ids))


def build(root, version, region, max_distance=75.0, *, input_version=None):
    if input_version is None:
        input_version = version
    if region not in REGIONS or any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", v)
                                    for v in (version, input_version)):
        raise ValueError("Invalid version or region")
    if not np.isfinite(max_distance) or max_distance <= 0:
        raise ValueError("max distance must be finite and positive")
    base = root / "versions" / version
    target = base / "road_gold" / region
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    source = root / "versions" / input_version
    silver, gold = source / "silver" / region, source / "gold" / region
    graph = base / "road_graph" / region / "drive.graphml"
    for stage, path in (("silver", silver), ("gold", gold)):
        verify_layer(path, stage=stage, region=region, version=input_version)
    inputs = {"silver_manifest_sha256": _sha256(silver / "manifest.json"),
              "gold_manifest_sha256": _sha256(gold / "manifest.json"), "graph_sha256": _sha256(graph)}
    gold_manifest = json.loads((gold / "manifest.json").read_text())
    if gold_manifest["input"]["manifest_sha256"] != inputs["silver_manifest_sha256"]:
        raise ValueError("Gold was not built from this Silver")
    if (graph.parent / "manifest.json").is_file():
        expected = json.loads((graph.parent / "manifest.json").read_text())["files"][graph.name]
        if expected != inputs["graph_sha256"]:
            raise ValueError("GraphML hash differs from graph manifest")
    roads = RoadIndex(nx.read_graphml(graph, force_multigraph=True), CRS[region])
    gps_rows = (r for path in ordered(silver, "part") for r in pl.read_parquet(
        path, columns=["trajectory_id", "region", "lons", "lats", "n_points"]
    ).iter_rows(named=True))
    target.parent.mkdir(parents=True, exist_ok=True)
    trips = points = matched = 0
    with tempfile.TemporaryDirectory(prefix=f".{region}-", dir=target.parent) as tmp:
        output = Path(tmp) / "output"
        output.mkdir()
        np.savez_compressed(output / "road_graph.npz", x=roads.x, edge_index=roads.pairs.T)
        for part in ordered(gold, "shard"):
            table = pl.read_parquet(part)
            ids = []
            for rows in batched(table.iter_rows(named=True), 128):
                segments, n, m = align_rows(rows, tuple(islice(gps_rows, len(rows))), roads, max_distance)
                ids.extend(segments)
                points += n
                matched += m
            trips += table.height
            table.with_columns(pl.Series("seg_ids", ids, dtype=pl.List(pl.Int32))).write_parquet(output / part.name)
        if next(gps_rows, None) is not None or trips != gold_manifest["counts"]["trips"] or not matched:
            raise ValueError("Incomplete input alignment or zero matched points")
        manifest = {"schema_version": 1, "stage": "road_gold", "region": region, "version": version,
                    "settings": {**gold_manifest["settings"], "match_max_distance_m": max_distance,
                                 "projection_epsg": CRS[region], "graph_features": FEATURES, "unmatched_id": 0},
                    "inputs": inputs, "code_sha256": _sha256(Path(__file__)), "files": _files(output),
                     "counts": dict(trips=trips, spatial_tokens=points, matched=matched, graph_nodes=len(roads.x) - 1)}
        if input_version != version:
            manifest["input_version"] = input_version
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        output.rename(target)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--version", required=True)
    parser.add_argument("--input-version", help="pinned Silver/Gold version; defaults to --version")
    parser.add_argument("--region", required=True, choices=REGIONS)
    parser.add_argument("--max-distance", type=float, default=75.0)
    args = parser.parse_args()
    manifest = build(args.root, args.version, args.region, args.max_distance, input_version=args.input_version)
    print(f"ROAD_GOLD_DONE {args.region} {manifest['counts']}", flush=True)


if __name__ == "__main__":
    main()
