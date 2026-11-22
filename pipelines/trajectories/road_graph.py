"""Publish a directed road GraphML from a pinned Geofabrik PBF (OSMnx is opt-in)."""

import argparse
import json
import math
import re
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

import networkx as nx
from pyproj import CRS

from .etl import DEFAULT_ROOT, REGIONS, _sha256


PLACES = {"porto": "Porto, Portugal", "beijing": "Beijing, China"}
# Approximate extent of the historical Porto graph, rounded outward; not a municipal polygon.
# The Beijing Geofabrik input is already a regional extract.
BOUNDS = {"porto": (-8.689, 41.140, -8.555, 41.186), "beijing": None}
EDGE_TAGS = ("highway", "junction", "bridge", "traffic_calming", "length", "osmid", "oneway")


def geofabrik_graph(region, pbf):
    import pyrosm

    bounds = BOUNDS[region]
    osm = pyrosm.OSM(str(pbf), bounding_box=list(bounds) if bounds else None)
    nodes, edges = osm.get_network(network_type="driving", nodes=True,
                                   extra_attributes=["junction", "bridge", "traffic_calming"])
    graph = osm.to_graph(nodes, edges, graph_type="networkx", network_type="driving",
                         retain_all=False, simplify=True)
    return graph, pyrosm.__version__


def osmnx_graph(region):
    import osmnx as ox

    with_overrides = list(dict.fromkeys([*ox.settings.useful_tags_way, "traffic_calming"]))
    original = ox.settings.useful_tags_way
    try:
        ox.settings.useful_tags_way = with_overrides
        graph = ox.graph_from_place(PLACES[region], network_type="drive", simplify=True, retain_all=False)
    finally:
        ox.settings.useful_tags_way = original
    return graph, ox.__version__


def write_graph(graph, path):
    """Keep WGS84 coordinates, road attributes and edge geometry in the road_gold format."""
    if not graph.is_directed() or not graph.is_multigraph() or not graph.number_of_edges():
        raise ValueError("Expected a nonempty directed multigraph")
    if not CRS.from_user_input(graph.graph["crs"]).equals(CRS.from_epsg(4326), ignore_axis_order=True):
        raise ValueError("Expected WGS84 road coordinates")
    out = nx.MultiDiGraph(crs="EPSG:4326", simplified=True)
    for node, data in graph.nodes(data=True):
        x, y = float(data["x"]), float(data["y"])
        if not (-180 <= x <= 180 and -90 <= y <= 90):
            raise ValueError(f"Invalid coordinates for node {node}")
        raw_tags = data.get("tags")
        tags = json.loads(raw_tags) if isinstance(raw_tags, str) else raw_tags
        highway = data.get("highway") or (tags or {}).get("highway")
        out.add_node(node, x=x, y=y, **({"highway": str(highway)} if highway else {}))
    for u, v, key, data in graph.edges(keys=True, data=True):
        attrs = {tag: str(data[tag]) for tag in EDGE_TAGS
                 if data.get(tag) is not None and not (isinstance(data[tag], float) and math.isnan(data[tag]))}
        geometry = data.get("geometry")
        if geometry is not None:
            attrs["geometry"] = geometry.wkt
        out.add_edge(u, v, key=key, **attrs)
    if not nx.is_weakly_connected(out):
        raise ValueError("Expected a single weakly connected road component")
    nx.write_graphml(out, path)


def build(root, version, region, *, provider="geofabrik", pbf=None, source_url=None, expected_sha256=None):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", version) or region not in REGIONS:
        raise ValueError("Invalid version or region")
    target = root / "versions" / version / "road_graph" / region
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    manifest = dict(schema_version=1, version=version, region=region, provider=provider,
                    network="driving", simplified=True, largest_weak_component=True)
    if provider == "geofabrik":
        url = urlsplit(source_url or "")
        if (pbf is None or url.scheme != "https" or url.netloc != "download.geofabrik.de"
                or not re.search(r"-\d{6}\.osm\.pbf$", url.path)
                or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256 or "")):
            raise ValueError("Geofabrik requires --pbf, a dated Geofabrik --source-url and --pbf-sha256")
        if _sha256(pbf) != expected_sha256:
            raise ValueError("PBF SHA-256 mismatch")
        graph, release = geofabrik_graph(region, pbf)
        if _sha256(pbf) != expected_sha256:
            raise ValueError("PBF changed during graph construction")
        manifest.update(source=source_url, pbf_sha256=expected_sha256, bounds_wgs84=BOUNDS[region], builder="pyrosm")
    elif provider == "osmnx":
        if any(value is not None for value in (pbf, source_url, expected_sha256)):
            raise ValueError("Geofabrik source options are not valid in OSMnx mode")
        graph, release = osmnx_graph(region)
        manifest.update(source="OpenStreetMap via Overpass", place=PLACES[region], builder="osmnx")
    else:
        raise ValueError(f"Unknown road graph provider: {provider}")
    manifest.update(builder_version=release, nodes=graph.number_of_nodes(), edges=graph.number_of_edges(),
                    code_sha256=_sha256(Path(__file__)))
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{region}-", dir=target.parent) as tmp:
        out = Path(tmp) / "output"
        out.mkdir()
        artifact = out / "drive.graphml"
        write_graph(graph, artifact)
        manifest["files"] = {artifact.name: _sha256(artifact)}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        out.rename(target)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--version", required=True)
    parser.add_argument("--region", required=True, choices=REGIONS)
    parser.add_argument("--provider", choices=("geofabrik", "osmnx"), default="geofabrik")
    parser.add_argument("--pbf", type=Path)
    parser.add_argument("--source-url")
    parser.add_argument("--pbf-sha256")
    args = parser.parse_args()
    try:
        manifest = build(args.root, args.version, args.region, provider=args.provider, pbf=args.pbf,
                         source_url=args.source_url, expected_sha256=args.pbf_sha256)
    except (OSError, ValueError, ImportError) as exc:
        parser.exit(1, f"Error: {exc}\n")
    print(f"ROAD_GRAPH_DONE {args.region} {manifest['provider']} nodes={manifest['nodes']} edges={manifest['edges']}")


if __name__ == "__main__":
    main()
