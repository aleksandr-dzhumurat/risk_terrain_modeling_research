"""Download a verified Geofabrik PBF and extract a small local vector basemap.

Run with: uv run --with osmium -m pipelines.news_feed_aggregation.webapp.geofabrik_basemap
"""
import argparse
from collections import Counter
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path

import httpx
from shapely.geometry import shape, box, mapping
from shapely.geometry.polygon import orient
from shapely import make_valid
from shapely.errors import GEOSException

from ..cities import ROOT

URL = 'https://download.geofabrik.de/north-america/mexico/mexico-latest.osm.pbf'


def download_mexico(root):
    for manifest in sorted(root.glob('*/source.json'), reverse=True):
        data = json.loads(manifest.read_text())
        pbf = manifest.parent / 'mexico.osm.pbf'
        if data.get('status') == 'complete' and pbf.is_file():
            print(f'Reusing pinned Geofabrik snapshot: {pbf}', flush=True)
            return pbf
    directory = root / datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ')
    directory.mkdir(parents=True, exist_ok=False)
    partial = directory / 'mexico.osm.pbf.part'
    md5, sha, size = hashlib.md5(), hashlib.sha256(), 0
    with httpx.Client(timeout=httpx.Timeout(60, connect=30), follow_redirects=True) as client:
        checksum = client.get(URL + '.md5')
        checksum.raise_for_status()
        expected = checksum.text.split()[0].lower()
        if len(expected) != 32 or any(c not in '0123456789abcdef' for c in expected):
            raise ValueError('Invalid Geofabrik checksum')
        with client.stream('GET', URL) as response:
            response.raise_for_status()
            headers = {k: response.headers.get(k) for k in ['last-modified', 'etag', 'content-length']}
            with partial.open('xb') as f:
                milestone = 0
                for chunk in response.iter_bytes(1024 * 1024):
                    size += len(chunk)
                    f.write(chunk); md5.update(chunk); sha.update(chunk)
                    if size // (64 * 1024 * 1024) > milestone:
                        milestone = size // (64 * 1024 * 1024)
                        print(f'Downloaded {size / 1024**2:.0f} MiB', flush=True)
        if md5.hexdigest() != expected:
            raise ValueError('Geofabrik MD5 mismatch; incomplete file retained as .part')
    pbf = partial.with_suffix('')
    partial.rename(pbf)
    (directory / 'source.json').write_text(json.dumps({'status': 'complete', 'url': URL,
        'bytes': size, 'md5': md5.hexdigest(), 'sha256': sha.hexdigest(),
        'response_headers': headers, 'downloaded_at': datetime.now(UTC).isoformat(),
        'attribution': '© OpenStreetMap contributors, ODbL; extract by Geofabrik'}, indent=2))
    print(f'Geofabrik source verified: {pbf}', flush=True)
    return pbf


def geometry_elements(geometry, tags, clip):
    if not geometry.is_valid:
        geometry = make_valid(geometry)
    geometry = geometry.intersection(clip).simplify(.000025, preserve_topology=True)
    result = []
    if geometry.is_empty:
        return result
    parts = list(geometry.geoms) if hasattr(geometry, 'geoms') else [geometry]
    for part in parts:
        if part.geom_type == 'LineString' and tags.get('highway'):
            result.append({'tags': tags, 'geometry': [{'lon': x, 'lat': y} for x, y in part.coords]})
        elif part.geom_type == 'Polygon':
            polygon = orient(part, sign=1)
            result.append({'tags': tags, 'polygon_rings': [list(polygon.exterior.coords)] +
                [list(ring.coords) for ring in polygon.interiors]})
    return result


def extract(pbf, bounds, cache):
    if cache.is_file():
        data = json.loads(cache.read_text())
        if data.get('bbox') != bounds or data.get('pbf_path') != str(pbf.resolve()):
            raise ValueError('Geofabrik basemap cache differs from input')
        return data
    try:
        import osmium
    except ImportError:
        raise ValueError('Use uv run --with osmium for Geofabrik PBF extraction') from None
    clip = box(*bounds)
    factory = osmium.geom.GeoJSONFactory()
    elements, errors = [], Counter()
    classes = {'motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'residential',
               'unclassified', 'living_street', 'motorway_link', 'trunk_link',
               'primary_link', 'secondary_link', 'tertiary_link'}

    class Handler(osmium.SimpleHandler):
        def way(self, way):
            highway = way.tags.get('highway')
            if highway not in classes:
                return
            try:
                # Nodes are resolved from the full source before the spatial clip.
                positions = [(n.lon, n.lat) for n in way.nodes]
                if not positions:
                    return
                xs, ys = zip(*positions)
                if max(xs) < bounds[0] or min(xs) > bounds[2] or max(ys) < bounds[1] or min(ys) > bounds[3]:
                    return
                geometry = shape(json.loads(factory.create_linestring(way)))
                kind = 'residential' if highway in {'unclassified', 'living_street'} else highway
                elements.extend(geometry_elements(geometry, {'highway': kind, 'name': way.tags.get('name')}, clip))
            except (RuntimeError, ValueError, GEOSException):
                errors['road_geometry'] += 1

        def area(self, area):
            natural, leisure, landuse = area.tags.get('natural'), area.tags.get('leisure'), area.tags.get('landuse')
            if natural not in {'water', 'wood'} and leisure not in {'park', 'garden', 'nature_reserve'} and landuse not in {'forest', 'grass', 'recreation_ground'}:
                return
            try:
                geometry = shape(json.loads(factory.create_multipolygon(area)))
                if geometry.intersects(clip):
                    tags = {'natural': 'water'} if natural == 'water' else {'leisure': 'park'}
                    elements.extend(geometry_elements(geometry, tags, clip))
            except (RuntimeError, ValueError, GEOSException):
                errors['area_geometry'] += 1

    print('Extracting roads and assembling parks/water from the full PBF (two passes)…', flush=True)
    Handler().apply_file(str(pbf), locations=True, idx='flex_mem')
    if not elements:
        raise ValueError('Geofabrik extraction produced no map features')
    data = {'bbox': bounds, 'elements': elements, 'source': URL, 'provider': 'geofabrik',
        'pbf_path': str(pbf.resolve()), 'attribution': '© OpenStreetMap contributors · Geofabrik · ODbL',
        'geometry_errors': dict(errors), 'created_at': datetime.now(UTC).isoformat()}
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open('x') as f:
        json.dump(data, f)
    print(f'Local Geofabrik basemap: {len(elements)} geometries → {cache}', flush=True)
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path, default=ROOT / 'data/news_feed_aggregation/basemaps/geofabrik/mexico')
    args = parser.parse_args(argv)
    download_mexico(args.source_root)


if __name__ == '__main__':
    main()
