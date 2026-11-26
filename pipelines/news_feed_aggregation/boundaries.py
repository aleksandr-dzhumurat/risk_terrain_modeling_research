"""Download one explicit OSM relation polygon, or load named local GeoJSON boundaries."""
import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
from shapely.geometry import shape

from .geocode import words


def load_boundaries(path):
    if path is None:
        return []
    data = json.loads(path.read_text())
    if data.get('type') != 'FeatureCollection':
        raise ValueError('Boundary input must be a WGS84 GeoJSON FeatureCollection')
    for feature in data['features']:
        geom = shape(feature['geometry'])
        if geom.geom_type not in {'Polygon', 'MultiPolygon'} or geom.is_empty or not geom.is_valid:
            raise ValueError('Invalid boundary polygon')
        w, s, e, n = geom.bounds
        if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
            raise ValueError('Boundary coordinates must be WGS84 longitude/latitude')
        props = feature['properties']
        if not props.get('name') or not props.get('source') or not props.get('level'):
            raise ValueError('Boundary properties require name, source, level (district/neighbourhood)')
    return data['features']


def match_boundary(row, boundaries):
    # Never map an intersection/street to the entire district through name overlap.
    if (row.get('selected') or {}).get('precision') not in {'district', 'neighbourhood', 'locality'}:
        return None
    matches = [f for f in boundaries if words(f['properties']['name']) == words(row['place_text'])
               and f['properties']['level'] == row['selected']['precision']]
    return matches[0] if len(matches) == 1 else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--osm-relation', type=int, required=True)
    parser.add_argument('--name', required=True)
    parser.add_argument('--level', choices=['district', 'neighbourhood', 'locality'], required=True)
    parser.add_argument('--contact', required=True, help='Contact email or project URL for public Nominatim usage')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error('Output exists; choose a new snapshot path')
    try:
        with httpx.Client(timeout=45, headers={'User-Agent': f'crime-data-order-boundaries/1.0 ({args.contact})'}) as client:
            res = client.get('https://nominatim.openstreetmap.org/lookup', params={
                'osm_ids': f'R{args.osm_relation}', 'format': 'jsonv2', 'polygon_geojson': 1})
            res.raise_for_status()
            results = res.json()
        if len(results) != 1 or results[0].get('class', results[0].get('category')) != 'boundary':
            raise ValueError('Expected one boundary relation')
        item = results[0]
        if words(item.get('name', '')) != words(args.name):
            raise ValueError('OSM boundary name differs from requested name')
        geom = shape(item['geojson'])
        if geom.geom_type not in {'Polygon', 'MultiPolygon'} or not geom.is_valid:
            raise ValueError('OSM did not return a valid polygon')
        data = {'type': 'FeatureCollection', 'features': [{'type': 'Feature', 'geometry': item['geojson'],
            'properties': {'name': args.name, 'level': args.level,
                'source': f'https://www.openstreetmap.org/relation/{args.osm_relation}',
                'attribution': '© OpenStreetMap contributors, ODbL',
                'fetched_at': datetime.now(UTC).isoformat()}}]}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open('x') as out:
            json.dump(data, out, ensure_ascii=False)
        print(f'Boundary snapshot: {args.out}')
    except (httpx.HTTPError, ValueError, KeyError, OSError) as exc:
        parser.exit(1, f'Boundary download failed ({type(exc).__name__}); no automatic retry.\n')


if __name__ == '__main__':
    main()
