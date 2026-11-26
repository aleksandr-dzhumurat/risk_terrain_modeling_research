"""Local, pinned OSM POI extracts; only explicit semantic groups become features."""

import json
from datetime import date

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from shapely.geometry import shape

from .geography import project
from .versions import digest, read_json

RADII = (250, 500, 1000)
GROUPS = {
    'transport': {'amenity': {'bus_station', 'fuel', 'taxi', 'parking'}, 'public_transport': {'station', 'stop_position', 'platform'}},
    'nightlife': {'amenity': {'bar', 'pub', 'nightclub', 'biergarten'}},
    'retail': {'shop': None},
    'food': {'amenity': {'cafe', 'restaurant', 'fast_food', 'food_court'}},
    'education': {'amenity': {'school', 'college', 'university', 'kindergarten'}},
    'health': {'amenity': {'clinic', 'doctors', 'hospital', 'pharmacy'}},
    'parks': {'leisure': {'park', 'garden', 'nature_reserve'}},
    'visitor': {'tourism': {'hotel', 'museum', 'attraction', 'hostel'}},
}


def features(nodes, city, source, meta, out, train_end):
    if (meta.get('sha256') != digest(source) or meta.get('license') != 'ODbL-1.0'
            or not meta.get('source_url') or not meta.get('attribution')):
        raise ValueError('OSM extract needs pinned bytes, source, license and attribution')
    state = date.fromisoformat(meta['state_date'])
    mode = meta['mode']
    if mode not in ('historical', 'latest_retrospective') or (mode == 'historical' and state >= train_end):
        raise ValueError('Historical OSM must predate the exclusive end of train')
    if meta.get('format') != 'osm_poi_geojson' or meta.get('crs') != 'EPSG:4326' or meta.get('buffer_m', 0) < max(RADII):
        raise ValueError('Provide a WGS84 OSM POI extract covering CDMX plus at least 1000 m')
    doc = read_json(source)
    if doc.get('type') != 'FeatureCollection':
        raise ValueError('Expected OSM POI GeoJSON FeatureCollection')
    clip = project(city).buffer(max(RADII))
    seen, rows = {}, []
    for f in doc['features']:
        p = f['properties']
        kind, osm_id, tags = p['osm_type'], p['osm_id'], p['tags']
        geom = shape(f['geometry'])
        if kind not in ('node', 'way', 'relation') or type(osm_id) is not int or osm_id <= 0 or not geom.is_valid or geom.is_empty:
            raise ValueError('Invalid OSM POI identity or geometry')
        identity = (kind, osm_id)
        signature = (geom.wkb, json.dumps(tags, sort_keys=True))
        if identity in seen:
            if seen[identity] != signature:
                raise ValueError('Conflicting duplicate OSM element')
            continue
        seen[identity] = signature
        metric = project(geom)
        if not clip.intersects(metric):
            continue
        labels = [label for label, rules in GROUPS.items() if any(k in tags and (vals is None or tags[k] in vals)
                                                                  for k, vals in rules.items())]
        point = metric.representative_point()
        rows.append(dict(osm_type=kind, osm_id=osm_id, tags=signature[1], geometry=geom.wkb,
                         x=point.x, y=point.y, categories=labels))
    if not rows:
        raise ValueError('Empty OSM extract cannot establish zero POI exposure')
    pq.write_table(pa.Table.from_pylist(rows), out / 'osm_pois.parquet')
    xy = np.array([(r['x'], r['y']) for r in nodes])
    columns, names = [], []
    for label in GROUPS:
        group = [(r['x'], r['y']) for r in rows if label in r['categories']]
        tree = cKDTree(group) if group else None
        nearest = tree.query(xy)[0] if tree is not None else np.full(len(nodes), np.nan)
        # Censor unsupported distances: the pinned extract guarantees only a 1 km buffer.
        columns.extend([np.minimum(np.nan_to_num(nearest, nan=max(RADII)), max(RADII)),
                        (~np.isfinite(nearest) | (nearest > max(RADII))).astype(float)])
        names.extend([label + '_nearest_m_capped', label + '_nearest_censored'])
        for radius in RADII:
            counts = tree.query_ball_point(xy, radius, return_length=True) if tree is not None else np.zeros(len(nodes))
            columns.append(counts)
            names.append(f'{label}_within_{radius}m')
        columns.append(columns[-1] / (np.pi * (max(RADII) / 1000) ** 2))
        names.append(label + '_density_per_km2_1000m')
    return np.column_stack(columns).astype(np.float32), names
