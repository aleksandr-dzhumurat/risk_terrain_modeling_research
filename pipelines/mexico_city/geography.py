"""CDMX administrative support, strict point joins, and clipped H3 grids."""

import math
import unicodedata
from collections import defaultdict

import h3
from pyproj import Transformer
from shapely import STRtree, from_wkb, transform, union_all
from shapely.geometry import Point, Polygon, mapping, shape

from .versions import read_json

METRIC = 'EPSG:32614'
PROJECT = Transformer.from_crs('EPSG:4326', METRIC, always_xy=True).transform


def project(geometry, reprojection=PROJECT):
    return transform(geometry, reprojection, interleaved=False)


def key(value):
    return ' '.join(''.join(c for c in unicodedata.normalize('NFKD', value or '')
                           if not unicodedata.combining(c)).casefold().split())


class Geography:
    def __init__(self, rows):
        self.rows = sorted(rows, key=lambda row: row['code'])
        self.shapes = [from_wkb(row['geometry']) for row in self.rows]
        self.tree = STRtree(self.shapes)
        self.city = union_all(self.shapes)
        self.aliases = {}
        for row in self.rows:
            for name in [row['name'], row['code'], *row['aliases']]:
                label = key(name)
                if not label or self.aliases.setdefault(label, row['code']) != row['code']:
                    raise ValueError(f'Ambiguous or empty district alias: {name}')

    def locate(self, lon, lat):
        try:
            x, y = float(lon), float(lat)
        except (ValueError, TypeError):
            return None, None, None, 'missing' if not lon or not lat else 'invalid'
        if not (math.isfinite(x) and math.isfinite(y)) or (x, y) == (0, 0):
            return None, None, None, 'zero_or_invalid'
        if -90 <= x <= 90 and -180 <= y <= 180 and self.city.covers(Point(y, x)) and not self.city.covers(Point(x, y)):
            return x, y, None, 'suspected_swapped'
        if not (-180 <= x <= 180 and -90 <= y <= 90):
            return None, None, None, 'invalid'
        matches = self.tree.query(Point(x, y), predicate='covered_by')
        if not len(matches):
            return x, y, None, 'outside_cdmx'
        # Keep an exact administrative boundary point; deterministic stable-code tie-break.
        return x, y, self.rows[min(matches)]['code'], 'shared_boundary' if len(matches) > 1 else 'inside'

    def support(self, resolution=None):
        if resolution is None:
            nodes = [(r['code'], p, project(p)) for r, p in zip(self.rows, self.shapes)]
        else:
            if resolution not in (8, 9):
                raise ValueError('Only H3 res8/res9 are supported')
            cells = h3.h3shape_to_cells_experimental(h3.geo_to_h3shape(mapping(self.city)), resolution, 'overlap')
            metric_city = project(self.city)
            nodes = []
            for cell in sorted(cells):
                hexagon = Polygon([(lon, lat) for lat, lon in h3.cell_to_boundary(cell)])
                clipped = hexagon.intersection(self.city)
                if not clipped.is_empty and clipped.area > 0:
                    projected = project(hexagon).intersection(metric_city)
                    if projected.area > 0:
                        nodes.append((cell, clipped, projected))
        out = []
        for node, geo, metric in nodes:
            point = metric.representative_point()
            out.append(dict(node_id=node, area_km2=metric.area / 1e6, x=point.x, y=point.y, geometry=geo.wkb))
        if not out:
            raise ValueError('No spatial support')
        return out


def boundaries(path, spec, district_count=16):
    doc = read_json(path)
    if doc.get('type') != 'FeatureCollection' or not spec.get('crs'):
        raise ValueError('Expected boundary GeoJSON and explicitly declared CRS')
    reproject = Transformer.from_crs(spec['crs'], 'EPSG:4326', always_xy=True).transform
    parts, names = defaultdict(list), {}
    for f in doc['features']:
        p = f['properties']
        code, name = str(p[spec['code_field']]), p[spec['name_field']]
        g = project(shape(f['geometry']), reproject)
        if not code.strip() or not name or not g.is_valid or g.is_empty or g.geom_type not in ('Polygon', 'MultiPolygon'):
            raise ValueError(f'Invalid boundary geometry or key: {code!r}')
        if names.setdefault(code, name) != name:
            raise ValueError('Boundary code has inconsistent names')
        parts[code].append(g)
    if len(parts) != district_count:
        raise ValueError(f'Expected {district_count} unique alcaldías')
    rows = []
    for code, group in sorted(parts.items()):
        g = union_all(group)
        west, south, east, north = g.bounds
        if not (-100.5 < west < east < -98 and 18 < south < north < 20.5):
            raise ValueError('Boundary not in the expected central Mexico region; check CRS and source')
        rows.append(dict(code=code, name=names[code], aliases=spec.get('aliases', {}).get(code, []),
                         area_km2=project(g).area / 1e6, geometry=g.wkb))
    geog = Geography(rows)
    # Find true input overlaps before projecting, avoiding artificial slivers from shared
    # boundary segments digitized with different intermediate vertices.
    for i, g in enumerate(geog.shapes):
        for j in geog.tree.query(g, predicate='intersects'):
            if i < j and project(g.intersection(geog.shapes[j])).area > 1000:
                raise ValueError('Alcaldía polygons materially overlap')
    return geog
