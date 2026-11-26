"""Optional membership in an explicitly supplied, provenance-labelled alcaldía layer."""
import json

from shapely.geometry import Point, shape

from .place_quality import identity_words


def load_districts(path, city):
    data = json.loads(path.read_text())
    if data.get('type') != 'FeatureCollection' or not data.get('features'):
        raise ValueError('Expected nonempty alcaldía FeatureCollection')
    result = []
    for feature in data['features']:
        props = feature['properties']
        if props.get('city') != city or props.get('level') != 'alcaldia' or not props.get('name') or not props.get('source'):
            raise ValueError('Alcaldía requires matching city, level=alcaldia, name and source')
        geometry = shape(feature['geometry'])
        if geometry.geom_type not in {'Polygon', 'MultiPolygon'} or geometry.is_empty or not geometry.is_valid:
            raise ValueError('Invalid alcaldía polygon')
        w, s, e, n = geometry.bounds
        if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
            raise ValueError('Alcaldía coordinates must be WGS84')
        result.append((props, geometry))
    return result


def district_membership(row, features):
    if row.get('selected'):
        row['selected']['administrative_membership_verified'] = False
    if not features:
        return {'status': 'unverified', 'reason': 'no_alcaldia_boundaries'}
    selected = row.get('selected')
    if row.get('status') != 'geocoded' or not selected:
        return {'status': 'unverified', 'reason': 'location_not_confirmed'}
    point = Point(selected['representative_point'])
    matches = [(props, geom) for props, geom in features if geom.covers(point)]
    if selected['precision'] in {'district', 'neighbourhood', 'locality'}:
        # A centroid cannot establish containment of an entire area. Only a named
        # alcaldía itself can be verified without that area's own polygon.
        matches = [(props, geom) for props, geom in matches
                   if identity_words(props['name']) == identity_words(selected['name'])]
        method = 'named_alcaldia_and_point'
    else:
        method = 'point_in_polygon'
    if len(matches) != 1:
        return {'status': 'unverified', 'reason': 'area_extent_unverified_or_nonunique_membership',
                'candidate_names': [props['name'] for props, _ in matches]}
    props, _ = matches[0]
    selected['administrative_membership_verified'] = True
    return {'status': 'verified', 'name': props['name'], 'source': props['source'], 'method': method}
