"""OSM vector basemap and stable category symbols for news-map exports."""
import json
import math
from pathlib import Path

import httpx
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath

SAN_ANDREAS = {'bg': '#e9dfbd', 'panel': '#f5edcf', 'fg': '#20231d',
              'muted': '#666449', 'line': '#b9ae88', 'zone': '#a34732'}
DARK_WEBAPP = {'bg': '#0f1318', 'panel': '#161c23', 'fg': '#e6ebf0',
               'muted': '#8a97a6', 'line': '#2a343f', 'zone': '#ff4d5e'}
MARKERS = {
    'mass_event': {'letter': 'M', 'shape': 's', 'color': '#bd7b20', 'label': 'Mass event / protest'},
    'arrest': {'letter': 'A', 'shape': 'o', 'color': '#32649a', 'label': 'Arrest'},
    'shooting': {'letter': 'S', 'shape': '^', 'color': '#b83d32', 'label': 'Shooting'},
    'organised_crime': {'letter': 'O', 'shape': 'h', 'color': '#755085', 'label': 'Organised crime'},
    'looting': {'letter': 'L', 'shape': 'D', 'color': '#855131', 'label': 'Looting'},
    'assault': {'letter': 'F', 'shape': '8', 'color': '#667036', 'label': 'Physical assault / fight'},
    'robbery': {'letter': 'R', 'shape': 'p', 'color': '#bd5729', 'label': 'Robbery'},
    'homicide': {'letter': 'H', 'shape': '*', 'color': '#7a2329', 'label': 'Homicide'},
    'rape': {'letter': 'V', 'shape': 'X', 'color': '#a14170', 'label': 'Sexual violence / rape'},
    'extortion': {'letter': 'E', 'shape': 'P', 'color': '#7d5e23', 'label': 'Extortion'},
    'kidnapping': {'letter': 'K', 'shape': '<', 'color': '#1d6d71', 'label': 'Kidnapping'},
}
LEGACY_MARKERS = {'attack_on_driver': {'letter': 'D', 'shape': 'v', 'color': '#3f7557', 'label': 'Driver attack (legacy)'}}


def marker_spec(category):
    return (MARKERS | LEGACY_MARKERS)[category]


def inverse_world(x, y):
    return x * 360 - 180, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y))))


def view_bounds(center, zoom, width, height):
    scale = 512 * 2 ** zoom
    w, n = inverse_world(center[0] - width / 2 / scale, center[1] - height / 2 / scale)
    e, s = inverse_world(center[0] + width / 2 / scale, center[1] + height / 2 / scale)
    return [w, s, e, n]


def load_osm(bounds, cache, *, mapbox=False):
    """One bounded Overpass query; immutable response cache, no news data sent."""
    if cache.is_file():
        data = json.loads(cache.read_text())
        if data.get('bbox') != bounds or not data.get('elements'):
            raise ValueError('OSM cache bounds differ or cache is empty')
        return data
    if mapbox:
        from .vector_basemap import load_mapbox
        data = load_mapbox(bounds)
        cache.parent.mkdir(parents=True, exist_ok=True)
        with cache.open('x') as f:
            json.dump(data, f)
        return data
    w, s, e, n = bounds
    box = f'({s},{w},{n},{e})'
    classes = 'motorway|trunk|primary|secondary|tertiary|motorway_link|trunk_link|primary_link|secondary_link|tertiary_link'
    query = f'[out:json][timeout:45];(way["highway"~"^({classes})$"]{box};way["leisure"~"^(park|garden)$"]{box};way["natural"="water"]{box};);out tags geom;'
    endpoint = 'https://overpass.kumi.systems/api/interpreter'
    try:
        response = httpx.get(endpoint, params={'data': query},
            headers={'User-Agent': 'risk-terrain-modeling-news-map/1.0'}, timeout=55)
    except httpx.RequestError:
        raise ValueError('OSM basemap network error') from None
    if response.status_code != 200:
        raise ValueError(f'OSM basemap HTTP {response.status_code}')
    data = response.json()
    if data.get('remark') or not data.get('elements'):
        raise ValueError('OSM returned an incomplete or empty basemap')
    data.update(bbox=bounds, attribution='© OpenStreetMap contributors, ODbL',
                source=endpoint)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open('x') as f:
        json.dump(data, f)
    return data


def draw_osm(ax, data, project):
    roads = {}
    for element in data['elements']:
        if element.get('polygon_rings'):
            paths = []
            for ring in element['polygon_rings']:
                coords = [project(p) for p in ring]
                if len(coords) >= 4:
                    paths.append(MplPath(coords, [MplPath.MOVETO] + [MplPath.LINETO] * (len(coords) - 2) + [MplPath.CLOSEPOLY]))
            if paths:
                water = element['tags'].get('natural') == 'water'
                ax.add_patch(PathPatch(MplPath.make_compound_path(*paths),
                    facecolor='#7ba9b1' if water else '#a9b875', edgecolor='#65794c', lw=.35, alpha=.85, zorder=0))
            continue
        geometry = element.get('geometry', [])
        if len(geometry) < 2:
            continue
        coords = [project([p['lon'], p['lat']]) for p in geometry if 'lon' in p and 'lat' in p]
        tags = element.get('tags', {})
        highway = tags.get('highway')
        if highway:
            roads.setdefault(highway.removesuffix('_link'), []).append(coords)
        elif len(coords) >= 4 and coords[0] == coords[-1]:
            water = tags.get('natural') == 'water'
            ax.add_patch(Polygon(coords, closed=True, facecolor='#7ba9b1' if water else '#a9b875',
                                 edgecolor='#65794c', linewidth=.35, alpha=.85, zorder=0))
    for level, inner_width in [('residential', .35), ('tertiary', .7), ('secondary', 1.1), ('primary', 1.7), ('trunk', 2.3), ('motorway', 2.7)]:
        segments = roads.get(level, [])
        ax.add_collection(LineCollection(segments, colors='#827b60' if level == 'residential' else '#25271f',
                                         linewidths=inner_width + (.25 if level == 'residential' else 1.1),
                                         capstyle='round', joinstyle='round', zorder=1))
        ax.add_collection(LineCollection(segments, colors='#fff8dc', linewidths=inner_width,
                                         capstyle='round', joinstyle='round', zorder=2))


def marker_layout(unique, project):
    """Separate categories at the same place; leader lines preserve true anchors."""
    result, occupied = [], []
    for item in unique.values():
        anchor = project(item['selected']['representative_point'])
        for category, count in sorted(item['categories'].items()):
            position = anchor
            for radius in [0, 18, 30, 44]:
                for step in range(12 if radius else 1):
                    angle = step * math.tau / 12
                    test = (anchor[0] + radius * math.cos(angle), anchor[1] + radius * math.sin(angle))
                    if all(math.dist(test, prior) >= 17 for prior in occupied):
                        position = test
                        break
                else:
                    continue
                break
            occupied.append(position)
            result.append({'anchor': anchor, 'position': position, 'category': category,
                'count': count, 'precision': item['selected']['precision']})
    return result
