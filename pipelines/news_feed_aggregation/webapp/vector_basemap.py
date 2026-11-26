"""Read the documented MVT wire format using the installed protobuf runtime."""
import math
import os

import httpx
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

from .news_cartography import inverse_world


def tile_class():
    schema = descriptor_pb2.FileDescriptorProto(name='news_basemap.proto', package='news', syntax='proto2')
    def message(name, fields):
        msg = schema.message_type.add(name=name)
        for name, number, kind, repeated, target in fields:
            field = msg.field.add(name=name, number=number, type=kind, label=3 if repeated else 1)
            if target:
                field.type_name = '.news.' + target
    message('Value', [(name, i, kind, False, None) for i, (name, kind) in enumerate([
        ('string_value', 9), ('float_value', 2), ('double_value', 1), ('int_value', 3),
        ('uint_value', 4), ('sint_value', 18), ('bool_value', 8)], 1)])
    message('Feature', [('id', 1, 4, False, None), ('tags', 2, 13, True, None),
        ('type', 3, 13, False, None), ('geometry', 4, 13, True, None)])
    message('Layer', [('name', 1, 9, False, None), ('features', 2, 11, True, 'Feature'),
        ('keys', 3, 9, True, None), ('values', 4, 11, True, 'Value'),
        ('extent', 5, 13, False, None), ('version', 15, 13, False, None)])
    message('Tile', [('layers', 3, 11, True, 'Layer')])
    pool = descriptor_pool.DescriptorPool()
    pool.Add(schema)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName('news.Tile'))


def geometry_paths(commands):
    x = y = i = 0
    paths, current = [], []
    while i < len(commands):
        command = commands[i]
        i += 1
        code, count = command & 7, command >> 3
        if code == 7:
            if current and current[-1] != current[0]:
                current.append(current[0])
            continue
        if code not in {1, 2} or not count:
            raise ValueError('Invalid vector geometry command')
        for _ in range(count):
            if i + 1 >= len(commands):
                raise ValueError('Truncated vector geometry')
            dx, dy = commands[i:i+2]
            i += 2
            x += (dx >> 1) ^ -(dx & 1)
            y += (dy >> 1) ^ -(dy & 1)
            if code == 1 and current:
                paths.append(current)
                current = []
            current.append((x, y))
    if current:
        paths.append(current)
    return paths


def decode_tile(raw, z, tx, ty):
    tile = tile_class()()
    tile.ParseFromString(raw)
    elements = []
    for layer in tile.layers:
        if layer.name not in {'road', 'water', 'landuse'}:
            continue
        extent = layer.extent or 4096
        values = [v.ListFields()[0][1] if v.ListFields() else None for v in layer.values]
        for feature in layer.features:
            tags = {layer.keys[feature.tags[i]]: values[feature.tags[i+1]] for i in range(0, len(feature.tags), 2)}
            cls = tags.get('class', '')
            if layer.name == 'road' and feature.type == 2 and cls in {
                'motorway', 'trunk', 'primary', 'secondary', 'tertiary', 'street', 'street_limited'}:
                output_tags = {'highway': 'residential' if cls.startswith('street') else cls}
            elif feature.type == 3 and layer.name == 'water':
                output_tags = {'natural': 'water'}
            elif feature.type == 3 and layer.name == 'landuse' and cls in {'park', 'wood', 'grass', 'scrub', 'pitch'}:
                output_tags = {'leisure': 'park'}
            else:
                continue
            for path in geometry_paths(feature.geometry):
                coords = [inverse_world((tx + x / extent) / 2**z, (ty + y / extent) / 2**z) for x, y in path]
                elements.append({'tags': output_tags, 'geometry': [{'lon': lon, 'lat': lat} for lon, lat in coords]})
    return elements


def load_mapbox(bounds):
    token = os.environ.get('MAPBOX_API_TOKEN', '').strip()
    if not token:
        raise ValueError('OSM unavailable and MAPBOX_API_TOKEN missing')
    w, s, e, n = bounds
    z = 11
    def tile(lon, lat):
        return int((lon + 180) / 360 * 2**z), int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * 2**z)
    xmin, ymin = tile(w, n)
    xmax, ymax = tile(e, s)
    if (xmax - xmin + 1) * (ymax - ymin + 1) > 25:
        raise ValueError('Vector basemap exceeds the 25-tile request budget')
    elements = []
    with httpx.Client(timeout=30) as client:
        for x in range(xmin, xmax + 1):
            for y in range(ymin, ymax + 1):
                try:
                    response = client.get(f'https://api.mapbox.com/v4/mapbox.mapbox-streets-v8/{z}/{x}/{y}.mvt', params={'access_token': token})
                except httpx.RequestError:
                    raise ValueError('Vector basemap network error') from None
                if response.status_code != 200:
                    raise ValueError(f'Vector basemap HTTP {response.status_code}')
                elements.extend(decode_tile(response.content, z, x, y))
    return {'bbox': bounds, 'elements': elements, 'source': 'mapbox.mapbox-streets-v8',
            'attribution': '© Mapbox © OpenStreetMap contributors',
            'tile_count': (xmax - xmin + 1) * (ymax - ymin + 1)}
