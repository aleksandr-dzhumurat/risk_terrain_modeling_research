"""Render a pinned news Gold batch in the webapp's visual style, as PNG/SVG."""
import argparse
from collections import Counter
from datetime import UTC, datetime
import io
import json
import math
import os
from pathlib import Path

from dotenv import load_dotenv
import httpx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from PIL import Image

from ..cities import ROOT, CITIES
from ..generate_map import load_gold_batch
from .news_cartography import DARK_WEBAPP, SAN_ANDREAS, MARKERS, LEGACY_MARKERS, marker_spec, view_bounds, load_osm, draw_osm, marker_layout

HERE = Path(__file__).resolve().parent


def world(point):
    lon, lat = point
    if not (-180 <= lon <= 180 and -85 <= lat <= 85):
        raise ValueError('Invalid map coordinate')
    return (lon + 180) / 360, (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2


def camera(points, width, height, padding=70):
    projected = [world(p) for p in points]
    xs, ys = zip(*projected)
    dx, dy = max(max(xs) - min(xs), 1e-5), max(max(ys) - min(ys), 1e-5)
    zoom = min(17, math.log2(min((width - 2 * padding) / dx, (height - 2 * padding) / dy) / 512))
    center = ((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
    return center, zoom


def pixel(point, center, zoom, width, height):
    x, y = world(point)
    scale = 512 * 2 ** zoom
    return width / 2 + (x - center[0]) * scale, height / 2 + (y - center[1]) * scale


def render(batch_path, city, out, *, offline=False, style="san-andreas", vector_provider="mapbox", geofabrik_pbf=None):
    if style not in {"san-andreas", "webapp"}:
        raise ValueError("Unknown map style")
    manifest, rows = load_gold_batch(batch_path, city)
    accepted = [r for r in rows if r['status'] == 'geocoded']
    if not accepted:
        raise ValueError('Batch has no geocoded locations')
    if out.exists():
        raise ValueError('Output directory exists; choose --out')
    palette = SAN_ANDREAS if style == 'san-andreas' else DARK_WEBAPP
    bg, panel, fg, muted = [palette[k] for k in ('bg', 'panel', 'fg', 'muted')]
    red = palette['zone']
    width, height = 1120, 1000
    points = []
    for row in accepted:
        selected = row['selected']
        points.append(selected['representative_point'])
        bbox = selected.get('bbox')
        if bbox:
            points.extend([[bbox[0], bbox[1]], [bbox[2], bbox[3]]])
    center, zoom = camera(points, width, height)
    lon = center[0] * 360 - 180
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * center[1]))))
    basemap, osm = None, None
    if style == 'san-andreas' and not offline:
        bounds = view_bounds(center, zoom, width, height)
        import hashlib
        cache = ROOT / 'data/news_feed_aggregation/maps/basemaps' / (vector_provider + '_vector_' + hashlib.sha256(json.dumps(bounds).encode()).hexdigest()[:16] + '.json')
        if vector_provider == 'geofabrik':
            from .geofabrik_basemap import extract
            if geofabrik_pbf is None:
                raise ValueError('--geofabrik-pbf is required for the Geofabrik provider')
            cache = cache.with_name(cache.stem + '_' + hashlib.sha256(str(geofabrik_pbf.resolve()).encode()).hexdigest()[:10] + '.json')
            osm = extract(geofabrik_pbf, bounds, cache)
        else:
            osm = load_osm(bounds, cache, mapbox=vector_provider == 'mapbox')
    if not offline and style == 'webapp':
        token = os.environ.get('MAPBOX_API_TOKEN', '').strip()
        if not token:
            raise ValueError('MAPBOX_API_TOKEN is missing; use --offline for coordinate-only rendering')
        # A single basemap request: source text, URLs and news coordinates are not sent.
        url = f'https://api.mapbox.com/styles/v1/mapbox/dark-v11/static/{lon:.8f},{lat:.8f},{zoom:.8f},0/{width}x{height}.png'
        try:
            response = httpx.get(url, params={'access_token': token}, timeout=45, follow_redirects=False)
        except httpx.RequestError:
            raise ValueError('Static basemap network error') from None
        if response.status_code != 200:
            raise ValueError(f'Static basemap HTTP {response.status_code}')
        if not response.content.startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError('Basemap response is not PNG')
        basemap = Image.open(io.BytesIO(response.content)).convert('RGB')
        if basemap.size != (width, height):
            raise ValueError('Unexpected basemap dimensions')

    fig = plt.figure(figsize=(16, 11.2), dpi=160, facecolor=bg)
    fig.text(.025, .957, f'{CITIES[city]["name"].split(",")[0]} · News locations', color=fg,
             fontsize=20, weight='bold', family='DejaVu Sans')
    fig.text(.025, .927, ('SAN ANDREAS STYLE · ' if style == 'san-andreas' else '') + 'Geocoded news mentions · all collected periods', color=muted, fontsize=11)
    ax = fig.add_axes([.285, .065, .70, .835], facecolor=bg)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.set_aspect('equal')
    ax.axis('off')
    if osm is not None:
        draw_osm(ax, osm, lambda p: pixel(p, center, zoom, width, height))
    elif basemap is not None:
        ax.imshow(basemap, extent=(0, width, height, 0), zorder=0)
    else:
        for x in range(0, width, 100):
            ax.axvline(x, color=palette['line'], lw=.4)
        for y in range(0, height, 100):
            ax.axhline(y, color=palette['line'], lw=.4)
        ax.text(20, 30, 'OFFLINE · no street basemap', color=muted, fontsize=10)
    unique = {}
    for row in accepted:
        s = row['selected']
        key = (s.get('provider_id'), tuple(s['representative_point']), s['precision'])
        item = unique.setdefault(key, {'selected': s, 'count': 0, 'categories': Counter()})
        item['count'] += 1
        item['categories'][row['event_type']] += 1
    # First extents, then points. No provider bbox is presented as a true event polygon.
    for item in unique.values():
        s = item['selected']
        bbox = s.get('bbox')
        if bbox and s['precision'] in {'district', 'neighbourhood', 'locality', 'street'}:
            w, south, e, north = bbox
            ring = [pixel(p, center, zoom, width, height) for p in [[w,south],[e,south],[e,north],[w,north]]]
            ax.add_patch(Polygon(ring, closed=True, fill=False, edgecolor=red, lw=1, alpha=.45, linestyle='--', zorder=1))
        if style == 'san-andreas' and s['precision'] in {'district', 'neighbourhood', 'locality'}:
            x, y = pixel(s['representative_point'], center, zoom, width, height)
            ax.text(x, y + 19, s.get('name', '').upper(), ha='center', color=fg,
                    fontsize=6, weight='bold', zorder=3,
                    bbox={'facecolor': bg, 'edgecolor': 'none', 'alpha': .85, 'pad': 1.5})
    symbols = marker_layout(unique, lambda p: pixel(p, center, zoom, width, height))
    for symbol in symbols:
        x, y = symbol['position']
        anchor = symbol['anchor']
        spec = marker_spec(symbol['category'])
        if math.dist((x, y), anchor) > 1:
            ax.plot([anchor[0], x], [anchor[1], y], color=fg, lw=.6, alpha=.8, zorder=4)
            ax.plot(anchor[0], anchor[1], marker='.', markersize=2.5, color=fg, zorder=4)
        broad = symbol['precision'] in {'district', 'neighbourhood', 'locality', 'street'}
        ax.scatter([x], [y], s=125, marker=spec['shape'], linewidths=1.2,
                   facecolors=panel if broad else spec['color'],
                   edgecolors=spec['color'] if broad else fg, zorder=6)
        ax.text(x, y + (1 if spec['shape'] == '^' else -1 if spec['shape'] == 'v' else 0),
                spec['letter'], ha='center', va='center', fontsize=6.5, weight='bold',
                color=spec['color'] if broad else '#fff7df', zorder=7)
    counts = Counter(r['status'] for r in rows)
    sidebar = fig.add_axes([.015, .065, .25, .835], facecolor=panel)
    sidebar.set_xticks([]); sidebar.set_yticks([])
    for spine in sidebar.spines.values():
        spine.set_edgecolor(palette['line'])
    y = .955
    def label(text, size=10, color=muted, gap=.035, weight='normal'):
        nonlocal y
        sidebar.text(.065, y, text, color=color, fontsize=size, va='top', weight=weight,
                     transform=sidebar.transAxes, linespacing=1.6)
        y -= gap
    label('GOLD BATCH', 9, gap=.04)
    label(f'{len(manifest["runs"])} source runs', 16, fg, .065, 'bold')
    label(f'{len(rows)} extracted mentions', 12, fg, .04)
    label(f'{len(accepted)} geocoded · {len(unique)} locations', 12, red, .05)
    label('NOT PLOTTED', 9, gap=.04)
    for status in ['needs_review', 'ambiguous', 'not_found', 'error']:
        label(f'{counts[status]:>3}   {status.replace("_", " ")}', 11, fg, .03)
    y -= .025
    label('GEOCODED CATEGORIES', 9, gap=.04)
    category_counts = Counter(r['event_type'] for r in accepted)
    legend_specs = MARKERS | {k: v for k, v in LEGACY_MARKERS.items() if category_counts[k]}
    for kind, spec in legend_specs.items():
        sidebar.scatter([.095], [y - .009], s=135, marker=spec['shape'],
                        facecolors=spec['color'], edgecolors=fg, linewidths=1,
                        transform=sidebar.transAxes, zorder=3)
        sidebar.text(.095, y - .009, spec['letter'], ha='center', va='center',
                     fontsize=7, weight='bold', color='#fff7df', transform=sidebar.transAxes, zorder=4)
        sidebar.text(.165, y, f"{category_counts[kind]:>2}  {spec['label']}",
                     va='top', color=fg, fontsize=9.5, transform=sidebar.transAxes)
        y -= min(.032, .19 / len(legend_specs))
    y -= .02
    label('MAP LEGEND', 9, gap=.035)
    label('Letter + shape = event category\nHollow = area / street representative\nLeader line ends at mapped location\n- - Provider extent, not a boundary', 8.5, fg, .11)
    full_dates = sum(bool(r.get('event_date')) for r in accepted)
    label(f'{full_dates} mapped mentions have full dates.', 9, gap=.035)
    label('Counts are not risk estimates.\nRepeated places may be different events.\nPoints are provider representatives,\nnot exact incident coordinates.\nNo verified district boundary layer.', 8.5, gap=.15)
    fig.text(.025, .026, f'Batch {manifest["batch_id"]} · © Google (geocoding) · ' +
             (osm['attribution'] if osm is not None else '© Mapbox © OpenStreetMap contributors' if basemap is not None else 'Offline coordinate rendering'),
             color=muted, fontsize=8)
    out.mkdir(parents=True, exist_ok=False)
    for suffix in ['png', 'svg']:
        fig.savefig(out / f'map.{suffix}', facecolor=bg, dpi=160)
    plt.close(fig)
    (out / 'index.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>News locations</title>'
        f'<body style="margin:0;background:{bg}"><img src="map.svg" alt="Geocoded news locations" style="width:100%;height:auto"></body></html>')
    (out / 'summary.json').write_text(json.dumps({'source_batch_manifest': str(batch_path.resolve()),
        'counts': dict(counts), 'n_geocoded_mentions': len(accepted), 'n_unique_locations': len(unique),
        'camera': {'longitude': lon, 'latitude': lat, 'zoom': zoom},
        'basemap': osm['source'] if osm is not None else 'mapbox/dark-v11' if basemap is not None else None,
        'theme': style, 'markers': legend_specs, 'n_markers': len(symbols),
        'marker_positions': symbols,
        'style_source': str(HERE / 'news_cartography.py'), 'created_at': datetime.now(UTC).isoformat()}, indent=2))
    return out / 'map.png'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch-manifest', type=Path, required=True)
    parser.add_argument('--city', choices=CITIES, default='mexico_city')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--vector-provider', choices=['mapbox', 'osm', 'geofabrik'], default='mapbox')
    parser.add_argument('--geofabrik-pbf', type=Path, help='Pinned local Geofabrik PBF for vector extraction')
    parser.add_argument('--style', choices=['san-andreas', 'webapp'], default='san-andreas')
    args = parser.parse_args(argv)
    load_dotenv(ROOT / '.env', override=False)
    out = args.out or ROOT / 'data/news_feed_aggregation/maps' / args.city / (args.batch_manifest.parent.name + ('_san_andreas_static' if args.style == 'san-andreas' else '_webapp_static'))
    try:
        print(f'Static map: {render(args.batch_manifest, args.city, out, offline=args.offline, style=args.style, vector_provider=args.vector_provider, geofabrik_pbf=args.geofabrik_pbf)}')
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f'Static render failed: {exc if isinstance(exc, ValueError) else type(exc).__name__}\n')


if __name__ == '__main__':
    main()
