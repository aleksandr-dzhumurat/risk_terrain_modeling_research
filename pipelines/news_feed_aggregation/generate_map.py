"""Generate a Mapbox HTML map of selected Gold locations (no API calls)."""

import argparse
import json
import math
import os
import re
import io
from datetime import UTC, datetime
import uuid
from pathlib import Path
from urllib.parse import quote

import httpx
from dotenv import load_dotenv

from .geocode import CITIES, ROOT
from .boundaries import load_boundaries, match_boundary
from shapely.geometry import shape, mapping
import hashlib
from PIL import Image, ImageDraw, ImageFont
from .taxonomy import canonical_event_type
from .event_dates import date_label

EVENT_LABELS = {'shooting': 'Shooting', 'arrest': 'Arrest', 'organised_crime': 'Organised crime report',
    'mass_event': 'Mass event / protest / riot / strike / blockade',
    'assault': 'Physical assault / fight', 'robbery': 'Robbery', 'homicide': 'Homicide', 'rape': 'Rape',
    'looting': 'Looting', 'extortion': 'Extortion', 'kidnapping': 'Kidnapping',
    'attack_on_driver': 'Attack on driver'}


def default_boundaries(city):
    root = ROOT / 'data/news_feed_aggregation/boundaries' / city
    # A curated city collection takes precedence over the initial district snapshot.
    for name in ['default.geojson'] + ([CITIES[city]['default_boundary']] if CITIES[city].get('default_boundary') else []):
        path = root / name
        if path.is_file():
            return path
    return None


def legend_entries(data):
    return [{'place': english_place(f['properties'].get('place_text') or 'Unknown place'),
             'date': date_label(f['properties']),
             'events': ', '.join(EVENT_LABELS.get(t, t) for t in sorted({canonical_event_type(t) for t in f['properties'].get('event_types', [])})),
             'quote': ' / '.join(f['properties'].get('quotes', [])),
             'extent': 'Area boundary; exact event location unknown' if f['properties'].get('geometry_role') == 'named_area_boundary'
                       else 'Approximate extent; location needs review',
             'url': f['properties'].get('url'), 'mentions': f['properties'].get('n_mentions', 1)}
            for f in data['features']]


def english_place(name):
    # Preserve proper place names; translate only administrative descriptors.
    name = re.sub(r'\balcald[ií]a\b', 'District', name, flags=re.I)
    return re.sub(r'\bcolonia\b', 'Neighbourhood', name, flags=re.I)


def add_static_legend(image_bytes, data):
    """Compose locally, retaining the basemap's bottom attribution strip."""
    image = Image.open(io.BytesIO(image_bytes)).convert('RGBA')
    if image.width < 400 or image.height < 300:
        raise ValueError('Static legend requires image at least 400x300')
    font = None
    for path in ['/System/Library/Fonts/Supplemental/Arial.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf']:
        if Path(path).is_file():
            font = ImageFont.truetype(path, 15)
            break
    font = font or ImageFont.load_default(size=15)
    overlay = Image.new('RGBA', image.size)
    draw = ImageDraw.Draw(overlay)
    width = min(430, image.width - 40)
    lines = ['NEWS LOCATIONS', 'Red fill: named area, not a risk estimate.']
    def wrap(text):
        result, current = [], ''
        for word in text.split():
            while draw.textlength(word, font=font) > width - 32:
                if current:
                    result.append(current); current = ''
                cut = max(1, len(word) // 2)
                while draw.textlength(word[:cut], font=font) > width - 32:
                    cut = max(1, cut - 1)
                result.append(word[:cut]); word = word[cut:]
            candidate = (current + ' ' + word).strip()
            if draw.textlength(candidate, font=font) > width - 32 and current:
                result.append(current); current = word
            else:
                current = candidate
        if current:
            result.append(current)
        return result
    entries = legend_entries(data)
    max_lines = (image.height - 85) // 21
    for index, entry in enumerate(entries):
        block = [''] + wrap(f'{index + 1}. {entry["place"]} — {entry["date"]}') + wrap(entry['events'])
        block += wrap(entry['extent'])
        if len(lines) + len(block) > max_lines - 2:
            lines += wrap(f'{len(entries) - index} more entries: see legend.json / HTML.')
            break
        lines += block
    if not entries:
        lines += ['No mapped events.']
    top = max(16, image.height - (24 + len(lines) * 21) - 42)
    draw.rounded_rectangle((16, top, 16 + width, top + 24 + len(lines) * 21), radius=12, fill=(255,255,255,220), outline=(80,80,80,100))
    for i, line in enumerate(lines):
        draw.text((32, top + 12 + i * 21), line, font=font, fill=(35,35,35,255))
    result = io.BytesIO()
    Image.alpha_composite(image, overlay).convert('RGB').save(result, format='PNG')
    return result.getvalue()


def latest_gold(root):
    runs = []
    for path in root.glob('*/manifest.json'):
        manifest = json.loads(path.read_text())
        if manifest.get('status') in {'complete', 'partial'} and (path.parent / 'places.jsonl').is_file():
            finished = datetime.fromisoformat(manifest['finished_at'].replace('Z', '+00:00'))
            if finished.tzinfo is None:
                raise ValueError('Gold finished_at requires timezone')
            runs.append((finished, path.parent.name, path.parent))
    if not runs:
        raise ValueError(f'No finalized Gold in {root}')
    return max(runs)[2]


def load_gold_batch(path, city):
    """Load an explicit union, retaining per-Gold provenance on every row."""
    manifest = json.loads(path.read_text())
    if manifest.get('layer') != 'gold_batch' or manifest.get('city') != city or manifest.get('status') != 'complete':
        raise ValueError('Expected a complete Gold batch manifest for the selected city')
    rows, seen = [], set()
    if not manifest.get('runs'):
        raise ValueError('Gold batch is empty')
    for run in manifest['runs']:
        gold_manifest = Path(run['gold_manifest'])
        source = gold_manifest.parent.resolve()
        if source in seen:
            raise ValueError('Duplicate Gold run in batch')
        seen.add(source)
        gold = json.loads(gold_manifest.read_text())
        if gold.get('city') != city or gold.get('status') != 'complete' or gold.get('input') != run['input']:
            raise ValueError('Gold manifest differs from batch')
        places = Path(run['places_jsonl']).resolve()
        if places != source / 'places.jsonl':
            raise ValueError('Gold places path differs from manifest directory')
        part = [json.loads(line) for line in places.read_text().splitlines() if line.strip()]
        from collections import Counter
        if dict(Counter(row['status'] for row in part)) != gold['counts'] or len(part) != gold['n_processed']:
            raise ValueError('Gold rows differ from manifest counts')
        rows.extend(dict(row, source_gold_run_id=source.name) for row in part)
    return manifest, rows


def build_features(rows, boundaries=()):
    features, skipped = [], {}
    grouped = {}
    for row in rows:
        row = dict(row,event_type=canonical_event_type(row.get('event_type')))
        selected = row.get('selected') or {}
        boundary = match_boundary(row, boundaries)
        bbox = selected.get('bbox')
        reason = None
        if row.get('status') != 'geocoded':
            reason = row.get('status', 'unknown')
        elif boundary:
            pass
        elif not isinstance(bbox, list) or len(bbox) != 4:
            reason = 'no_bbox'
        elif not all(type(x) in (int, float) and math.isfinite(x) for x in bbox):
            reason = 'invalid_bbox'
        elif not (-180 <= bbox[0] < bbox[2] <= 180 and -90 <= bbox[1] < bbox[3] <= 90):
            reason = 'invalid_bbox'
        if reason:
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        if boundary:
            geometry = boundary['geometry']
            role = 'named_area_boundary'
        else:
            w, s, e, n = bbox
            geometry = {'type': 'Polygon', 'coordinates': [[[w, s], [e, s], [e, n], [w, n], [w, s]]]}
            role = selected.get('extent_role') or 'provider_bbox'
        key = (json.dumps(geometry, sort_keys=True), date_label(row), row.get('url'))
        if key in grouped:
            props = grouped[key]['properties']
            props['n_mentions'] += 1
            props['event_types'] = sorted(set(props['event_types']) | {row.get('event_type', 'unknown')})
            if row.get('quote') and row['quote'] not in props['quotes']:
                props['quotes'].append(row['quote'])
            continue
        properties = {key: row.get(key) for key in ('place_text', 'event_type', 'event_date', 'event_year', 'event_month', 'event_day', 'date_precision', 'url')}
        properties.update(event_date_label=date_label(row))
        properties.update(precision=selected.get('precision'), geometry_role=role,
                          n_mentions=1, event_types=[row.get('event_type', 'unknown')],
                          quotes=[row['quote']] if row.get('quote') else [],
                          grouping='same_source_date_geometry; not confirmed event identity',
                          boundary_source=boundary['properties']['source'] if boundary else None,
                          attribution=boundary['properties'].get('attribution', '') if boundary else '')
        feature = {'type': 'Feature', 'geometry': geometry, 'properties': properties}
        features.append(feature)
        grouped[key] = feature
    return {'type': 'FeatureCollection', 'features': features}, skipped


def render(data, summary, city):
    # Escape HTML script delimiters even when article text contains markup.
    payload = json.dumps({'geojson': data, 'summary': summary, 'legend': legend_entries(data), 'map_style': CITIES[city]['map']['style'], 'bbox': CITIES[city]['bbox']}, ensure_ascii=False)
    return TEMPLATE.replace('__PAYLOAD__', payload.replace('<', '\\u003c').replace('>', '\\u003e').replace('&', '\\u0026'))


def static_request(data, city, token, width=1280, height=900):
    """Only geometry and styling are sent to Mapbox; no article text or URLs."""
    if not token:
        raise ValueError('MAPBOX_API_TOKEN is missing')
    overlays = []
    for feature in data['features']:
        precise = feature['properties'].get('geometry_role') == 'named_area_boundary'
        overlays.append({'type': 'Feature', 'geometry': mapping(shape(feature['geometry']).simplify(0.0001, preserve_topology=True)), 'properties': {
            'fill': '#e21d2d', 'fill-opacity': .3 if precise else 0,
            'stroke': '#b80016', 'stroke-width': 2}})
    base = 'https://api.mapbox.com/styles/v1/' + CITIES[city]['map']['style'] + '/static/'
    if overlays:
        overlay = {'type': 'FeatureCollection', 'features': overlays}
        encoded = quote(json.dumps(overlay, separators=(',', ':')), safe='')
        path = f'geojson({encoded})/auto'
    else:
        path = '[' + ','.join(map(str, CITIES[city]['bbox'])) + ']'
    request = httpx.Request('GET', f'{base}{path}/{width}x{height}.png',
                            params={'access_token': token, 'padding': 40})
    if len(str(request.url)) > 8192:
        raise ValueError('Static overlay exceeds Mapbox URL limit; use HTML for this run')
    return request


def download_static(data, city, token, width, height):
    request = static_request(data, city, token, width, height)
    try:
        with httpx.Client(timeout=60, follow_redirects=False) as client:
            response = client.send(request)
    except httpx.RequestError:
        raise ValueError('Mapbox static image network error') from None
    if response.status_code != 200:
        raise ValueError(f'Mapbox static image HTTP {response.status_code}')
    if not response.content.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('Mapbox did not return PNG')
    return response.content


TEMPLATE = '''<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>News locations — Mapbox</title>
<link href="https://api.mapbox.com/mapbox-gl-js/v3.35.0/mapbox-gl.css" rel="stylesheet">
<style>body{margin:0;font:15px system-ui}#map{height:100vh}aside{position:absolute;top:12px;left:12px;background:white;padding:16px;max-width:360px;z-index:1;border-radius:8px;box-shadow:0 2px 12px #777}input{width:95%;margin:8px 0}button{padding:8px}#status{white-space:pre-wrap}small{display:block;margin-top:10px}</style>
<div id="map"></div><section id="legend" style="position:absolute;right:12px;top:12px;max-width:360px;max-height:80vh;overflow:auto;background:rgba(255,255,255,.86);padding:16px;border-radius:10px;z-index:1"></section><aside><b>News locations</b>
<p>Red fill: named area boundary, not an event footprint or risk estimate. Dashed outlines: approximate provider bounds/viewport. Grouped mentions are not confirmed unique events.</p>
<label>Mapbox public token (pk.…):<input id="token" type="password" autocomplete="off"></label>
<button id="load">Load map</button><p id="status"></p>
<small>The token stays in this page's memory. Loading the basemap sends requests to Mapbox. Locations are embedded locally; no geocoding is performed.</small></aside>
<script src="https://api.mapbox.com/mapbox-gl-js/v3.35.0/mapbox-gl.js"></script>
<script>
const payload=__PAYLOAD__;
const legend=document.getElementById('legend');
const heading=document.createElement('b');heading.textContent='What was reported';legend.append(heading);
payload.legend.forEach((entry,i)=>{const item=document.createElement('div');item.style.borderTop='2px solid #e21d2d';item.style.marginTop='12px';
 for(const text of [(i+1)+'. '+entry.place+' · '+entry.date,entry.events,entry.extent]){const p=document.createElement('p');p.textContent=text;item.append(p);}
 try{const url=new URL(entry.url);if(['http:','https:'].includes(url.protocol)){const a=document.createElement('a');a.href=url.href;a.textContent='Source article';a.target='_blank';a.rel='noopener noreferrer';item.append(a);}}catch{}
 legend.append(item);});
const status=document.getElementById('status');
const summary=JSON.stringify(payload.summary,null,2);status.textContent=summary;
let map;
document.getElementById('load').onclick=()=>{
 const token=document.getElementById('token').value.trim();
 if(!token.startsWith('pk.')){status.textContent='Enter a public Mapbox token (pk.…).';return;}
 if(map)map.remove();
 mapboxgl.accessToken=token;
 map=new mapboxgl.Map({container:'map',style:'mapbox://styles/'+payload.map_style,bounds:[[payload.bbox[0],payload.bbox[1]],[payload.bbox[2],payload.bbox[3]]],fitBoundsOptions:{padding:50}});
 map.addControl(new mapboxgl.NavigationControl());
 map.on('error',()=>{status.textContent=summary+'\\nMapbox error: check token, URL restrictions and network access.';});
 map.on('load',()=>{
  map.addSource('locations',{type:'geojson',data:payload.geojson});
  map.addLayer({id:'areas',type:'fill',source:'locations',paint:{'fill-color':'#e21d2d','fill-opacity':['case',['==',['get','geometry_role'],'named_area_boundary'],0.3,0]}});
  map.addLayer({id:'outlines',type:'line',source:'locations',paint:{'line-color':'#b80016','line-width':2,'line-dasharray':[2,2]}});
  if(payload.geojson.features.length){const bounds=new mapboxgl.LngLatBounds();payload.geojson.features.forEach(f=>{const visit=c=>{if(typeof c[0]==='number')bounds.extend(c);else c.forEach(visit)};visit(f.geometry.coordinates)});map.fitBounds(bounds,{padding:90,maxZoom:14});}
  map.on('mouseenter','areas',()=>map.getCanvas().style.cursor='pointer');
  map.on('mouseleave','areas',()=>map.getCanvas().style.cursor='');
  map.on('click','areas',e=>{
   const box=document.createElement('div');
   e.features.forEach(f=>{const p=f.properties;const text=document.createElement('p');text.textContent=[p.place_text,p.event_type,p.event_date_label,p.precision,p.geometry_role,p.event_types, p.n_mentions+' mentions',p.boundary_source,p.attribution].filter(Boolean).join(' · ');box.append(text);
    try{const url=new URL(p.url);if(['https:','http:'].includes(url.protocol)){const a=document.createElement('a');a.href=url.href;a.target='_blank';a.rel='noopener noreferrer';a.textContent='Source article';box.append(a);}}catch{}
   });new mapboxgl.Popup().setLngLat(e.lngLat).setDOMContent(box).addTo(map);
  });status.textContent=summary;
 });
};
</script></html>'''


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--city', choices=CITIES, default='mexico_city')
    parser.add_argument('--gold-root', type=Path)
    source_options = parser.add_mutually_exclusive_group()
    source_options.add_argument('--run', type=Path, help='Pin a particular Gold run')
    source_options.add_argument('--batch-manifest', type=Path, help='Map every Gold run pinned in this batch')
    parser.add_argument('--out', type=Path, help='New output directory (must not exist)')
    parser.add_argument('--force', action='store_true', help='Regenerate in a new timestamped directory; keep previous maps')
    boundary_options = parser.add_mutually_exclusive_group()
    boundary_options.add_argument('--boundaries', type=Path, help='Override automatic city boundary snapshot')
    boundary_options.add_argument('--no-boundaries', action='store_true', help='Disable automatic city boundaries')
    parser.add_argument('--static', action='store_true', help='Also download map.png from Mapbox (billed API request)')
    parser.add_argument('--env-file', type=Path, default=ROOT / '.env')
    parser.add_argument('--width', type=int)
    parser.add_argument('--height', type=int)
    args = parser.parse_args(argv)
    args.width = args.width if args.width is not None else CITIES[args.city]['map']['width']
    args.height = args.height if args.height is not None else CITIES[args.city]['map']['height']
    if not (1 <= args.width <= 1280 and 1 <= args.height <= 1280):
        parser.error('width and height must be between 1 and 1280')
    load_dotenv(args.env_file, override=False)
    try:
        if args.boundaries is None and not args.no_boundaries:
            args.boundaries = default_boundaries(args.city)
        if args.boundaries:
            print(f'Boundaries: {args.boundaries}')
        elif not args.no_boundaries:
            print('No local boundary snapshot found; approximate extents will be shown without fill.')
        source = args.batch_manifest.parent if args.batch_manifest else args.run or latest_gold(args.gold_root or ROOT / 'data/news_feed_aggregation/gold' / args.city)
        if args.batch_manifest:
            source_manifest, rows = load_gold_batch(args.batch_manifest, args.city)
        else:
            source_manifest = json.loads((source / 'manifest.json').read_text())
            rows = [json.loads(line) for line in (source / 'places.jsonl').read_text().splitlines() if line.strip()]
        if source_manifest.get('city', source_manifest.get('input', {}).get('city', args.city)) != args.city:
            raise ValueError('Gold city differs from --city')
        data, skipped = build_features(rows, load_boundaries(args.boundaries))
        summary = {'source_run': source.name, 'n_mentions': len(rows), 'n_polygons': len(data['features']), 'skipped': skipped, 'n_unique_geometries': len({json.dumps(f['geometry'], sort_keys=True) for f in data['features']}), 'n_grouped_mentions': sum(f['properties']['n_mentions'] for f in data['features']), 'source_status': source_manifest.get('source_status'), 'static_simplification_degrees': 0.0001 if args.static else None, 'boundary_snapshot_sha256': hashlib.sha256(args.boundaries.read_bytes()).hexdigest() if args.boundaries else None}
        if args.batch_manifest:
            summary.update(source_batch_manifest=str(args.batch_manifest.resolve()),
                source_batch_sha256=hashlib.sha256(args.batch_manifest.read_bytes()).hexdigest(),
                n_gold_runs=len(source_manifest['runs']))
        out = args.out or ROOT / 'data/news_feed_aggregation/maps' / args.city / (source.name + ('_static' if args.static else ''))
        if args.force:
            suffix = datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:8]
            out = out.with_name(out.name + '_' + suffix)
        if out.exists():
            raise ValueError('Output directory already exists; choose --out')
        image = download_static(data, args.city, os.environ.get('MAPBOX_API_TOKEN', '').strip(), args.width, args.height) if args.static else None
        out.mkdir(parents=True, exist_ok=False)
        for name, value in [('locations.geojson', data), ('summary.json', summary)]:
            (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
        (out / 'index.html').write_text(render(data, summary, args.city), encoding='utf-8')
        if image is not None:
            (out / 'map.png').write_bytes(add_static_legend(image, data))
            print(f'Static map: {out / "map.png"}')
        print(f'Map: {out / "index.html"}')
        (out / 'legend.json').write_text(json.dumps(legend_entries(data), ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(summary, ensure_ascii=False))
        return 0
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f'{exc}\n' if isinstance(exc, ValueError) and not isinstance(exc, json.JSONDecodeError) else 'Map generation failed; check input and choose a new output directory.\n')


if __name__ == '__main__':
    raise SystemExit(main())
