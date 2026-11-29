"""Build a standalone interactive San Andreas news map without network requests."""
import argparse
from collections import Counter
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from shapely.geometry import Point, Polygon
from ..generate_map import load_gold_batch
from ..event_dates import date_label
from ..cities import ROOT, CITIES
from .news_cartography import marker_spec

EXCLUDED = {'mass_event', 'protest_blockade', 'transport_strike'}
HERE = Path(__file__).resolve().parent
MAP_INPUTS = ROOT / 'data' / 'news_feed_aggregation' / 'maps' / 'inputs'
DEFAULT_TRANSLATIONS = MAP_INPUTS / 'news_descriptions_en.json'
DEFAULT_DISTRICTS = MAP_INPUTS / 'mexico_city_districts.json'


def count_district_crimes(districts, features):
    """Assign each mapped crime mention to at most one borough."""
    polygons = [Polygon(district['rings'][0]) for district in districts]
    counts = [Counter() for _ in districts]
    for feature in features:
        category = feature['category']
        if category == 'arrest':
            continue
        point = Point(feature['point'])
        for polygon, district_counts in zip(polygons, counts):
            if polygon.covers(point):
                district_counts[category] += 1
                break
    return [dict(district, crime_counts=dict(counts_by_type), crime_total=sum(counts_by_type.values()))
            for district, counts_by_type in zip(districts, counts)]


def build(manifest, basemap, translations, out, city='mexico_city', *, source_quotes=False,
          period_label=None, district_path=DEFAULT_DISTRICTS):
    batch, rows = load_gold_batch(manifest, city)
    districts = json.loads(district_path.read_text()) if city == 'mexico_city' else None
    descriptions = {} if source_quotes else json.loads(translations.read_text())
    selected = [r for r in rows if r['status'] == 'geocoded' and r['event_type'] not in EXCLUDED]
    if not selected:
        raise ValueError('No eligible geocoded crime mentions')
    features = []
    for row in selected:
        description = row['quote'] if source_quotes else descriptions.get(row['quote'])
        if not description:
            label = 'source quote' if source_quotes else 'reviewed English description'
            raise ValueError(f'Missing {label} for ' + row['page_id'])
        features.append(dict(point=row['selected']['representative_point'],
            category=row['event_type'], marker=marker_spec(row['event_type']),
            description=description, place=row['selected']['name'],
            date=date_label(row),
            precision=row['selected']['precision'], url=row['url'], page_id=row['page_id']))
    raw = json.loads(basemap.read_text())
    west, south, east, north = raw['bbox']
    if not all(west <= f['point'][0] <= east and south <= f['point'][1] <= north for f in features):
        raise ValueError('Basemap cache does not cover all selected locations; extract a wider OSM region')
    # Keep local OSM vectors; round only display geometry, never Gold anchors.
    elements = []
    for e in raw['elements']:
        item = dict(tags=e['tags'])
        if e.get('polygon_rings'):
            item['rings'] = [[[round(x,6),round(y,6)] for x,y in ring] for ring in e['polygon_rings']]
        elif e.get('geometry'):
            item['line'] = [[round(p['lon'],6),round(p['lat'],6)] for p in e['geometry']]
        else:
            continue
        elements.append(item)
    summary = dict(source_manifest=str(manifest.resolve()), source_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        city=city, excluded_categories=sorted(EXCLUDED), n_source_mentions=len(rows),
        n_displayed_mentions=len(features), n_unique_locations=len({tuple(f['point']) for f in features}),
        categories=dict(Counter(f['category'] for f in features)),
        precision_counts=dict(Counter(f['precision'] for f in features)),
        skipped_statuses=dict(Counter(r['status'] for r in rows if r['status']!='geocoded')),
        excluded_geocoded=sum(r['status']=='geocoded' and r['event_type'] in EXCLUDED for r in rows),
        basemap=str(basemap.resolve()),
        translation_policy=('original source quotes without translation' if source_quotes else
                            'reviewed English paraphrases of source quotes; proper place names retained'),
        created_at=datetime.now(UTC).isoformat())
    if districts:
        summary.update(n_administrative_districts=len(districts['districts']),
                       administrative_boundaries_source=districts['source'])
    district_counts = count_district_crimes(districts['districts'], features) if districts else []
    if period_label:
        summary['period_label'] = period_label
    summary['n_heatmap_crime_mentions'] = sum(district['crime_total'] for district in district_counts)
    payload=dict(features=features,elements=elements,summary=summary,districts=district_counts)
    encoded=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<','\u003c')
    # Escape script delimiters even when text comes from an external publication.
    encoded=encoded.replace(chr(60), r'\u003c')
    html=(HERE/'news_interactive.html').read_text().replace('__NEWS_DATA__',encoded)
    out.mkdir(parents=True,exist_ok=False)
    (out/'index.html').write_text(html)
    copyfile(HERE / 'link-preview.jpg', out / 'link-preview.jpg')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(f'Interactive map: {out.resolve() / "index.html"}')
    print(json.dumps(summary,ensure_ascii=False))
    return out/'index.html'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch-manifest',type=Path,required=True)
    p.add_argument('--basemap',type=Path,required=True,help='Local Geofabrik vector cache JSON')
    descriptions = p.add_mutually_exclusive_group()
    descriptions.add_argument('--translations',type=Path,default=DEFAULT_TRANSLATIONS)
    descriptions.add_argument('--source-quotes',action='store_true',help='Use original source quotes instead of English descriptions')
    p.add_argument('--city',choices=CITIES,default='mexico_city')
    p.add_argument('--districts',type=Path,default=DEFAULT_DISTRICTS,help='Local Mexico City district boundaries JSON')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--period-label', help='Coverage period shown under the map title')
    a=p.parse_args()
    build(a.batch_manifest,a.basemap,a.translations,a.out,a.city,source_quotes=a.source_quotes,
          period_label=a.period_label, district_path=a.districts)


if __name__=='__main__':
    main()
