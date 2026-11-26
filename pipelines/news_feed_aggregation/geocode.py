"""Build local Gold: accepted Silver mentions enriched with Geoapify or Google geocoding."""

import argparse
import asyncio
import hashlib
import json
import math
import os
import re
import unicodedata
import uuid
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv

from . import google_api, geoapify_api, observability as obs
from .validation import serbian_latin
from .taxonomy import canonical_event_type
from .place_quality import generic_reference, is_institution, institution_query, identity_words, location_plan, acronym_matches, multiple_locations, district_check, match_text, structured_address_match
from .geo_entities import explicit_outside_context
from .event_geography import outside_city_place
from .collect import write_json

from .cities import ROOT, CITIES
VERSION = 'google_geocoding_gold_v9'
PRECISIONS = {'poi': 'poi', 'address': 'address', 'street': 'street', 'neighborhood': 'neighbourhood',
              'locality': 'locality', 'district': 'district', 'place': 'city',
              'region': 'region', 'country': 'country', 'postcode': 'postcode'}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def latest_silver(root):
    candidates = []
    for folder in root.glob('*'):
        path = folder / 'manifest.json'
        if not path.is_file():
            continue
        manifest = json.loads(path.read_text())
        if manifest.get('status') not in {'complete', 'partial'} or not (folder / 'mentions.jsonl').is_file():
            continue
        finished = datetime.fromisoformat(manifest['finished_at'].replace('Z', '+00:00'))
        if finished.tzinfo is None:
            raise ValueError('Silver completion timestamp must include timezone')
        candidates.append((finished, folder.resolve(), manifest))
    if not candidates:
        raise ValueError(f'No finalized Silver with mentions.jsonl in {root}')
    return max(candidates, key=lambda item: (item[0], item[1].name))[1:]


def load_silver_manifest(path, city):
    path = path.resolve()
    if path.name != 'manifest.json':
        raise ValueError('--manifest must point to Silver manifest.json')
    manifest = json.loads(path.read_text())
    if manifest.get('city', city) != city:
        raise ValueError('Silver city differs from --city')
    if manifest.get('status') not in {'complete', 'partial'} or not (path.parent / 'mentions.jsonl').is_file():
        raise ValueError('Silver must be finalized and contain mentions.jsonl')
    return path.parent, manifest


def words(text):
    text = unicodedata.normalize('NFKD', serbian_latin(match_text(text)))
    text = ''.join(c for c in text if not unicodedata.combining(c))
    return set(re.findall(r'[^\W_]+', text)) - {'alcaldia', 'colonia', 'zona', 'de', 'la', 'el', 'en', 'district', 'opstina', 'gradska', 'naselje'}


def classify(response, place_text, city, geo_entity=None, district_features=None):
    plan = location_plan(place_text, geo_entity)
    candidates = []
    seen = set()
    for feature in response['features']:
        try:
            props = feature['properties']
            lon, lat = feature['geometry']['coordinates']
            if feature['geometry']['type'] != 'Point' or not all(type(x) in (int, float) and math.isfinite(x) for x in (lon, lat)):
                continue
            west, south, east, north = city['bbox']
            if not (west <= lon <= east and south <= lat <= north):
                continue
            country = props.get('context', {}).get('country', {}).get('country_code', '').lower()
            if country != city['country_code']:
                continue
            feature_type = (google_api.google_feature_type(props.get('provider_types', []))
                            if props.get('lookup_method') == 'google_places_text_search' else props['feature_type'])
            precision = PRECISIONS.get(feature_type, 'unknown')
            if feature_type == 'street' and props.get('coordinates', {}).get('accuracy') == 'intersection':
                precision = 'intersection'
            key = props.get('provider_id') or props.get('mapbox_id') or feature.get('id') or (lon, lat, props.get('name'))
            if key in seen:
                continue
            seen.add(key)
            wanted = words(plan['name'])
            name = props.get('name', '')
            components = props.get('address_components') or []
            if city['country_code'] == 'mx':
                states = ([c.get('long_name', c.get('longText', '')) for c in components if 'administrative_area_level_1' in c.get('types', [])]
                          if isinstance(components, list) else [components.get('state', '')])
                from .place_quality import normalized
                if any(normalized(state) in {'estado de mexico', 'mexico', 'oaxaca'} for state in states):
                    continue
            overlap = len(wanted & words(name)) / len(wanted) if wanted else 0
            candidates.append({'provider_id': props.get('provider_id') or props.get('mapbox_id'), 'name': name,
                'formatted': props.get('full_address') or props.get('place_formatted'),
                'feature_type': feature_type, 'precision': precision,
                'representative_point': [lon, lat], 'point_role': 'provider_feature_representative_point',
                'bbox': feature.get('bbox') or props.get('bbox'), 'extent_role': props.get('extent_role', 'bbox'), 'name_token_overlap': overlap,
                'match_code': props.get('match_code'), 'datasource': props.get('datasource'),
                'type_compatible': props.get('type_compatible', True),
                **{k: props.get(k) for k in ('provider_types', 'address_components', 'partial_match',
                    'location_accuracy', 'provider_rank', 'lookup_method', 'attributions')}, 'administrative_membership_verified': False})
        except (KeyError, TypeError, ValueError, AttributeError):
            continue
    if not candidates:
        return {'status': 'not_found', 'candidates': []}
    if outside_city_place(place_text, 'mexico_city' if city['country_code'] == 'mx' else 'belgrade') or explicit_outside_context(geo_entity, 'mexico_city' if city['country_code'] == 'mx' else 'belgrade'):
        return {'status': 'needs_review', 'review_reasons': ['external_location_context'], 'candidates': candidates}
    if multiple_locations(place_text):
        return {'status': 'needs_review', 'local_map_eligible': False, 'review_reasons': ['multiple_location_entities'], 'candidates': candidates}
    if generic_reference(place_text) or plan['relation'] in {'near', 'route', 'city_only'} or plan['kind'] == 'city':
        return {'status': 'needs_review', 'review_reasons': ['generic_or_relative_location'], 'candidates': candidates}
    if all(not c['type_compatible'] for c in candidates):
        return {'status': 'needs_review', 'local_map_eligible': False,
                'review_reasons': ['provider_type_mismatch'], 'candidates': candidates}
    institution = plan['poi']
    wanted_identity = identity_words(institution_query(plan['name'], city['country_code']))
    for candidate in candidates:
        found_identity = identity_words(candidate['name'])
        candidate['structured_address_match'] = structured_address_match(plan['query'].split(',')[0], candidate.get('address_components')) if plan['kind'] == 'address' else False
        candidate['identity_name_overlap'] = len(wanted_identity & found_identity) / len(wanted_identity) if wanted_identity else 0
    usable = [c for c in candidates if c['type_compatible'] and c['precision'] in {'poi', 'address', 'street', 'intersection', 'neighbourhood', 'locality', 'district'}
              and (c['identity_name_overlap'] >= .8 and (c['precision'] == 'poi' or (c['precision'] == 'address' and c.get('lookup_method') == 'google_places_text_search')) if institution else (c['name_token_overlap'] >= .6 or c['structured_address_match']))
              and acronym_matches(place_text, c['name'])
              and (c['match_code'] or {}).get('confidence') != 'low'
              and not (plan['kind'] in {'neighbourhood', 'district'} and c['precision'] not in {'district', 'neighbourhood', 'locality'})
              and not (plan['kind'] == 'intersection' and c['precision'] != 'intersection')
              and not (plan['kind'] == 'street' and c['precision'] not in {'street', 'intersection'})
              and not (plan['kind'] == 'address' and c['precision'] not in {'address', 'poi'})]
    for candidate in usable:
        candidate['source_district_check'] = district_check(place_text, geo_entity, candidate.get('address_components'), city['country_code'])
        if candidate['source_district_check'] == 'unconfirmed' and district_features and candidate['precision'] in {'poi', 'address', 'intersection'}:
            from shapely.geometry import Point
            hits = [props for props, geom in district_features if geom.contains(Point(candidate['representative_point']))]
            if len(hits) == 1:
                candidate['source_district_check'] = district_check(place_text, geo_entity,
                    [{'types': ['administrative_area_level_3'], 'long_name': hits[0]['name']}], city['country_code'])
                candidate['district_check_source'] = hits[0]['source']
                candidate['district_check_method'] = 'point_in_polygon'
    district_rejected = [c for c in usable if c['source_district_check'] in {'conflict', 'unconfirmed'}]
    usable = [c for c in usable if c['source_district_check'] not in {'conflict', 'unconfirmed'}]
    if not usable and district_rejected:
        reason = 'source_provider_district_conflict' if any(c['source_district_check'] == 'conflict' for c in district_rejected) else 'source_district_unconfirmed'
        return {'status': 'needs_review', 'local_map_eligible': False, 'review_reasons': [reason], 'candidates': candidates}
    from .place_quality import address_conflict
    conflicts = [c for c in usable if address_conflict(plan['query'].split(',')[0] if plan['kind'] == 'address' else (geo_entity or {}).get('address_text'), c.get('address_components'))]
    usable = [c for c in usable if c not in conflicts]
    if not usable and conflicts:
        return {'status': 'needs_review', 'local_map_eligible': False, 'review_reasons': ['source_provider_address_conflict'], 'candidates': candidates}
    if len(usable) == 1:
        selected = usable[0]
        # An explicit broad area must not silently become an address.
        if plan['kind'] in {'neighbourhood', 'district'} and selected['precision'] in {'poi', 'address', 'street', 'intersection'}:
            return {'status': 'needs_review', 'candidates': candidates}
        return {'status': 'geocoded', 'local_map_eligible': True, 'selected': selected, 'candidates': candidates}
    return {'status': 'ambiguous' if len(usable) > 1 else 'needs_review',
            'local_map_eligible': False, 'review_reasons': ['multiple_matches' if len(usable) > 1 else
                'institution_identity_unconfirmed' if institution else 'insufficient_precision_or_match'], 'candidates': candidates}


async def geocode_mentions(source, source_manifest, out_root, city, *, force=False, limit=None, provider="google", boundaries=None, result_out=None, reuse_only=False, osm_index=None):
    if provider not in {"google", "geoapify"}:
        raise ValueError("Unknown geocoder provider")
    version = VERSION if provider == "google" else geoapify_api.VERSION
    if osm_index is not None and provider != 'google':
        raise ValueError('--osm-index currently supports Google only')
    from .osm_prefilter import load_index
    osm = load_index(str(osm_index.resolve()), city) if osm_index else None
    raw = (source / 'mentions.jsonl').read_bytes()
    manifest_raw = (source / 'manifest.json').read_bytes()
    fingerprint = {'source_run': source.name, 'mentions_sha256': sha(raw),
                   'source_manifest_sha256': sha(manifest_raw), 'geocoder_version': version,
                   'city': city, 'limit': limit,
                   'city_config_sha256': sha(json.dumps(CITIES[city], sort_keys=True).encode()),
                   'boundaries_sha256': sha(boundaries.read_bytes()) if boundaries else None}
    if osm:
        fingerprint['osm_prefilter'] = {'version': osm.meta['version'], 'index_sha256': osm.sha256}
    from .geocode_districts import load_districts, district_membership
    district_features = load_districts(boundaries, city) if boundaries else []
    if not force:
        for prior in sorted(out_root.glob('*/manifest.json'), reverse=True):
            m = json.loads(prior.read_text())
            if m.get('status') == 'complete' and m.get('input') == fingerprint:
                if result_out is not None:
                    result_out.update(path=prior.parent.resolve(), manifest=m, reused=True)
                print(f'SKIPPED: matching geocoding run: {prior.parent}')
                return 0
    if reuse_only:
        raise ValueError(f'No complete matching Gold for Silver {source.name}; manifest-only mode makes no API calls')
    token_env = 'GOOGLE_MAPS_API_KEY' if provider == 'google' else 'GEOAPIFY_TOKEN'
    token = os.environ.get(token_env, '').strip()
    if not token:
        raise ValueError(f'{token_env} is missing or empty')
    rows = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    if limit is not None:
        rows = rows[:limit]
    run_id = datetime.now(UTC).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:8]
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=False)
    if result_out is not None:
        result_out.update(path=out.resolve(), reused=False)
    write_json(out / 'run.json', {'layer': 'gold', 'input': fingerprint, 'source_path': str(source),
        'source_status': source_manifest['status'], 'provider': provider, 'storage_policy': f'{provider}_geocoding_terms_apply', 'city_config': CITIES[city],
        'started_at': datetime.now(UTC).isoformat()})
    cache, result_rows = {}, []
    print(f'Silver: {source}')
    async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
        for index, mention in enumerate(rows):
            place_text = mention.get('place_text')
            if not isinstance(place_text, str) or not place_text.strip():
                raise ValueError('Accepted Silver mention has no place_text')
            key = json.dumps({'place': ' '.join(place_text.casefold().split()), 'geo_entity': mention.get('geo_entity')}, ensure_ascii=False, sort_keys=True)
            if key not in cache:
                query_id = sha(key.encode())
                config = CITIES[city]
                with obs.span(f'{provider}.geocode', run_type='tool',
                              metadata={'query_id': query_id, 'city': city, 'provider': provider}) as trace:
                    adapter = google_api if provider == 'google' else geoapify_api
                    credentials = {'google_api_key': token} if provider == 'google' else {'geoapify_token': token}
                    plan = location_plan(place_text, mention.get('geo_entity'))
                    if provider == 'geoapify':
                        credentials['plan'] = plan
                    lookup = google_api.search_place_candidates if provider == 'google' and plan['poi'] else adapter.forward_geocode_candidates
                    hint = osm.hint(plan, mention.get('geo_entity')) if osm else None
                    query = hint['query'] if hint and hint['applied'] else plan['query']
                    bounds = hint['bbox'] if hint and hint['applied'] else config['bbox']
                    center = hint['center'] if hint and hint['applied'] else config.get('center')
                    if hint and hint['applied'] and plan['poi']:
                        credentials['bias_radius'] = 1500.0
                    result = await lookup(query,
                        city=config['name'], country_code=config['country_code'], bbox=bounds,
                        language=config['language'], client=client, center=center, **credentials)
                    if hint:
                        hint['provider_query'] = query
                        # Keep the baseline as a fallback; an OSM hint is not proof.
                        if hint['applied'] and result['status'] == 'ok' and classify(result['response'], place_text, config, mention.get('geo_entity'), district_features)['status'] != 'geocoded':
                            credentials.pop('bias_radius', None)
                            baseline = await lookup(plan['query'], city=config['name'], country_code=config['country_code'], bbox=config['bbox'], language=config['language'], client=client, center=config.get('center'), **credentials)
                            hint['baseline_fallback_status'] = baseline['status']
                            if baseline['status'] == 'ok':
                                result['response']['features'].extend(baseline['response']['features'])
                        result['osm_prefilter'] = hint
                    trace.outputs = {'status': result['status'], 'http_status': result.get('http_status'),
                                     'n_attempts': len(result.get('attempts', [])),
                                     'n_candidates': len(result.get('response', {}).get('features', []))}
                    if result['status'] == 'error':
                        trace.error = result.get('error', 'GeocoderError')
                result['fetched_at'] = datetime.now(UTC).isoformat()
                # No access_token, request URL, HTTP exception or credentials are persisted.
                cache[key] = (classify(result['response'], place_text, config, mention.get('geo_entity'), district_features) if result['status'] == 'ok'
                              else {'status': 'error', 'error': result.get('error'),
                                    'http_status': result.get('http_status'), 'candidates': []})
                if osm:
                    hint = result['osm_prefilter']
                    cache[key]['osm_prefilter'] = hint
                    if hint['applied'] and cache[key]['status'] == 'geocoded':
                        lon, lat = cache[key]['selected']['representative_point']
                        w,s,e,n = hint['bbox']
                        compatible = w <= lon <= e and s <= lat <= n
                        hint['google_point_in_hint_bounds'] = compatible
                        if not compatible:
                            cache[key].update(status='needs_review', local_map_eligible=False,
                                review_reasons=['osm_google_location_conflict'])
                            cache[key].pop('selected', None)
                write_json(out / f'{query_id}.response.json', result)
            entry = {**mention, 'event_type': canonical_event_type(mention.get('event_type')), 'source_row_index': index, 'page_id': mention.get('page_id'),
                'mention_index': mention.get('mention_index'), 'source_mention_index': mention.get('source_mention_index'),
                'place_text': place_text, 'geocoder': f'{provider}_geocoding', 'geocoder_version': version,
                **cache[key]}
            entry.setdefault('local_map_eligible', entry['status'] == 'geocoded')
            entry['administrative_membership'] = district_membership(entry, district_features)
            result_rows.append(entry)
            print(f'{index+1}/{len(rows)}: {entry["status"]}')
            if entry.get('http_status') in {401, 403, 429} or entry.get('error') in {'OVER_QUERY_LIMIT', 'OVER_DAILY_LIMIT', 'REQUEST_DENIED'}:
                break
    with (out / 'places.jsonl').open('x', encoding='utf-8') as f:
        for row in result_rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    counts = Counter(r['status'] for r in result_rows)
    complete = len(result_rows) == len(rows) and counts['error'] == 0
    write_json(out / 'manifest.json', {'layer': 'gold', 'city': city, 'status': 'complete' if complete else 'partial',
        'input': fingerprint, 'source_status': source_manifest['status'], 'n_selected': len(rows),
        'n_processed': len(result_rows), 'n_unique_queries': len(cache), 'counts': dict(counts),
        'n_local_map_eligible': sum(r.get('local_map_eligible', False) for r in result_rows),
        'precision_counts': dict(Counter((r.get('selected') or {}).get('precision', 'unconfirmed') for r in result_rows)),
        'n_administrative_membership_verified': sum(r['administrative_membership'].get('status') == 'verified' for r in result_rows),
        'finished_at': datetime.now(UTC).isoformat()})
    print(f'Gold JSON: {out}')
    if result_out is not None:
        result_out['manifest'] = json.loads((out / 'manifest.json').read_text())
    return 0 if complete else 1


@obs.observe('gold.geocode')
def run(args):
    base = ROOT / 'data/news_feed_aggregation'
    if args.manifest:
        source, manifest = load_silver_manifest(args.manifest, args.city)
    else:
        source, manifest = latest_silver(args.silver_root or base / 'silver' / args.city)
    if manifest.get('city', args.city) != args.city:
        raise ValueError('Silver city differs from --city')
    obs.annotate(source_silver_run_id=source.name, geocoder_version=VERSION if args.provider == "google" else geoapify_api.VERSION, city=args.city, provider=args.provider)
    out = args.out or base / 'gold' / args.city
    return asyncio.run(geocode_mentions(source, manifest, out, args.city, force=args.force, limit=args.limit, provider=args.provider, boundaries=args.boundaries, osm_index=args.osm_index))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', type=Path, default=ROOT / '.env')
    parser.add_argument('--city', choices=CITIES, default='mexico_city')
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument('--silver-root', type=Path)
    inputs.add_argument('--manifest', type=Path, help='Pin one Silver manifest.json')
    parser.add_argument('--provider', choices=['google', 'geoapify'], default='geoapify')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--boundaries', type=Path, help='Verified alcaldía GeoJSON with name/source/city/level=alcaldia')
    parser.add_argument('--osm-index', type=Path, help='Pinned local OSM SQLite index for Google pre-search')
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    load_dotenv(args.env_file, override=False)
    try:
        obs.configure()
        return run(args)
    except ValueError as exc:
        parser.exit(1, f'{exc}\n')
    except (KeyError, OSError):
        parser.exit(1, 'Geocoding failed: check input files, city and geocoder token configuration.\n')
    finally:
        obs.flush()


if __name__ == '__main__':
    raise SystemExit(main())
