"""Geoapify forward geocoding adapter; never persist request URLs or API keys."""

import asyncio
import os
import re
import json
import time

import httpx

from .place_quality import institution_query, normalized, identity_words

VERSION = 'geoapify_geocoding_gold_v8'


def query_strategies(address, city, country_code, plan=None):
    plan = plan or {}
    kind = plan.get('kind', 'unknown')
    name = plan.get('name') or address.split(',')[0]
    requested_type = ('street' if kind == 'street' else 'locality' if kind in
        {'neighbourhood', 'district', 'city'} else 'amenity' if plan.get('poi') else None)
    base = {'type': requested_type} if requested_type else {}
    country = {'mx':'Mexico', 'rs':'Serbia'}.get(country_code.lower(), country_code)
    structured = None
    if kind == 'street':
        structured = dict(base, street=name, city=city, country=country)
    elif kind == 'address':
        primary = address.split(',')[0]
        number = re.search(r'(?<!\w)\d+[A-Za-z]?(?!\w)', primary)
        if number:
            street = (primary[:number.start()] + primary[number.end():]).strip()
            street = re.sub(r'(?i)\b(?:número|numero|num|no)\.?\s*|#', '', street).strip()
            street = re.sub(r'(?i)^de\s+(?:la\s+|el\s+)?', '', street).strip()
            if street:
                structured = dict(street=street, housenumber=number[0], city=city, country=country)
    elif plan.get('poi'):
        structured = dict(base, name=institution_query(name, country_code), city=city, country=country)
    # Rich, typed first query for administrative areas; no guessed district parameter.
    variants = []
    if structured:
        variants.append(('structured', structured))
    for label, text in [('context', address), ('anchor', name)]:
        parts, seen = [], set()
        for part in (text + ', ' + city).split(','):
            part = part.strip()
            key = normalized(part)
            if key and key not in seen:
                parts.append(part)
                seen.add(key)
        variants.append((label, dict(base, text=institution_query(', '.join(parts), country_code))))
    result, seen = [], set()
    for label, params in variants:
        key = json.dumps(params, sort_keys=True)
        if key not in seen:
            result.append((label, params))
            seen.add(key)
    return result[:3]


def compatible_type(kind, result_type):
    expected = {'street': {'street'}, 'address': {'building'},
                'intersection': set(),  # A generic forward result cannot establish a crossing.
                'neighbourhood': {'suburb', 'district', 'county'},
                'district': {'suburb', 'district', 'county'}, 'city': {'city'}}
    if kind in expected:
        return result_type in expected[kind]
    if kind in {'poi', 'park', 'museum', 'stadium', 'institution'}:
        return result_type in {'amenity', 'building'}
    return True


async def forward_geocode_candidates(address, *, city, country_code, bbox, language,
                                     geoapify_token=None, client=None, center=None, plan=None):
    token = geoapify_token or os.environ.get('GEOAPIFY_TOKEN', '').strip()
    if not token:
        raise ValueError('GEOAPIFY_TOKEN is missing or empty')
    common = dict(format='geojson', lang=language, limit=5,
        bias=f'proximity:{center[0]},{center[1]}' if center else 'countrycode:none',
        filter=f'countrycode:{country_code.lower()}|rect:' + ','.join(map(str,bbox)))
    owned = client is None
    if owned:
        client = httpx.AsyncClient(timeout=30, follow_redirects=False)
    attempts, features, seen = [], [], set()
    kind = (plan or {}).get('kind', 'unknown')
    kinds = {'amenity':'poi', 'building':'address', 'street':'street', 'suburb':'neighborhood',
             'district':'district', 'county':'district', 'city':'place', 'state':'region',
             'postcode':'postcode', 'country':'country'}
    try:
        for strategy, query in query_strategies(address,city,country_code,plan):
            useful = False
            for retry in range(3):
                await asyncio.sleep(.25 if retry == 0 else 2 ** (retry-1))
                record = dict(strategy=strategy, parameters=dict(common, **query), retry=retry+1)
                start = time.monotonic()
                try:
                    response = await client.get('https://api.geoapify.com/v1/geocode/search',
                        params=dict(common, **query, apiKey=token))
                    record['http_status'] = response.status_code
                except httpx.RequestError as exc:
                    record.update(error=type(exc).__name__, latency_s=time.monotonic()-start)
                    attempts.append(record)
                    if retry == 2:
                        return dict(status='error',error=type(exc).__name__,attempts=attempts)
                    continue
                record['latency_s'] = time.monotonic()-start
                attempts.append(record)
                if response.status_code not in {408,429,500,502,503,504} or retry == 2:
                    break
            if response.status_code != 200:
                return dict(status='error',http_status=response.status_code,error='geoapify_http_error',attempts=attempts)
            try:
                data=response.json()
            except ValueError:
                return dict(status='error',error='invalid_json',attempts=attempts)
            if not isinstance(data,dict) or not isinstance(data.get('features'),list):
                return dict(status='error',error='invalid_geoapify_response',attempts=attempts)
            record['n_candidates'] = len(data['features'])
            for item in data['features']:
                try:
                    props=item['properties'];rank=props.get('rank') or {}
                    result_type=props.get('result_type')
                    compatible=compatible_type(kind,result_type)
                    confidence=rank.get('confidence')
                    level=rank.get('confidence_street_level' if kind=='street' else 'confidence_building_level' if kind=='address' else 'confidence',confidence)
                    strong=compatible and isinstance(confidence,(int,float)) and confidence>=.8 and isinstance(level,(int,float)) and level>=.8
                    wanted = identity_words((plan or {}).get('name') or address.split(',')[0])
                    found = identity_words(props.get('name') or props.get('address_line1') or '')
                    name_match = not wanted or len(wanted & found) / len(wanted) >= (.8 if (plan or {}).get('poi') else .6)
                    useful |= strong and name_match
                    feature=dict(geometry=item['geometry'],bbox=item.get('bbox'),properties={
                        'provider_id':props.get('place_id'),
                        'name':props.get('name') or props.get('address_line1') or props.get('formatted',''),
                        'full_address':props.get('formatted'), 'feature_type':kinds.get(result_type,'unknown'),
                        'context':{'country':{'country_code':props.get('country_code','')}},
                        'extent_role':'provider_bbox','datasource':props.get('datasource'),
                        'provider_types':[result_type], 'lookup_method':'geoapify_forward_geocoding',
                        'requested_kind':kind,'type_compatible':compatible,'query_strategy':strategy,
                        'address_components':{k:props[k] for k in ('country','state','county','city','district','suburb','street','housenumber','postcode') if k in props},
                        'provider_rank':rank,
                        'match_code':{'confidence':'high' if strong else 'low','provider_rank':rank}})
                    identity=props.get('place_id') or json.dumps([item['geometry'],feature['properties']['name']],sort_keys=True)
                    if identity not in seen:
                        seen.add(identity);features.append(feature)
                    else:
                        previous=next(f for f in features if (f['properties'].get('provider_id') or json.dumps([f['geometry'],f['properties']['name']],sort_keys=True))==identity)
                        if strong:
                            previous['properties']['match_code']=feature['properties']['match_code']
                except (KeyError,TypeError,AttributeError):
                    return dict(status='error',error='invalid_geoapify_feature',attempts=attempts)
            if useful:
                break
        return dict(status='ok',response={'features':features},attempts=attempts,
                    attribution='Powered by Geoapify | © OpenStreetMap contributors')
    finally:
        if owned:
            await client.aclose()
