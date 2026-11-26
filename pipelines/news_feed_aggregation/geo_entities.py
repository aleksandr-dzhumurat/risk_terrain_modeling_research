"""Evidence-backed extraction fields; no coordinate or administrative inference."""
import re
import unicodedata

PLACE_TYPES = ['address', 'street', 'intersection', 'poi', 'park', 'museum', 'stadium',
               'institution', 'neighbourhood', 'district', 'city', 'unknown']
RELATIONS = ['at', 'near', 'route', 'city_only', 'unknown']
TEXT_FIELDS = ['place_name', 'address_text', 'city', 'state', 'district']
GEO_FIELDS = TEXT_FIELDS + ['place_type', 'location_evidence', 'location_relation']


def norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def anchored_near(entity):
    """Only infer proximity to the named anchor, never to another nearby landmark."""
    name = entity.get('place_name')
    evidence = entity.get('location_evidence')
    if not isinstance(name, str) or not name or not isinstance(evidence, str):
        return False
    prefix = r'(?:cerca (?:de|del|al)|a las afueras de|en las inmediaciones de|junto a|al lado de|u blizini|blizu|pored|ispred)\s+(?:(?:la|el|del)\s+)?'
    return bool(re.search(prefix + re.escape(norm(name)), norm(evidence)))


def nonspatial_place(place):
    if not isinstance(place, str):
        return False
    return bool(re.fullmatch(r'\s*(?:(?:en|el|durante|desde)\s+)?(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)(?:\s+de)?(?:\s+\d{4})?\s*[.,]?\s*', norm(place)))


def event_title_place(place):
    return isinstance(place, str) and bool(re.fullmatch(
        r'(?:el\s+)?(?:desfile militar|vitae fest\s*\d*)', norm(place)))


def validate_geo(value, text, place_text, warnings=None):
    warnings = warnings if warnings is not None else []
    if value is None:  # Legacy Silver.
        return None, []
    if not isinstance(place_text, str) or not place_text.strip():
        return None, ['geo_evidence_not_linked_to_place']
    if not isinstance(value, dict) or set(value) != set(GEO_FIELDS):
        return None, ['invalid_geo_entity_schema']
    if value['place_type'] not in PLACE_TYPES or value['location_relation'] not in RELATIONS:
        return None, ['invalid_geo_entity_type_or_relation']
    evidence = value.get('location_evidence')
    if not isinstance(evidence, str) or not evidence.strip() or norm(evidence) not in norm(text):
        return None, ['geo_evidence_not_in_source']
    clean = dict(value)
    for key in TEXT_FIELDS:
        component = value[key]
        if component is not None and (not isinstance(component, str) or not component.strip()
                                      or norm(component) not in norm(evidence)):
            if key == 'place_name':
                return None, ['geo_component_not_in_evidence']
            clean[key] = None
            warnings.append('unsupported_geo_' + key + '_removed')
    # Prevent attaching a different event's evidence to this mention.
    name = value.get('place_name') or place_text
    if norm(name) not in norm(place_text) or norm(name) not in norm(evidence):
        return None, ['geo_evidence_not_linked_to_place']
    if anchored_near(clean) and clean['location_relation'] != 'near':
        clean['location_relation'] = 'near'
        warnings.append('geo_relation_normalized_to_near')
    return clean, []


def explicit_outside_context(entity, city):
    if not entity:
        return False
    # Only explicit entity context, never the full article or publisher address.
    text = ' '.join(str(entity.get(k) or '') for k in ('city', 'state'))
    text = ''.join(c for c in unicodedata.normalize('NFD', text.casefold())
                   if not unicodedata.combining(c))
    if city == 'mexico_city':
        return bool(re.search(r'\b(oaxaca|juchitan|estado de mexico|edomex|ecatepec|guadalajara|monterrey|puebla)\b', text))
    return bool(re.search(r'\b(novi sad|novi sadu|nis|kragujevac|нови сад|ниш|крагујевац)\b', text))
