"""Conservative location intent and identity checks, shared by geocoders."""
import re
import unicodedata

from .validation import serbian_latin


def normalized(text):
    return ''.join(c for c in unicodedata.normalize('NFKD', serbian_latin(text.casefold()))
                   if not unicodedata.combining(c))


def generic_reference(text):
    text = normalized(text)
    return bool(re.search(r'\b(cerca (?:de|del|al)|alrededores|inmediaciones|proximidades|cercanias|bajo (?:el )?puente|costado|cancha de|explanada|despues de|a la altura (?:de|del)|near|nearby|okolina|u blizini)\b', text)
                or re.fullmatch(r'\s*(?:en |in |u )?(?:la |el |the )?(?:zona |area |region )?(?:centro|centro de la ciudad|ciudad|cdmx|downtown|city|city cent(?:er|re)|centar|gradu)\s*', text))


def institution_query(text, country_code):
    text = re.sub(r'^\s*(?:sede|oficinas?)\s+(?:de\s+)?(?:la\s+)?', '', text, flags=re.I)
    if country_code.lower() == 'mx':
        text = re.sub(r'\bCEAV\b', 'Comisión Ejecutiva de Atención a Víctimas', text, flags=re.I)
    return text


def is_institution(text):
    return bool(re.search(r'\b(sede|oficina|camara|comision|congreso|hospital|universidad|auditorio|teatro|ceav|ceavi|museo|parque|bosque|estadio|plaza|zocalo|monumento|angel|palacio|centro cultural|centro medico|secretaria|tribunal|edificio|skupstina|bolnica|univerzitet|muzej|park|stadion|pozoriste)\b', normalized(text), re.I))


def location_plan(place, entity=None):
    entity = entity or {}
    kind = entity.get('place_type', 'unknown')
    name = entity.get('place_name') or place
    if kind == 'unknown':
        if re.match(r'^\s*(?:en\s+)?(?:la\s+)?(?:colonia|alcald[ií]a|unidad habitacional)\b', place, re.I):
            kind = 'neighbourhood' if 'alcald' not in normalized(place) else 'district'
        elif re.match(r'^\s*(?:av\.?|avenida|calle|calz\.?|calzada|dr\.)\b', place, re.I):
            kind = 'address' if re.search(r'\d', place) else 'street'
        elif is_institution(place):
            kind = 'poi'
    # Context remains separate; do not strip route endpoints or explicit addresses.
    if not entity and kind in {'poi', 'street', 'neighbourhood', 'district'}:
        name = re.split(r'\s*[,()]|\s+en (?:la |el )?(?:alcald[ií]a|colonia|barrio|Ciudad)\b', name, maxsplit=1, flags=re.I)[0]
        name = re.sub(r'^\s*(?:en |sobre |desde )?(?:el |la )?', '', name, flags=re.I)
    # The event's explicit street/intersection takes precedence over neighbourhood context.
    intersection = re.search(r'\b(?:cruce de (?:las calles )?|intersecci[oó]n de |esquina de |calles )([^,;]+)', place, re.I)
    if intersection and re.search(r'\s(?:y|&)\s', intersection[1], re.I):
        kind, name = 'intersection', intersection[1].strip()
    elif re.match(r'^\s*(?:en |sobre )?(?:la )?(?:avenida|av\.|calle|calzada|calz\.)\s', place, re.I):
        name = place.split(',')[0]
        kind = 'address' if re.search(r'\d', name) else 'street'
    elif re.search(r'\b(zocalo|centro historico|teatro|museo|estadio|bosque|parque)\b', normalized(name)):
        kind = 'neighbourhood' if 'centro historico' in normalized(name) else 'poi'
    # A supported full street address outranks a model's contextual neighbourhood.
    explicit_address = entity.get('address_text') or place.split(',')[0]
    residential = bool(re.search(r'\b(?:unidad|residencial|vivienda|habitacional)\b', normalized(name)))
    if ((kind not in {'intersection', 'poi', 'institution', 'park', 'museum', 'stadium'} or (kind == 'institution' and residential)) and re.search(r'\b(?:numero|no\.?|num\.?)\s*\d+|#\s*\d+', normalized(explicit_address))
            and not is_institution(explicit_address)):
        name, kind = explicit_address, 'address'
    query = entity.get('address_text') if kind in {'address', 'intersection'} and entity.get('address_text') else name
    if kind == 'intersection':
        # Don't search the broad contextual place_name in place of the actual crossing.
        name = query = intersection[1].strip() if intersection else query
        name = query = re.sub(r'^(?:en el )?(?:cruce de (?:las calles )?)', '', query, flags=re.I)
    if re.search(r'\bzocalo\b', normalized(name)):
        name = re.sub(r'\s+(?:de|en)\s+(?:la\s+)?(?:Ciudad de M[eé]xico|CDMX)\s*$', '', name, flags=re.I)
        query = name
    context = [entity[k] for k in ('district', 'city', 'state') if entity.get(k)]
    # Retain an explicitly named colonia when the display anchor is just a street.
    evidence = entity.get('location_evidence') or ''
    colonia = re.search(r'\b(?:colonia|barrio)\s+([^,;.\n]+)', evidence, re.I)
    if colonia and kind in {'address', 'street', 'intersection'}:
        qualifier = re.split(r'\s+(?:en|de)\s+(?:la\s+)?alcald[ií]a\b|\s+cerca\b', colonia[0], maxsplit=1, flags=re.I)[0].strip()
        if len(qualifier) <= 100 and normalized(qualifier) not in normalized(query):
            context.insert(0, qualifier)
    relation = entity.get('location_relation', 'unknown')
    from .geo_entities import anchored_near
    if anchored_near(entity):
        relation = 'near'
    if relation == 'city_only' and kind != 'city' and not generic_reference(place):
        relation = 'at'
    if relation == 'unknown' and re.search(r'\b(hacia|rumbo a|desde .+ hasta|ka|prema)\b', normalized(place)):
        relation = 'route'
    return {'name': name, 'kind': kind, 'query': ', '.join([query] + context),
            'relation': relation,
            'poi': kind in {'poi', 'park', 'museum', 'stadium', 'institution'}}


def multiple_locations(place):
    text = normalized(place)
    return bool(re.search(r',\s*y\s+(?:av\.?|avenida|calle|plaza|monumento)\b', text)
                or (len(re.findall(r'\b(?:av\.?|avenida|calle|calzada)\s', text)) >= 3 and ' y ' in text))


DISTRICTS_MX = ('alvaro obregon', 'azcapotzalco', 'benito juarez', 'coyoacan',
    'cuajimalpa', 'cuauhtemoc', 'gustavo a madero', 'iztacalco', 'iztapalapa',
    'magdalena contreras', 'miguel hidalgo', 'milpa alta', 'tlahuac', 'tlalpan',
    'venustiano carranza', 'xochimilco')


def district_names(text):
    text = ' '.join(re.findall(r'[^\W_]+', normalized(text)))
    return {name for name in DISTRICTS_MX if re.search(r'\b' + re.escape(name) + r'\b', text)}


def district_check(place, entity, components, country_code):
    if country_code != 'mx':
        return 'not_requested'
    expected = district_names((entity or {}).get('district') or '')
    if not expected:
        explicit = re.search(r'\balcald[ií]a\s+([^,;.]+)', place, re.I)
        expected = district_names(explicit[1]) if explicit else set()
    if not expected:
        return 'not_requested'
    if isinstance(components, dict):
        # Geoapify does not always encode Mexico's administrative level identically.
        actual = district_names(' '.join(str(components.get(k) or '') for k in ('county', 'district')))
    else:
        actual = set()
        for component in components or []:
            if 'administrative_area_level_3' in component.get('types', []):
                actual |= district_names(component.get('long_name', component.get('longText', '')))
    if len(expected) != 1:
        return 'unconfirmed'
    if not actual:
        return 'unconfirmed'
    return 'match' if actual == expected else 'conflict'


def address_conflict(source, components):
    if not source or not components:
        return False
    # Only compare unambiguous single house numbers; street numbers such as Eje 5
    # or multiple numbers need review rather than a fabricated address match.
    source_numbers = re.findall(r'(?<!\w)\d+[a-z]?(?!\w)', normalized(source))
    if len(source_numbers) != 1:
        return False
    if isinstance(components, dict):
        targets = [str(components.get('housenumber', ''))]
    else:
        targets = [c.get('long_name', c.get('longText', '')) for c in components if 'street_number' in c.get('types', [])]
    return bool(targets and targets[0] and normalized(targets[0]) != source_numbers[0])


def acronym_matches(original, name):
    # Preserve known distinct institutional identities after query expansion.
    for acronym in ('ceav', 'ceavi'):
        if re.search(r'\b' + acronym + r'\b', normalized(original)):
            return bool(re.search(r'\b' + acronym + r'\b', normalized(name)))
    return True


def identity_words(text):
    return set(re.findall(r'[^\W_]+', match_text(text))) - {
        'sede', 'oficina', 'oficinas', 'de', 'del', 'la', 'el', 'los', 'las', 'a', 'y', 'the', 'of',
        'avenida', 'calle', 'calzada', 'numero', 'colonia', 'hotel'}


def match_text(text):
    """Bounded spelling/abbreviation normalization; no global fuzzy threshold."""
    text = normalized(text)
    text = re.sub(r'\bp\s*\.\s*o\s*\.?', 'paseo ', text)
    replacements = {'av': 'avenida', 'calz': 'calzada', 'dr': 'doctor', 'nte': 'norte',
        'pdte': 'presidente', 'kiosko': 'kiosco', 'num': 'numero', 'no': 'numero',
        'col': 'colonia', 'uam': 'universidad autonoma metropolitana',
        'imss': 'instituto mexicano del seguro social',
        'sntss': 'sindicato nacional de trabajadores del seguro social'}
    for short, full in replacements.items():
        text = re.sub(r'\b' + short + r'\b\.?', full, text)
    return re.sub(r'\bchinam\s+pac\b', 'chinampac', text)


def component_values(components, types):
    if isinstance(components, dict):
        keys = {'route': 'street', 'street_number': 'housenumber', 'neighborhood': 'suburb'}
        return [str(components[keys[t]]) for t in types if t in keys and components.get(keys[t])]
    return [c.get('long_name', c.get('longText', '')) for c in components or []
            if set(c.get('types', [])) & set(types)]


def structured_address_match(source, components):
    if not source:
        return False
    numbers = re.findall(r'(?<!\w)\d+[a-z]?(?!\w)', normalized(source))
    target_numbers = component_values(components, ['street_number'])
    routes = component_values(components, ['route'])
    if len(numbers) != 1 or not routes or not target_numbers or numbers[0] != normalized(target_numbers[0]):
        return False
    wanted = identity_words(source) - set(numbers)
    return bool(wanted and wanted <= identity_words(routes[0]))
