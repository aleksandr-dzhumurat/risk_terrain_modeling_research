"""Per-mention validation. Evidence matching is conservative, not fact verification."""

import re
import calendar
import html
import unicodedata
from collections import Counter
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

VERSION = 'city_validation_v27'
RELEVANCE_REASONS = {'outside_city', 'non_event_content', 'aggregate_statistics', 'other_not_relevant'}
INSUFFICIENT_EVIDENCE_REASONS = {
    'missing_event_location', 'missing_incident_evidence', 'ambiguous_event_link',
    'source_text_incomplete', 'missing_event_date', 'multiple_or_unclear',
}
from .taxonomy import EVENT_TYPES, canonical_event_type
from .event_dates import DATE_FIELDS, components, partial_date
from .event_geography import outside_city_place
from .text import editorial_plain
from .cities import CITIES
MAX_QUOTE_WORDS = 50
QUOTE_MIN_TOKEN_OVERLAP = 0.85
TYPES = EVENT_TYPES
WEEKDAYS = ['lunes', 'martes', 'miércoles', 'jueves', 'viernes', 'sábado', 'domingo']
MONTHS = ['enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio',
          'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre']
FIELDS = {'event_type', 'event_date', 'started_at', 'ongoing', 'place_text', 'quote'}


def serbian_latin(text):
    cyr = 'абвгдђежзијклљмнњопрстћуфхцчџш'
    lat = ['a','b','v','g','d','đ','e','ž','z','i','j','k','l','lj','m','n','nj','o','p','r','s','t','ć','u','f','h','c','č','dž','š']
    return ''.join(dict(zip(cyr, lat)).get(c, c) for c in text.lower())


def normalize_quote(text):
    """Ignore typography, not missing/reordered words or differences in punctuation."""
    text = unicodedata.normalize('NFKC', html.unescape(text))
    text = text.translate(str.maketrans({
        '“': '"', '”': '"', '„': '"', '«': '"', '»': '"',
        '‘': "'", '’': "'", '‚': "'", '–': '-', '—': '-', '−': '-',
        '\u00ad': None, '\u200b': None, '\ufeff': None,
    }))
    return ' '.join(text.casefold().split())


def quote_token_overlap(quote, body):
    """Fraction of quote word occurrences found in the source, ignoring word order."""
    quoted = Counter(re.findall(r'[^\W_]+', normalize_quote(quote)))
    source = Counter(re.findall(r'[^\W_]+', normalize_quote(body)))
    return sum((quoted & source).values()) / sum(quoted.values()) if quoted else 0.0


def unwrap_evidence(value, body):
    """Remove only an added pair of quotation marks around a source substring."""
    if not isinstance(value,str) or normalize_quote(value) in normalize_quote(body):
        return value, False
    stripped=value.strip()
    pairs={'“':'”', '«':'»', '"':'"', '‘':'’', "'":"'"}
    if len(stripped)>2 and pairs.get(stripped[0])==stripped[-1]:
        inner=stripped[1:-1].strip()
        if inner and normalize_quote(inner) in normalize_quote(body):
            return inner, True
    return value, False


def publication_day(value, city='mexico_city'):
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    except ValueError:
        try:
            dt = parsedate_to_datetime(value)
        except (ValueError, TypeError):
            return None
    return dt.astimezone(ZoneInfo(CITIES[city]['timezone'])).date() if dt.tzinfo else dt.date()


def editorial_text(text):
    # Social feed metadata and reader comments are not event evidence.
    text = editorial_plain(text)
    body = re.split(r'(?m)^Comments\s*$', text, maxsplit=1)[0]
    return '\n'.join(line for line in body.splitlines()
                     if not re.match(r'^\s*(?:PUBLICIDAD\s*$|Te puede interesar\s*:|Lee\s*:)', line, re.I))


def date_supported(day, evidence, pub, city='mexico_city'):
    lower = evidence.lower()
    # A publication timestamp alone must never act as event-date evidence.
    if re.search(r'(?i)\b(posted|published|publicado|publicación)\s*:', evidence):
        return False
    formats = (day.isoformat(), day.strftime('%d/%m/%Y'), f'{day.day}/{day.month}/{day.year}')
    if any(re.search(r'(?<!\d)' + re.escape(f) + r'(?![\dT])', evidence) for f in formats):
        return True
    if city == 'belgrade':
        lower = serbian_latin(lower)
        if re.search(r'\b(?:objavljeno|ažurirano)\s*:', lower):
            return False
        numeric = rf'(?<!\d)0?{day.day}\.\s*0?{day.month}\.\s*{day.year}\.?(?!\d)'
        if re.search(numeric, lower):
            return True
        months = ['januara', 'februara', 'marta', 'aprila', 'maja', 'juna', 'jula', 'avgusta', 'septembra', 'oktobra', 'novembra', 'decembra']
        match = re.search(rf'(?<!\d)0?{day.day}\.?\s+{months[day.month-1]}\b(?:\s+(\d{{4}})\.?)?', lower)
        if match and (int(match[1]) == day.year if match[1] else pub is not None and pub.year == day.year):
            return True
        for term, delta in [('danas', 0), ('juče', 1), ('jučer', 1), ('prekjuče', 2), ('sutra', -1)]:
            if pub and re.search(r'\b' + term + r'\b', lower) and day == pub - timedelta(days=delta):
                return True
        return False
    month = MONTHS[day.month - 1]
    match = re.search(rf'(?<!\d)0?{day.day}\s+de\s+{month}\b(?:\s+(?:de[l]?\s+)?(\d{{4}}))?', lower)
    if match and (int(match[1]) == day.year if match[1] else pub is not None and pub.year == day.year):
        return True
    if pub and re.search(r'\banteayer\b', lower) and day == pub - timedelta(days=2):
        return True
    if pub and re.search(r'\bayer\b', lower) and day == pub - timedelta(days=1):
        return True
    if pub and re.search(r'\bhoy\b', lower) and day == pub:
        return True
    if pub and re.search(r'\besta\s+(?:mañana|tarde|noche|madrugada)\b', lower) and day == pub:
        return True
    if pub:
        for index, weekday in enumerate(WEEKDAYS):
            # Explicit qualifiers only; a bare weekday is ambiguous.
            if re.search(rf'\beste\s+{weekday}\b', lower):
                if day == pub - timedelta(days=(pub.weekday() - index) % 7):
                    return True
            if re.search(rf'\b(?:el\s+)?(?:pasado|último)\s+{weekday}\b', lower):
                if day == pub - timedelta(days=(pub.weekday() - index) % 7 or 7):
                    return True
            if re.search(rf'\b(?:el\s+)?próximo\s+{weekday}\b', lower):
                if day == pub + timedelta(days=(index - pub.weekday()) % 7 or 7):
                    return True
    return False


def time_supported(dt, evidence, city='mexico_city'):
    if not isinstance(evidence, str) or not evidence.strip():
        return False
    if re.search(r'(?i)\b(posted|published|publicado)\s*:', evidence):
        return False
    if re.search(r'(?i)\b(antes|después|aproximadamente|alrededor|cerca|pre|posle|oko|približno)\b', serbian_latin(evidence)):
        return False
    local = dt.astimezone(ZoneInfo(CITIES[city]['timezone']))
    # Require a source clock in local city time; don't manufacture midnight/timezone.
    return bool(re.search(rf'(?<!\d)0?{local.hour}:{local.minute:02d}(?!\d)', evidence))


def event_support_pattern(event_type, city):
    support_patterns = {
        'shooting': r'\b(?:dispar\w*|balacer\w*|balaz\w*|tirote\w*|pistola\w*|acribill\w*)\b|arma de fuego|\b(?:herid\w*|lesionad\w*|impact\w*)\s+de\s+bala\b|\b(?:abri\w*|abre|abren|abrió|abría|abrían)\s+fuego\b',
        'assault': r'\b(?:agresi[oó]n|agred\w*|ri[nñ]a\w*|pelea\w*|golp\w*|paliza\w*|ataque f[ií]sico)\b',
        'robbery': r'\b(?:asalt\w*|atrac\w*)\b|(?=.*\b(?:rob\w*|despoj\w*)\b)(?=.*\b(?:violencia|violent\w*|amenaz\w*|arma\w*|pistola\w*|cuchillo\w*|golpe\w*)\b)',
        'homicide': r'\b(?:homicid\w*|asesin\w*|feminicid\w*|mataron|mato|mató|ejecutad\w*)\b|priv\w* de la vida',
        'rape': r'\b(?:violaci[oó]n(?: sexual)?|violad[ao]s?|viol[oó])\b',
        'extortion': r'\b(?:extorsi[oó]n\w*|extorsion\w*|cobro de piso)\b',
        'kidnapping': r'\b(?:secuestr\w*|privaci[oó]n ilegal de la libertad|priv\w* de (?:su|la) libertad)\b',
        'arrest': r'\b(?:detuv\w*|deten\w*|detenci[oó]n\w*|arrest\w*|captur\w*|(?:re)?aprehend\w*|aprehensi[oó]n\w*)\b',
    }
    if city == 'belgrade':
        support_patterns = {'assault': r'\b(?:napad\w*|tu[cč]\w*|tuk\w*|prebij\w*|pretuk\w*)\b',
                            'robbery': r'\b(?:razboj\w*|plja[cč]k\w*)\b',
                            'homicide': r'\b(?:ubistv\w*|ubijen\w*|usmr[cć]\w*|femicid\w*)\b',
                            'rape': r'\b(?:silov\w*)\b',
                            'shooting': r'\b(?:pucnj\w*|pucal\w*|pucao|pucano|ispal\w*|vatren\w*)\b',
                            'arrest': r'\b(?:uhap\w*|haps\w*|hapš\w*|prived\w*)\b'}
    return support_patterns.get(event_type) if isinstance(event_type,str) else None


def validate_one(mention, text, pub, reference, allow_legacy, city='mexico_city', *, allow_unknown_date=False):
    reasons, warnings = [], []
    if not isinstance(mention, dict) or not FIELDS <= set(mention) or set(mention) - (FIELDS | DATE_FIELDS | {'date_evidence', 'time_evidence', 'geo_entity'}):
        return None, ['invalid_mention_schema'], warnings
    if canonical_event_type(mention.get('event_type')) != mention.get('event_type'):
        warnings.append('legacy_' + mention['event_type'] + '_mapped_to_mass_event')
        mention = dict(mention,event_type=canonical_event_type(mention['event_type']))
    if mention.get('event_date') == 'null':
        mention = dict(mention,event_date=None)
        warnings.append('literal_null_event_date_normalized')
    if not isinstance(mention['event_type'], str) or mention['event_type'] not in TYPES:
        reasons.append('invalid_event_type')
    original_evidence = {}
    for field in ('date_evidence','time_evidence'):
        normalized, changed = unwrap_evidence(mention.get(field), text)
        if changed:
            original_evidence['original_' + field] = mention[field]
            mention = dict(mention, **{field:normalized})
            warnings.append(field + '_outer_quotes_removed')
    day = None
    date_parts = None
    try:
        if mention['event_date'] is not None:
            if not isinstance(mention['event_date'], str):
                raise ValueError()
            day = date.fromisoformat(mention['event_date'])
            if day.isoformat() != mention['event_date']:
                raise ValueError()
    except ValueError:
        reasons.append('missing_or_invalid_event_date')
    body = text
    original_place = None
    # Recover a rewritten long location only through a validated verbatim anchor.
    # Keep the full original for audit; never fuzzy-match an invented place.
    place = mention.get('place_text')
    if isinstance(place, str) and place not in body and isinstance(mention.get('geo_entity'), dict):
        from .geo_entities import validate_geo
        entity, errors = validate_geo(mention['geo_entity'], body, place)
        anchor = entity.get('place_name') if entity else None
        if not errors and isinstance(anchor, str) and anchor and anchor in body and anchor in entity['location_evidence']:
            original_place = place
            mention = dict(mention, place_text=anchor)
            warnings.append('place_text_recovered_from_verbatim_geo_anchor')
    overlap = None
    for field in ('place_text', 'quote'):
        value = mention[field]
        if not isinstance(value, str) or not value.strip():
            reasons.append(f'{field}_missing')
        elif field == 'quote':
            overlap = quote_token_overlap(value, body)
            if overlap < QUOTE_MIN_TOKEN_OVERLAP:
                reasons.append('quote_not_in_editorial_text')
            elif value not in body:
                warnings.append('quote_matched_by_token_overlap')
                if normalize_quote(value) in normalize_quote(body):
                    warnings.append('quote_matched_after_normalization')
        elif value not in body:
                reasons.append(f'{field}_not_in_editorial_text')
    quote = mention['quote']
    if outside_city_place(mention['place_text'], city):
        reasons.append('place_outside_city')
    original_quote = None
    if isinstance(quote, str) and len(quote.split()) > MAX_QUOTE_WORDS:
        original_quote = quote
        tokens = quote.split()
        pattern = event_support_pattern(mention['event_type'],city)
        start = 0
        if pattern:
            for index in range(len(tokens)):
                candidate = ' '.join(tokens[index:index+MAX_QUOTE_WORDS])
                value = serbian_latin(candidate) if city=='belgrade' else candidate
                if re.search(pattern,normalize_quote(value)):
                    start = index
                    break
        quote = ' '.join(tokens[start:start+MAX_QUOTE_WORDS])
        if start:
            warnings.append('quote_window_selected_for_event_evidence')
        warnings.append('quote_truncated_to_50_words')
        # Never let trimming hide unsupported text in the original: both must pass.
        if quote_token_overlap(quote, body) < QUOTE_MIN_TOKEN_OVERLAP:
            reasons.append('truncated_quote_not_in_editorial_text')
    if isinstance(quote, str):
        pattern = event_support_pattern(mention['event_type'],city)
        if pattern and not re.search(pattern, normalize_quote(serbian_latin(quote) if city == 'belgrade' else quote)):
            reasons.append('event_type_not_supported_by_quote')
    if isinstance(quote, str):
        if mention['event_type'] == 'rape' and re.search(r'violaci[oó]n (?:de|a) (?:los |las )?(?:derechos|normas|leyes|reglas)', quote, re.I):
            reasons.append('event_type_not_supported_by_quote')
        if mention['event_type'] == 'homicide' and re.search(r'(?:intento|tentativa|poku[sš]aj).{0,30}(?:homicid|asesin|ubistv)', quote, re.I):
            reasons.append('event_type_not_supported_by_quote')
        if mention['event_type'] == 'robbery' and re.search(r'asalto sexual', quote, re.I):
            reasons.append('event_type_not_supported_by_quote')
        if mention['event_type'] == 'robbery' and re.search(r'sin violencia|bez (?:upotrebe )?(?:sile|nasilja)', serbian_latin(quote), re.I):
            reasons.append('event_type_not_supported_by_quote')
        if mention['event_type'] in {'rape', 'robbery'} and re.search(r'(?:intento|tentativa|poku[sš]aj).{0,30}(?:violaci[oó]n|silov|robo|asalto|razboj)', serbian_latin(quote), re.I):
            reasons.append('event_type_not_supported_by_quote')
        if mention['event_type'] == 'kidnapping' and re.search(r'\b(?:(?:intento|tentativa|simulaci[oó]n)\s+de\s+secuestro|(?:falso|virtual)\s+secuestro|secuestro\s+(?:falso|virtual))\b', quote, re.I):
            reasons.append('event_type_not_supported_by_quote')
    if mention['ongoing'] is not None and type(mention['ongoing']) is not bool:
        reasons.append('invalid_ongoing')
    evidence = mention.get('date_evidence')
    if evidence is not None:
        if not isinstance(evidence, str) or not evidence.strip() or normalize_quote(evidence) not in normalize_quote(body):
            reasons.append('date_evidence_not_in_source')
        elif day and date_supported(day, evidence, pub, city):
            date_parts = components(day.year, day.month, day.day)
        else:
            date_parts = partial_date(serbian_latin(normalize_quote(evidence)) if city == 'belgrade'
                                      else normalize_quote(evidence), city,
                                      requested_day=day.day if day else mention.get('event_day'),
                                      publication_day=pub)
            if date_parts and date_parts['date_precision'] == 'day' and (
                    day is None or (day.year,day.month,day.day) == (
                        date_parts['event_year'],date_parts['event_month'],date_parts['event_day'])):
                day = date(date_parts['event_year'],date_parts['event_month'],date_parts['event_day'])
            elif date_parts and date_parts['date_precision'] != 'day':
                if day and (day.month != date_parts['event_month']
                            or (date_parts['event_day'] is not None and day.day != date_parts['event_day'])
                            or (date_parts['event_year'] is not None and day.year != date_parts['event_year'])):
                    date_parts = None
                    reasons.append('date_evidence_does_not_support_date')
                elif day:
                    warnings.append('unsupported_full_date_reduced_to_partial')
                day = None
            else:
                date_parts = None
                reasons.append('date_evidence_does_not_support_date')
        if isinstance(evidence, str) and evidence not in body and normalize_quote(evidence) in normalize_quote(body):
            warnings.append('date_evidence_matched_after_normalization')
    elif day and allow_legacy:
        # Old responses may be revalidated locally, but only literal dates qualify.
        lines = [line for line in body.splitlines() if date_supported(day, line, pub, city)]
        if lines:
            evidence = lines[0]
            warnings.append('legacy_date_evidence_inferred_requires_review')
        else:
            reasons.append('event_date_not_supported')
    elif allow_unknown_date and mention['event_date'] is None:
        date_parts = dict(event_year=None, event_month=None, event_day=None, date_precision='unknown')
        warnings.append('event_date_unknown')
    else:
        reasons.append('date_evidence_missing')
    if day and date_parts is None:
        date_parts = components(day.year, day.month, day.day)
    if date_parts:
        for field in DATE_FIELDS:
            if field not in mention:
                continue
            if field != 'date_precision' and mention[field] is not None and type(mention[field]) is not int:
                reasons.append('date_components_not_supported')
            elif mention[field] != date_parts[field]:
                # Evidence determines precision, including responses whose full
                # date was already null but still carried an invented year.
                if field == 'date_precision' and mention[field] in ('day','month_day','month','month_only','unknown'):
                    warnings.append('date_precision_normalized_from_evidence')
                elif field != 'date_precision' and date_parts[field] is None:
                    warnings.append('unsupported_' + field + '_removed')
                elif mention[field] is None:
                    warnings.append(field + '_resolved_from_evidence')
                else:
                    reasons.append('date_components_not_supported')
        if day is None and date_parts['date_precision'] != 'unknown':
            warnings.append('partial_event_date')
    # Use an interval for month precision; never invent an event day.
    if date_parts and reference:
        year, month = date_parts['event_year'], date_parts['event_month']
        cutoff = reference.replace(year=reference.year - 1,
            day=min(reference.day, calendar.monthrange(reference.year - 1, reference.month)[1]))
        if year is None:
            (warnings if allow_unknown_date else reasons).append('event_recency_unverifiable_without_year')
        else:
            latest_possible = day or date(year, month, calendar.monthrange(year, month)[1])
            if latest_possible < cutoff:
                reasons.append('event_older_than_12_months')
            elif day is None and date(year, month, 1) < cutoff:
                warnings.append('recency_boundary_month_overlaps_cutoff')
    started = mention['started_at']
    if started is not None:
        try:
            dt = datetime.fromisoformat(started.replace('Z', '+00:00'))
            if dt.tzinfo is None or dt.astimezone(ZoneInfo(CITIES[city]['timezone'])).date() != day:
                raise ValueError()
            te = mention.get('time_evidence')
            if not isinstance(te, str) or te not in body or not time_supported(dt, te, city):
                started = None
                warnings.append('unsupported_time_removed')
        except (ValueError, AttributeError, TypeError):
            started = None
            warnings.append('invalid_time_removed')
    from .geo_entities import validate_geo, explicit_outside_context, nonspatial_place, event_title_place
    geo_entity, geo_errors = validate_geo(mention.get('geo_entity'), body, mention['place_text'], warnings)
    reasons.extend(geo_errors)
    if event_title_place(mention["place_text"]):
        reasons.append("place_is_event_title")
    if nonspatial_place(mention["place_text"]):
        reasons.append("place_is_temporal_expression")
    if explicit_outside_context(geo_entity, city):
        reasons.append('geo_context_outside_city')
    if reasons:
        return None, list(dict.fromkeys(reasons)), warnings
    temporal = 'unknown'
    if reference and day:
        temporal = 'planned' if day > reference else ('historical' if day < reference - timedelta(days=7) else 'recent')
    clean = dict(mention, geo_entity=geo_entity, event_date=day.isoformat() if day else None, **(date_parts or {}), quote=quote, started_at=started, date_evidence=evidence,
                 temporal_class=temporal, validation_warnings=warnings,
                 quote_token_overlap=quote_token_overlap(quote, body))
    if original_place is not None:
        clean['original_place_text'] = original_place
    if geo_entity != mention.get('geo_entity'):
        clean['original_geo_entity'] = mention.get('geo_entity')
    clean.update(original_evidence)
    if original_quote is not None:
        clean.update(original_quote=original_quote, original_quote_token_overlap=overlap)
    if ('unsupported_full_date_reduced_to_partial' in warnings
            or any(w.startswith('unsupported_event_') for w in warnings)
            or 'date_precision_normalized_from_evidence' in warnings):
        clean['original_event_date'] = mention['event_date']
        clean['original_date_components'] = {key: mention[key] for key in DATE_FIELDS if key in mention}
    if started is None:
        clean['time_evidence'] = None
    return clean, reasons, warnings


def normalize_envelope(value):
    if (not isinstance(value, dict) or not {'status', 'mentions'} <= set(value)
            or set(value) - {'status', 'mentions', 'relevance_reason', 'insufficient_evidence_reason'}):
        raise ValueError('invalid_extraction_envelope')
    if not isinstance(value['status'], str) or value['status'] not in {'extracted', 'not_relevant', 'insufficient_evidence'} or not isinstance(value['mentions'], list):
        raise ValueError('invalid_extraction_status_or_list')
    value = dict(value)
    warnings = []
    if value['status'] == 'insufficient_evidence' and value['mentions']:
        value['status'] = 'extracted'
        warnings.append('insufficient_evidence_mentions_validated_individually')
    elif value['status'] == 'extracted' and not value['mentions']:
        value['status'] = 'insufficient_evidence'
        warnings.append('empty_extracted_normalized_to_insufficient_evidence')
    elif value['status'] == 'not_relevant' and value['mentions']:
        raise ValueError('status_contradicts_mentions')
    relevance_reason = value.get('relevance_reason')
    if relevance_reason is not None and (not isinstance(relevance_reason, str)
            or relevance_reason not in RELEVANCE_REASONS or value['status'] != 'not_relevant'):
        raise ValueError('invalid_relevance_reason')
    insufficient_reason = value.get('insufficient_evidence_reason')
    if insufficient_reason is not None and (not isinstance(insufficient_reason, str)
            or insufficient_reason not in INSUFFICIENT_EVIDENCE_REASONS
            or value['status'] != 'insufficient_evidence'):
        raise ValueError('invalid_insufficient_evidence_reason')
    return value, warnings


def validate_mentions(value, text, *, published_date=None, reference_date=None, allow_legacy=False, city='mexico_city', text_is_plain=False, excluded_event_types=(), allow_unknown_date=False):
    original_status = value.get('status') if isinstance(value,dict) else None
    value, envelope_warnings = normalize_envelope(value)
    relevance_reason = value.get('relevance_reason')
    pub = publication_day(published_date, city)
    reference = publication_day(reference_date, city) or pub
    if not text_is_plain:
        text = editorial_text(text)
    accepted, rejected = [], []
    excluded = Counter()
    for index, mention in enumerate(value['mentions']):
        kind = canonical_event_type(mention.get('event_type')) if isinstance(mention, dict) else None
        if isinstance(kind, str) and kind in excluded_event_types:
            excluded[kind] += 1
            continue
        clean, reasons, warnings = validate_one(mention, text, pub, reference, allow_legacy, city, allow_unknown_date=allow_unknown_date)
        if reasons:
            rejected.append({'mention_index': index, 'mention': mention,
                             'reason_codes': reasons, 'warnings': warnings})
        else:
            accepted.append(dict(clean, source_mention_index=index))
    only_excluded = bool(excluded and not accepted and not rejected)
    return {'status': 'extracted' if accepted else ('error' if rejected else 'not_relevant' if only_excluded else value['status']),
            'relevance_reason': 'other_not_relevant' if only_excluded else relevance_reason,
            'insufficient_evidence_reason': value.get('insufficient_evidence_reason'),
            'excluded_event_type_counts': dict(excluded),
            'original_status': original_status, 'envelope_warnings': envelope_warnings,
            'mentions': accepted, 'rejected_mentions': rejected,
            'validation_status': 'partial' if accepted and rejected else ('rejected' if rejected else 'valid'),
            'validation_version': VERSION}
