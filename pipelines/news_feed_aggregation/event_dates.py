"""Partial event dates: never manufacture an unknown year or day."""
import re
from datetime import date, timedelta

MONTHS = ['enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio',
          'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre']
SERBIAN_MONTHS = ['januar', 'februar', 'mart', 'april', 'maj', 'jun', 'jul',
                  'avgust', 'septembar', 'oktobar', 'novembar', 'decembar']
SERBIAN_GENITIVE = ['januara', 'februara', 'marta', 'aprila', 'maja', 'juna', 'jula',
                    'avgusta', 'septembra', 'oktobra', 'novembra', 'decembra']
DATE_FIELDS = {'event_year', 'event_month', 'event_day', 'date_precision'}


def components(year, month, day):
    return dict(event_year=year, event_month=month, event_day=day,
                date_precision=('day' if year and day else 'month_day' if day
                                else 'month' if year else 'month_only'))


def partial_date(evidence, city, requested_day=None, publication_day=None):
    """Input is already normalized/transliterated and checked against the source."""
    if re.search(r'\b(posted|published|publicado|publicación|objavljeno|ažurirano)\s*:', evidence):
        return None
    months = MONTHS if city == 'mexico_city' else SERBIAN_MONTHS
    if city == 'mexico_city':
        # Same-month ranges and coordinated dates. A list is not a continuous range.
        names = '|'.join(MONTHS)
        weekdays = r'(?:(?:lunes|martes|miércoles|jueves|viernes|sábado|domingo)\s+)?'
        repeated = re.search(
            rf'(?<!\d)(\d{{1,2}})\s+de\s+({names})\b(?:\s+de\s+(\d{{4}})\b)?'
            rf'[^.!?;\n]{{0,100}}?\bhasta\s+(?:el\s+)?(\d{{1,2}})\s+de\s+({names})\b'
            rf'(?:\s+de\s+(\d{{4}})\b)?', evidence)
        pair = re.search(rf'(?<!\d)(\d{{1,2}})\s+al\s+{weekdays}(\d{{1,2}})\s+(?:de\s+)?({names})\b(?:\s+(?:de\s+)?(\d{{4}})\b)?', evidence)
        listed = re.search(
            rf'(?<!\d)(\d{{1,2}}(?:(?:\s*,\s*(?:y\s+)?|\s+y\s+){weekdays}\d{{1,2}})+)'
            rf'\s+(?:de\s+)?({names})\b(?:\s+(?:de\s+)?(\d{{4}})\b)?', evidence)
        allowed = None
        if repeated:
            if repeated[2] != repeated[5] or (repeated[3] and repeated[6] and repeated[3] != repeated[6]):
                return None  # Cross-month/year ranges require a separate representation.
            first,last=int(repeated[1]),int(repeated[4])
            month=MONTHS.index(repeated[2])+1
            year=int(repeated[3] or repeated[6]) if repeated[3] or repeated[6] else None
            allowed=range(first,last+1) if first<=last else ()
        elif pair:
            first,last=int(pair[1]),int(pair[2])
            month=MONTHS.index(pair[3])+1
            year=int(pair[4]) if pair[4] else None
            allowed=range(first,last+1) if first<=last else ()
        elif listed:
            allowed=tuple(int(v) for v in re.findall(r'\d+',listed[1]))
            month=MONTHS.index(listed[2])+1
            year=int(listed[3]) if listed[3] else None
        if allowed is not None:
            if not allowed:
                return None
            try:
                for supported_day in allowed:
                    date(year or 2000,month,supported_day)
            except ValueError:
                return None
            if requested_day is not None and requested_day not in allowed:
                return None
            return components(year,month,requested_day)
    found = set()
    for number, month in enumerate(months, 1):
        name = month if city == 'mexico_city' else '(?:' + month + '|' + SERBIAN_GENITIVE[number-1] + ')'
        pattern = (rf'(?:(?<!\d)(\d{{1,2}})\s+(?:de\s+)?)?\b{name}\b(?:\s+(?:de[l]?\s+)?(\d{{4}})\b)?'
                   if city == 'mexico_city' else
                   rf'(?:(?<!\d)(\d{{1,2}})\.?\s+)?\b{name}\b(?:\s+(\d{{4}})\b)?')
        for match in re.finditer(pattern, evidence):
            day = int(match[1]) if match[1] else None
            year = int(match[2]) if match[2] else None
            try:
                date(year if year is not None else 2000, number, day if day is not None else 1)
            except ValueError:
                return None
            found.add((year, number, day))
    if (not found and city == 'mexico_city' and publication_day
            and (publication_day.year > 1 or publication_day.month > 1)
            and re.search(r'\b(?:mes\s+pasado|pasado\s+mes)\b', evidence)):
        previous = publication_day.replace(day=1) - timedelta(days=1)
        return components(previous.year, previous.month, None)
    if len(found) != 1:
        return None
    return components(*found.pop())


def date_label(mention):
    if mention.get('event_date'):
        return mention['event_date']
    month = mention.get('event_month')
    if not month:
        return 'Date unknown'
    year = str(mention.get('event_year') or '????')
    day = f"{mention['event_day']:02d}" if mention.get('event_day') else '??'
    return f'{year}-{month:02d}-{day} (partial)'
