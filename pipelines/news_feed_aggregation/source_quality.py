"""Offline source diagnostics; never infer event facts from a URL or navigation."""
import re
from urllib.parse import urlsplit

VERSION = 'source_quality_v3'


def source_quality(text, url):
    lower = text.casefold()
    host = (urlsplit(url).hostname or '').removeprefix('www.')
    path = urlsplit(url).path
    if not text.strip():
        return {'status':'incomplete','reason':'no_source_text','content_kind':'unknown'}
    # Confirmed ESPN failure: the target player/schedule is replaced by a site feed.
    # A real transcript must not be discarded merely because navigation surrounds it.
    nav = ['personaliza espn', 'sitios de espn', 'titulares', 'lo más destacado',
           'favoritos', 'fantasía', 'siguiendo', 'recomendamos']
    if (host == 'espn.com' and path.startswith('/watch/')
            and sum(term in lower for term in nav) >= 4
            and not re.search(r'\b(?:transcripci[oó]n|transcript)\b',lower)):
        return {'status':'incomplete','reason':'generic_sports_feed','content_kind':'site_feed'}
    boiler = re.sub(r'resumen y análisis automáticos realizados con inteligencia artificial.*?desarrollado por sacs\s*ia',
                    '',lower,flags=re.S).strip()
    if 'desarrollado por sacs' in lower and len(boiler) < 80:
        return {'status':'incomplete','reason':'summary_boilerplate_only','content_kind':'boilerplate'}
    # This is a review signal, not a claim that any particular event is supported.
    numbered = len(re.findall(r'(?m)^\d{1,2}\.\s+\S',text))
    event_terms = re.findall(r'\b(?:concierto|feria|festival|koncert|sajam)\w*\b',lower)
    programme = len(re.findall(r'(?mi)^.{0,60}\|\s*(?:lunes|martes|miércoles|jueves|viernes|sábado|domingo)\s+\d',text))
    calendar = ((numbered >= 3 or (len(event_terms) >= 4 and
                    re.search(r'eventos.{0,80}fin de semana|agenda de eventos|weekend guide',lower))) and bool(re.search(
        r'\b(?:eventos|agenda|qué hacer|događaji|dešavanja)\b',lower))
        and bool(re.search(r'\b(?:concierto|feria|festival|koncert|sajam)\w*\b',lower)))
    calendar = bool(calendar or (programme >= 3 and len(event_terms) >= 3))
    return {'status':'usable','reason':None,
            'content_kind':'event_calendar' if calendar else 'article_or_caption',
            'calendar_items_hint':max(numbered,programme) if calendar else 0}


def review_reasons(row, text, city, *, excluded_event_types=()):
    """Signals requiring review, never automatic event extraction or a recall score."""
    reasons=[]
    if row.get('source_content_kind') == 'event_calendar' and 'mass_event' not in excluded_event_types:
        if row.get('status') == 'not_relevant':
            reasons.append('event_calendar_classified_not_relevant')
        elif row.get('rejected_mentions'):
            reasons.append('event_calendar_mentions_rejected')
        elif len(row.get('mentions',[])) < row.get('calendar_items_hint',0):
            reasons.append('event_calendar_possible_omissions')
    if city == 'mexico_city' and row.get('status') == 'not_relevant':
        lower=text.casefold()
        incident_terms = 'balacera|tiroteo' if 'mass_event' in excluded_event_types else 'bloqueo|balacera|tiroteo|manifestación'
        if (re.search(r'\b(?:cdmx|ciudad de méxico)\b',lower)
                and re.search(r'\b\d{1,2}\s+de\s+(?:enero|febrero|marzo|abril|mayo|junio|julio|agosto|septiembre|octubre|noviembre|diciembre)\b',lower)
                and re.search(rf'\b(?:hay|hubo|ocurrió|registró)\b[^.!?\n]{{0,80}}\b(?:{incident_terms})\b',lower)):
            reasons.append('dated_local_incident_classified_not_relevant')
    return reasons
