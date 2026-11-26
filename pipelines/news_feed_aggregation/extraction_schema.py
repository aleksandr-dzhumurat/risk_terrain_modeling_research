"""Strict provider schema; factual evidence is still checked locally."""
from .validation import TYPES, RELEVANCE_REASONS, INSUFFICIENT_EVIDENCE_REASONS
from .geo_entities import TEXT_FIELDS, PLACE_TYPES, RELATIONS, GEO_FIELDS

# Legacy labels are mapped to the canonical taxonomy when historical data is read.

FIELDS = {'event_type': {'type':'string','enum':sorted(TYPES)},
          'event_date': {'type':['string','null']},
          'event_year': {'type':['integer','null']},
          'event_month': {'type':['integer','null'],'minimum':1,'maximum':12},
          'event_day': {'type':['integer','null'],'minimum':1,'maximum':31},
          'date_precision': {'type':'string','enum':['day','month_day','month','month_only','unknown']}, 'started_at': {'type':['string','null']},
          'ongoing': {'type':['boolean','null']}, 'place_text': {'type':'string'},
          'quote': {'type':'string'}, 'date_evidence': {'type':['string','null']},
          'time_evidence': {'type':['string','null']}}
FIELDS['geo_entity'] = {'type': ['object', 'null'], 'properties': {
    **{k: {'type': ['string', 'null']} for k in TEXT_FIELDS},
    'place_type': {'type': 'string', 'enum': PLACE_TYPES},
    'location_relation': {'type': 'string', 'enum': RELATIONS},
    'location_evidence': {'type': 'string'}}, 'required': GEO_FIELDS, 'additionalProperties': False}
SCHEMA = {'type':'object', 'properties': {
    'status': {'type':'string','enum':['extracted','not_relevant','insufficient_evidence']},
    'relevance_reason': {'type':['string','null'],'enum':sorted(RELEVANCE_REASONS)+[None]},
    'insufficient_evidence_reason': {'type':['string','null'],'enum':sorted(INSUFFICIENT_EVIDENCE_REASONS)+[None]},
    'mentions': {'type':'array','items': {'type':'object','properties':FIELDS,
        'required':list(FIELDS),'additionalProperties':False}}},
    'required':['status','mentions','relevance_reason','insufficient_evidence_reason'],'additionalProperties':False}
