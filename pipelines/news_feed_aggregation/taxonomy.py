"""Canonical event taxonomy shared by extraction, maps, storage and comparison."""
VERSION = 'events_v6'
EVENT_TYPES = {'shooting', 'assault', 'robbery', 'homicide', 'rape', 'organised_crime', 'looting',
               'mass_event', 'arrest', 'extortion', 'kidnapping'}
# Historical assaults cannot be relabelled as robbery without theft evidence.
LEGACY_EVENT_TYPES = {'attack_on_driver'}
LEGACY_MASS_EVENT_TYPES = {'protest', 'riot', 'strike', 'blockade'}


def canonical_event_type(value):
    return 'mass_event' if isinstance(value, str) and value in LEGACY_MASS_EVENT_TYPES else value
