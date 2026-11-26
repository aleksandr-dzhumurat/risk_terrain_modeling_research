import unittest

from pipelines.news_feed_aggregation.geo_entities import validate_geo, explicit_outside_context, nonspatial_place, event_title_place
from pipelines.news_feed_aggregation.event_geography import outside_city_place
from pipelines.news_feed_aggregation.validation import validate_mentions


class GeoEntityTests(unittest.TestCase):
    def test_known_upstream_entity_errors(self):
        self.assertTrue(event_title_place('El Vitae Fest 202'))
        self.assertTrue(event_title_place('Desfile Militar'))
        self.assertFalse(event_title_place('Museo del Desfile Militar'))
        self.assertTrue(outside_city_place('Zapopan', 'mexico_city'))
        self.assertFalse(outside_city_place('calle Zapopan', 'mexico_city'))
    def test_temporal_phrase_is_not_a_place(self):
        self.assertTrue(nonspatial_place('En noviembre de 2025'))
        self.assertFalse(nonspatial_place('Avenida 20 de Noviembre'))
    def entity(self, **changes):
        return dict(place_name='Bosque de Chapultepec', address_text=None, place_type='park',
                    city='Ciudad de México', state=None, district=None,
                    location_evidence='Bosque de Chapultepec, Ciudad de México',
                    location_relation='at', **changes)

    def test_evidence_and_components_are_checked(self):
        entity = self.entity()
        text = 'El 17 de noviembre de 2026 hubo un bloqueo en Bosque de Chapultepec, Ciudad de México.'
        clean, errors = validate_geo(entity, text, 'Bosque de Chapultepec, Ciudad de México')
        self.assertFalse(errors)
        self.assertEqual(clean['place_type'], 'park')
        entity['district'] = 'Miguel Hidalgo'
        warnings = []
        clean, errors = validate_geo(entity, text, 'Bosque de Chapultepec', warnings)
        self.assertFalse(errors)
        self.assertIsNone(clean['district'])
        self.assertIn('unsupported_geo_district_removed', warnings)

    def test_evidence_cannot_come_from_another_place(self):
        entity = self.entity()
        text = 'Zócalo. Bosque de Chapultepec, Ciudad de México.'
        self.assertIn('geo_evidence_not_linked_to_place', validate_geo(entity, text, 'Zócalo')[1])

    def test_end_to_end_validation_and_external_context(self):
        text = 'El 17 de noviembre de 2026 hubo un bloqueo en Bosque de Chapultepec, Ciudad de México.'
        mention = {'event_type': 'mass_event', 'event_date': '2026-11-17',
            'started_at': None, 'ongoing': None, 'place_text': 'Bosque de Chapultepec',
            'quote': 'hubo un bloqueo en Bosque de Chapultepec',
            'date_evidence': 'El 17 de noviembre de 2026', 'time_evidence': None,
            'geo_entity': self.entity()}
        result = validate_mentions({'status': 'extracted', 'mentions': [mention]}, text)
        self.assertEqual(result['mentions'][0]['geo_entity']['place_type'], 'park')
        mention['geo_entity']['city'] = 'Invented city'
        result = validate_mentions({'status': 'extracted', 'mentions': [mention]}, text)
        self.assertIsNone(result['mentions'][0]['geo_entity']['city'])
        self.assertEqual(result['mentions'][0]['original_geo_entity']['city'], 'Invented city')
        self.assertIn('unsupported_geo_city_removed', result['mentions'][0]['validation_warnings'])
        mention['geo_entity']['place_name'] = 'Invented place'
        result = validate_mentions({'status': 'extracted', 'mentions': [mention]}, text)
        self.assertFalse(result['mentions'])
        self.assertTrue(explicit_outside_context({'city': 'Juchitán', 'state': 'Oaxaca'}, 'mexico_city'))
        self.assertFalse(explicit_outside_context({'city': 'Ciudad de México'}, 'mexico_city'))
