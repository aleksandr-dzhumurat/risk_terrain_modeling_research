import json
import unittest

import httpx
from shapely.geometry import box

from pipelines.news_feed_aggregation.geocode import classify
from pipelines.news_feed_aggregation.geocode_districts import district_membership
from pipelines.news_feed_aggregation.google_api import search_place_candidates


CITY = {'bbox': [-99.5, 19, -98.8, 19.8], 'country_code': 'mx'}


def response(name, kind='district'):
    return {'features': [{'geometry': {'type': 'Point', 'coordinates': [-99.14, 19.42]},
        'properties': {'name': name, 'feature_type': kind,
                       'context': {'country': {'country_code': 'MX'}}}}]}


class PlaceQualityTests(unittest.IsolatedAsyncioTestCase):
    def test_spelling_and_street_abbreviations(self):
        for source, name, kind in [('Dr. Mora', 'Calle Doctor Mora', 'street'),
            ('Calz. de Tlalpan', 'Calzada de Tlalpan', 'street'),
            ('Kiosko Morisco', 'Kiosco Morisco', 'poi'),
            ('Chinampac de Juárez', 'Chinam Pac de Juárez', 'district')]:
            with self.subTest(source=source):
                self.assertEqual(classify(response(name, kind), source, CITY)['status'], 'geocoded')

    def test_structured_street_and_house_number(self):
        data = response('Av. P.º de la Reforma 476, Juárez', 'address')
        data['features'][0]['properties']['address_components'] = [
            {'types': ['route'], 'long_name': 'Avenida Paseo de la Reforma'},
            {'types': ['street_number'], 'long_name': '476'}]
        entity = {'place_name': 'colonia Juárez', 'place_type': 'neighbourhood',
                  'address_text': 'Paseo de la Reforma número 476', 'location_relation': 'at'}
        self.assertEqual(classify(data, 'Paseo de la Reforma número 476, colonia Juárez', CITY, entity)['status'], 'geocoded')
        data['features'][0]['properties']['address_components'][1]['long_name'] = '478'
        self.assertNotEqual(classify(data, 'Paseo de la Reforma número 476, colonia Juárez', CITY, entity)['status'], 'geocoded')

    def test_google_premise_identity_without_retyping_route_as_poi(self):
        data = response('Senado de la República', 'unknown')
        props = data['features'][0]['properties']
        props.update(lookup_method='google_places_text_search', provider_types=['premise', 'street_address'])
        self.assertEqual(classify(data, 'Senado de la República', CITY)['status'], 'geocoded')
        data = response('Plaza de la Constitución', 'unknown')
        data['features'][0]['properties'].update(lookup_method='google_places_text_search', provider_types=['route'])
        self.assertNotEqual(classify(data, 'Plaza de la Constitución', CITY)['status'], 'geocoded')

    def test_verified_polygons_can_resolve_missing_point_district(self):
        data = response('Museo Franz Mayer', 'poi')
        entity = {'place_name': 'Museo Franz Mayer', 'place_type': 'museum',
                  'district': 'Cuauhtémoc', 'location_relation': 'at'}
        self.assertEqual(classify(data, 'Museo Franz Mayer', CITY, entity)['status'], 'needs_review')
        boundaries = [({'name': 'Cuauhtémoc', 'source': 'verified-snapshot'}, box(-99.2, 19.3, -99, 19.5))]
        self.assertEqual(classify(data, 'Museo Franz Mayer', CITY, entity, boundaries)['status'], 'geocoded')
        # An area representative point does not establish full area containment.
        entity.update(place_name='Doctores', place_type='neighbourhood')
        self.assertNotEqual(classify(response('Doctores', 'district'), 'Doctores', CITY,
            entity, boundaries)['status'], 'geocoded')

    def test_generic_reference_vs_named_neighbourhood(self):
        self.assertEqual(classify(response('Zona Centro'), 'zona centro', CITY)['status'], 'needs_review')
        self.assertEqual(classify(response('Doctores'), 'colonia Doctores', CITY)['status'], 'geocoded')
        self.assertEqual(classify(response('Doctores'), 'cerca de Doctores', CITY)['status'], 'needs_review')

    def test_institution_requires_poi_identity(self):
        name = 'Cámara de Diputados'
        self.assertEqual(classify(response(name, 'address'), name, CITY)['status'], 'needs_review')
        self.assertEqual(classify(response(name, 'poi'), name, CITY)['status'], 'geocoded')
        self.assertEqual(classify(response('H. Congreso de la Unión 66', 'poi'), name, CITY)['status'], 'needs_review')
        ceav = response('CEAV-Comisión Ejecutiva de Atención a Víctimas', 'poi')
        self.assertEqual(classify(ceav, 'sede de CEAV', CITY)['status'], 'geocoded')
        ceav['features'].append(ceav['features'][0].copy())
        ceav['features'][1]['properties'] = {**ceav['features'][0]['properties'], 'provider_id': 'other-office'}
        self.assertEqual(classify(ceav, 'sede de CEAV', CITY)['status'], 'ambiguous')

    def test_local_namesakes_and_coarse_city_are_not_accepted(self):
        self.assertEqual(classify(response('en la ciudad', 'poi'), 'en la ciudad', CITY)['status'], 'needs_review')
        self.assertNotEqual(classify(response('Calle Bosque de Chapultepec', 'street'),
            'Bosque de Chapultepec', CITY)['status'], 'geocoded')
        self.assertNotEqual(classify(response('Juchitán', 'street'), 'Juchitán', CITY)['status'], 'geocoded')
        self.assertEqual(classify(response('CEAVI-Comisión Ejecutiva de Atención a Víctimas', 'poi'),
            'sede de CEAV', CITY)['status'], 'needs_review')

    def test_structured_place_name_separate_from_context(self):
        entity = {'place_name': 'Museo Franz Mayer', 'place_type': 'museum',
                  'location_relation': 'at', 'district': 'Cuauhtémoc'}
        data = response('Museo Franz Mayer', 'poi')
        data['features'][0]['properties']['address_components'] = [
            {'types': ['administrative_area_level_3'], 'long_name': 'Cuauhtémoc'}]
        row = classify(data,
                       'Museo Franz Mayer, Cuauhtémoc, Ciudad de México', CITY, entity)
        self.assertEqual(row['status'], 'geocoded')
        row = classify(response('Av. Hidalgo 45, Cuauhtémoc, Ciudad de México', 'poi'),
                       'Museo Franz Mayer, Cuauhtémoc, Ciudad de México', CITY, entity)
        self.assertNotEqual(row['status'], 'geocoded')

    def test_district_context_blocks_wrong_namesake(self):
        entity = {'place_name': 'Plaza Cívica Emiliano Zapata', 'place_type': 'poi',
                  'location_relation': 'at', 'district': 'Tláhuac'}
        data = response('Plaza Cívica Emiliano Zapata', 'poi')
        data['features'][0]['properties']['address_components'] = [
            {'types': ['administrative_area_level_3'], 'long_name': 'Iztapalapa'}]
        row = classify(data, 'Plaza Cívica Emiliano Zapata, alcaldía Tláhuac', CITY, entity)
        self.assertEqual(row['status'], 'needs_review')
        self.assertIn('source_provider_district_conflict', row['review_reasons'])
        data['features'][0]['properties']['address_components'][0]['long_name'] = 'Tláhuac'
        self.assertEqual(classify(data, 'Plaza Cívica Emiliano Zapata, alcaldía Tláhuac', CITY, entity)['status'], 'geocoded')

    def test_reforma_address_precedence(self):
        from pipelines.news_feed_aggregation.place_quality import location_plan
        entity = {'place_name': 'colonia Juárez', 'address_text': 'Paseo de la Reforma número 476',
                  'place_type': 'neighbourhood', 'location_relation': 'at'}
        place = 'Paseo de la Reforma número 476, en la colonia Juárez'
        self.assertEqual(location_plan(place, entity)['kind'], 'address')
        self.assertIn('476', location_plan(place, entity)['query'])
        self.assertNotEqual(classify(response('Juárez'), place, CITY, entity)['status'], 'geocoded')

    def test_sublocations_and_multisite_are_reviewed(self):
        for place, name in [('la zona cerca al Senado de la República', 'Senado de la República'),
                            ('Bajo puente del Estadio Banorte', 'Estadio Banorte'),
                            ('Palacio Nacional (Costado Sur)', 'Palacio Nacional'),
                            ('la cancha de tenis del Complejo Cultural Los Pinos', 'Complejo Cultural Los Pinos'),
                            ('Monumento a la Madre, Av División del Norte y Av Cuauhtémoc, y Av Gran Canal y Circuito Interior', 'Monumento a la Madre')]:
            with self.subTest(place=place):
                entity = {'place_name': name, 'place_type': 'poi', 'location_relation': 'at'}
                self.assertEqual(classify(response(name, 'poi'), place, CITY, entity)['status'], 'needs_review')

    def test_nonconflicting_address_candidate_survives(self):
        data = response('Centro Cultural Futurama', 'poi')
        bad = data['features'][0]
        bad['properties']['provider_id'] = 'bad'
        bad['properties']['address_components'] = [{'types': ['street_number'], 'long_name': '15'}]
        good = response('Centro Cultural Futurama', 'poi')['features'][0]
        good['properties']['provider_id'] = 'good'
        good['properties']['address_components'] = [{'types': ['street_number'], 'long_name': '7'}]
        data['features'].append(good)
        entity = {'place_name': 'Centro Cultural Futurama', 'place_type': 'institution',
                  'location_relation': 'at', 'address_text': 'calle Otavalo #7'}
        row = classify(data, 'Centro Cultural Futurama', CITY, entity)
        self.assertEqual(row['status'], 'geocoded')
        self.assertEqual(row['selected']['provider_id'], 'good')

    def test_state_filter_rejects_neighbouring_state(self):
        data = response('Bosque de Chapultepec', 'poi')
        data['features'][0]['properties']['address_components'] = [
            {'types': ['administrative_area_level_1'], 'long_name': 'Estado de México'}]
        self.assertNotEqual(classify(data, 'Bosque de Chapultepec', CITY)['status'], 'geocoded')

    def test_address_with_colonia_is_not_area_intent(self):
        data = response('Dr. Lavista 114, Doctores', 'address')
        self.assertEqual(classify(data, 'Dr. Lavista 114, Colonia Doctores', CITY)['status'], 'geocoded')

    def test_crossing_cannot_become_district(self):
        place = 'en el cruce de las calles Madero y Motolinía, en el Centro Histórico de la Ciudad de México'
        entity = {'place_name': 'Centro Histórico', 'address_text': 'cruce de las calles Madero y Motolinía',
                  'place_type': 'intersection', 'location_relation': 'at'}
        self.assertNotEqual(classify(response('Centro Histórico', 'neighborhood'), place, CITY, entity)['status'], 'geocoded')
        from pipelines.news_feed_aggregation.place_quality import location_plan
        self.assertEqual(location_plan(place, entity)['query'], 'Madero y Motolinía')
        entity['place_type'] = 'district'
        self.assertEqual(location_plan(place, entity)['kind'], 'intersection')

    def test_named_landmark_overrides_false_city_type(self):
        entity = {'place_name': 'Zócalo de CDMX', 'place_type': 'city', 'location_relation': 'city_only'}
        row = classify(response('Zócalo', 'poi'), 'Zócalo de CDMX', CITY, entity)
        self.assertEqual(row['status'], 'geocoded')

    def test_conflicting_house_number_with_matching_venue(self):
        data = response('Centro Cultural Futurama', 'poi')
        data['features'][0]['properties']['address_components'] = [
            {'types': ['street_number'], 'long_name': '15'}]
        entity = {'place_name': 'Centro Cultural Futurama', 'place_type': 'institution',
                  'location_relation': 'at', 'address_text': 'calle Otavalo #7'}
        row = classify(data, 'Centro Cultural Futurama', CITY, entity)
        self.assertEqual(row['status'], 'needs_review')
        self.assertIn('source_provider_address_conflict', row['review_reasons'])

    def test_membership_respects_area_uncertainty_and_shared_boundary(self):
        boundaries = [({'name': 'Cuauhtémoc', 'source': 'verified-source'}, box(-99.2, 19.3, -99, 19.5))]
        row = classify(response('Doctores'), 'colonia Doctores', CITY)
        self.assertEqual(district_membership(row, boundaries)['status'], 'unverified')
        row = classify(response('Cámara de Diputados', 'poi'), 'Cámara de Diputados', CITY)
        self.assertEqual(district_membership(row, boundaries)['status'], 'verified')
        self.assertTrue(row['selected']['administrative_membership_verified'])
        self.assertEqual(district_membership(row, boundaries * 2)['status'], 'unverified')

    async def test_places_name_types_and_address_retained(self):
        def handler(request):
            self.assertEqual(request.method, 'POST')
            self.assertIn('places.displayName', request.headers['X-Goog-FieldMask'])
            body = json.loads(request.content)
            self.assertEqual(body['locationBias']['circle']['center'], {'longitude': -99.1332, 'latitude': 19.4326})
            self.assertNotIn('locationRestriction', body)
            return httpx.Response(200, json={'places': [{
                'id': 'camara', 'displayName': {'text': 'Cámara de Diputados'},
                'location': {'longitude': -99.14, 'latitude': 19.42},
                'types': ['point_of_interest', 'establishment'],
                'addressComponents': [{'types': ['country'], 'shortText': 'MX'}],
                'formattedAddress': 'H. Congreso de la Unión 66'}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            result = await search_place_candidates('Cámara de Diputados', city='Ciudad de México',
                country_code='mx', bbox=CITY['bbox'], language='es', google_api_key='secret', client=client,
                center=[-99.1332, 19.4326])
        candidate = classify(result['response'], 'Cámara de Diputados', CITY)
        self.assertEqual(candidate['status'], 'geocoded')
        self.assertEqual(candidate['selected']['provider_types'], ['point_of_interest', 'establishment'])
        self.assertTrue(candidate['selected']['address_components'])
