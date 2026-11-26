import unittest
from pipelines.news_feed_aggregation.validation import validate_mentions
from pipelines.news_feed_aggregation.geo_entities import validate_geo, explicit_outside_context
from pipelines.news_feed_aggregation.place_quality import location_plan


class GeoContextFixTests(unittest.TestCase):
    def entity(self, name='Calzada Ermita', **changes):
        result=dict(place_name=name, address_text=None, city=None, state=None,
            district=None, place_type='street', location_relation='at',
            location_evidence='En Calzada Ermita ocurrió un ataque, en la colonia Ampliación Ricardo Flores Magón, cerca de la estación Atlalilco.')
        result.update(changes)
        return result

    def test_validated_anchor_recovers_synthesized_place(self):
        evidence=self.entity()['location_evidence']
        mention=dict(event_type='shooting',event_date='2026-10-23',started_at=None,
            ongoing=None,place_text='Calzada Ermita, en la colonia Ampliación Ricardo Flores Magón',
            quote='Se registraron disparos.',date_evidence='23 de octubre de 2026',
            time_evidence=None,geo_entity=self.entity())
        body='El 23 de octubre de 2026. Se registraron disparos. '+evidence
        result=validate_mentions(dict(status='extracted',mentions=[mention]),body,reference_date='2026-11-26')
        self.assertEqual(result['mentions'][0]['place_text'],'Calzada Ermita')
        self.assertEqual(result['mentions'][0]['original_place_text'],mention['place_text'])
        mention['geo_entity']=self.entity(name='Invented street')
        self.assertFalse(validate_mentions(dict(status='extracted',mentions=[mention]),body,reference_date='2026-11-26')['mentions'])

    def test_context_is_used_without_replacing_anchor(self):
        plan=location_plan('Calzada Ermita',self.entity())
        self.assertEqual(plan['name'],'Calzada Ermita')
        self.assertIn('colonia Ampliación Ricardo Flores Magón',plan['query'])
        self.assertEqual(plan['relation'],'at')  # near station does not mean near the street

    def test_infonavit_address_outranks_institution(self):
        entity=self.entity(name='unidad Infonavit',place_type='institution',
            address_text='número 1110 de la avenida Tamaulipas',district='Álvaro Obregón')
        plan=location_plan('unidad Infonavit',entity)
        self.assertEqual(plan['kind'],'address')
        self.assertFalse(plan['poi'])
        self.assertIn('1110',plan['query'])

    def test_near_relation_and_external_city(self):
        evidence='a las afueras de la Fiscalía General de la República (FGR) en la Ciudad de México'
        entity=self.entity(name='Fiscalía General de la República (FGR)',place_type='institution',location_evidence=evidence)
        warnings=[]
        clean,errors=validate_geo(entity,evidence,entity['place_name'],warnings)
        self.assertFalse(errors)
        self.assertEqual(clean['location_relation'],'near')
        self.assertIn('geo_relation_normalized_to_near',warnings)
        self.assertEqual(location_plan(entity['place_name'],entity)['relation'],'near')
        self.assertTrue(explicit_outside_context(dict(city='Puebla'),'mexico_city'))
