import json
from pathlib import Path
import unittest

from pipelines.news_feed_aggregation.taxonomy import EVENT_TYPES, canonical_event_type
from pipelines.news_feed_aggregation.extraction_schema import SCHEMA
from pipelines.news_feed_aggregation.n8n.build_workflow import build
from pipelines.news_feed_aggregation.silver_summary import summarize
from pipelines.news_feed_aggregation.validation import validate_mentions
from pipelines.news_feed_aggregation.webapp.news_cartography import MARKERS, marker_spec


class ExpandedCrimeTests(unittest.TestCase):
    def validate(self, kind, quote, city='mexico_city'):
        place = 'Santa Fe' if city == 'mexico_city' else 'Beograd'
        date = '17 de noviembre de 2026'
        mention = {'event_type': kind, 'event_date': '2026-11-17', 'started_at': None,
            'ongoing': None, 'place_text': place, 'quote': quote,
            'date_evidence': date, 'time_evidence': None}
        return validate_mentions({'status': 'extracted', 'mentions': [mention]},
            f'El {date} en {place}. {quote}', city=city)

    def test_new_schema_and_markers(self):
        values = SCHEMA['properties']['mentions']['items']['properties']['event_type']['enum']
        self.assertEqual(set(values), EVENT_TYPES)
        self.assertTrue({'robbery', 'homicide', 'rape', 'extortion', 'kidnapping'} <= set(values))
        self.assertNotIn('attack_on_driver', values)
        self.assertEqual(set(MARKERS), EVENT_TYPES)
        # No automatic false relabelling of historical violence as theft.
        self.assertEqual(canonical_event_type('attack_on_driver'), 'attack_on_driver')
        self.assertEqual(marker_spec('attack_on_driver')['letter'], 'D')

    def test_search_configs_cover_both_cities(self):
        root = Path(__file__).resolve().parents[1] / 'pipelines/news_feed_aggregation'
        for name in ['queries_mexico_city.json', 'queries_belgrade_serbia.json']:
            config = json.loads((root / name).read_text())
            ids = [q['id'] for q in config['queries']]
            self.assertEqual(len(ids), 14 if config['city'] == 'mexico_city' else 9)
            self.assertEqual(len(ids), len(set(ids)))
            self.assertTrue({'assault', 'homicide', 'rape'} <= set(ids))
            self.assertNotIn('attack_on_driver', ids)
            if config['city'] == 'mexico_city':
                self.assertTrue({'robbery_street_transit', 'robbery_vehicle', 'robbery_business',
                                 'extortion', 'kidnapping'} <= set(ids))
                queries = {q['id']: q['query'] for q in config['queries']}
                self.assertNotIn('"robo de vehículo"', queries['robbery_vehicle'])
                self.assertNotIn('robo a casa habitación', ' '.join(queries.values()))
                export = json.loads((root / 'n8n/bronze_mexico_city_daily.json').read_text())
                self.assertEqual(export, build())

    def test_new_query_ids_in_silver_summary(self):
        kinds = {'robbery_street_transit': 'robbery', 'robbery_vehicle': 'robbery',
                 'robbery_business': 'robbery', 'extortion': 'extortion', 'kidnapping': 'kidnapping'}
        rows = [{'bronze_references': [{'query_id': query}], 'mentions': [{'event_type': kind}]}
                for query, kind in kinds.items()]
        self.assertEqual({k: v['accepted_mentions'] for k, v in summarize(rows).items()},
                         dict.fromkeys(kinds, 1))

    def test_extortion_and_kidnapping_require_source_evidence(self):
        for kind, quote in [('extortion', 'Los comerciantes denunciaron cobro de piso.'),
                            ('kidnapping', 'Secuestraron a una persona.')]:
            with self.subTest(kind=kind):
                self.assertEqual(self.validate(kind, quote)['mentions'][0]['event_type'], kind)
        for kind, quote in [('extortion', 'La policía reportó una riña.'),
                            ('kidnapping', 'Reportaron la desaparición de una persona.'),
                            ('kidnapping', 'La víctima escapó de un intento de secuestro.'),
                            ('kidnapping', 'La policía reportó un secuestro virtual.')]:
            with self.subTest(kind=kind, quote=quote):
                self.assertFalse(self.validate(kind, quote)['mentions'])

    def test_any_victim_robbery_and_completed_offences(self):
        for kind, quote in [('assault', 'Dos personas resultaron heridas en una riña.'),
                             ('robbery', 'Asaltaron a un peatón y le quitaron el bolso.'),
                             ('homicide', 'La víctima fue asesinada.'),
                             ('rape', 'Denunció una violación sexual.')]:
            with self.subTest(kind=kind):
                self.assertEqual(self.validate(kind, quote)['mentions'][0]['event_type'], kind)
        for kind, quote in [('robbery', 'Un conductor resultó lesionado tras una discusión.'),
                            ('robbery', 'Robaron una bicicleta sin violencia.'),
                            ('homicide', 'Se reportó un intento de homicidio.'),
                            ('rape', 'Se denunció una violación de derechos humanos.')]:
            with self.subTest(kind=kind, quote=quote):
                self.assertFalse(self.validate(kind, quote)['mentions'])

    def test_serbian_scripts(self):
        # Date semantics are tested separately; assert event markers for both scripts.
        from pipelines.news_feed_aggregation.validation import event_support_pattern, serbian_latin
        import re
        for kind, quote in [('robbery', 'Оружано разбојништво у Београду'),
                            ('homicide', 'Убијена је жена'), ('rape', 'Пријављено силовање')]:
            self.assertRegex(serbian_latin(quote), re.compile(event_support_pattern(kind, 'belgrade')))
