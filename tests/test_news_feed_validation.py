import unittest

from pipelines.news_feed_aggregation.validation import validate_mentions, quote_token_overlap


class MentionValidationTests(unittest.TestCase):
    def mention(self, **changes):
        return dict({'event_type': 'blockade', 'event_date': '2026-11-17',
            'started_at': None, 'ongoing': None, 'place_text': 'Santa Fe',
            'quote': 'bloqueo en Santa Fe', 'date_evidence': 'El 17 de noviembre de 2026 hubo bloqueo en Santa Fe',
            'time_evidence': None}, **changes)

    def check(self, mentions, text=None, **kwargs):
        return validate_mentions({'status': 'extracted', 'mentions': mentions},
            text or 'El 17 de noviembre de 2026 hubo bloqueo en Santa Fe a las 08:30 horas.',
            published_date='2026-11-18T12:00:00-06:00', reference_date='2026-11-24T12:00:00-06:00', **kwargs)

    def test_one_bad_mention_does_not_discard_good(self):
        result = self.check([self.mention(), self.mention(event_date=None, quote='')])
        self.assertEqual(result['status'], 'extracted')
        self.assertEqual(result['validation_status'], 'partial')
        self.assertEqual(len(result['mentions']), 1)
        self.assertEqual(result['rejected_mentions'][0]['mention_index'], 1)
        self.assertIn('quote_missing', result['rejected_mentions'][0]['reason_codes'])

    def test_no_date_from_publication_metadata(self):
        result = self.check([self.mention(date_evidence=None)],
            text='Posted: 2026-11-17T12:00:00-06:00\nbloqueo en Santa Fe')
        self.assertEqual(result['mentions'], [])
        self.assertIn('date_evidence_missing', result['rejected_mentions'][0]['reason_codes'])

    def test_evidence_cannot_come_from_reader_comments(self):
        result = self.check([self.mention()], text='Article\nComments\nEl 17 de noviembre de 2026 hubo bloqueo en Santa Fe')
        self.assertEqual(result['status'], 'error')

    def test_long_supported_quote_is_trimmed_with_original_preserved(self):
        text = 'El 17 de noviembre de 2026 hubo bloqueo en Santa Fe. ' + 'palabra ' * 51
        result = self.check([self.mention(quote=('palabra ' * 51).strip()), self.mention(quote='fabricated quote')], text=text)
        self.assertEqual(len(result['mentions'][0]['quote'].split()), 50)
        self.assertEqual(len(result['mentions'][0]['original_quote'].split()), 51)
        self.assertIn('quote_truncated_to_50_words', result['mentions'][0]['validation_warnings'])
        self.assertIn('quote_not_in_editorial_text', result['rejected_mentions'][0]['reason_codes'])

    def test_quote_typography_and_whitespace_are_tolerated(self):
        text = 'El 17 de noviembre de 2026 hubo bloqueo en Santa Fe. “Bloqueo”\n en\u00a0Santa Fe — continúa.'
        result = self.check([self.mention(quote='"bloqueo" en Santa Fe - continúa.')], text=text)
        self.assertEqual(result['status'], 'extracted')
        self.assertIn('quote_matched_after_normalization', result['mentions'][0]['validation_warnings'])

    def test_unseen_words_are_rejected(self):
        text = 'El 17 de noviembre de 2026 hubo bloqueo en Santa Fe. La policía llegó después.'
        for quote in ['manifestación en Santa Fe', 'incendio devastador destruyó edificio']:
            with self.subTest(quote=quote):
                result = self.check([self.mention(quote=quote)], text=text)
                self.assertEqual(result['status'], 'error')

    def test_bag_of_words_allows_reordering_and_separate_fragments(self):
        text = 'El 17 de noviembre de 2026 hubo bloqueo en Santa Fe. La policía llegó después.'
        quote = 'policía llegó ... bloqueo Santa Fe'
        result = self.check([self.mention(quote=quote)], text=text)
        self.assertEqual(result['status'], 'extracted')
        self.assertEqual(result['mentions'][0]['quote_token_overlap'], 1.0)
        self.assertIn('quote_matched_by_token_overlap', result['mentions'][0]['validation_warnings'])

    def test_overlap_counts_repetitions_and_empty_tokens(self):
        self.assertEqual(quote_token_overlap('fuego fuego fuego', 'fuego'), 1 / 3)
        self.assertEqual(quote_token_overlap('...', 'source text'), 0)
        self.assertEqual(quote_token_overlap('uno dos tres cuatro cinco seis siete',
                                           'uno dos tres cuatro cinco seis'), 6 / 7)

    def test_normalized_quote_cannot_come_from_comments(self):
        text = 'El 17 de noviembre de 2026 hubo bloqueo en Santa Fe\nComments\nUna “noticia” del lector'
        result = self.check([self.mention(quote='una "noticia" del lector')], text=text)
        self.assertEqual(result['status'], 'error')

    def test_unproven_midnight_removed_but_record_kept(self):
        result = self.check([self.mention(started_at='2026-11-17T00:00:00-06:00')])
        self.assertIsNone(result['mentions'][0]['started_at'])
        self.assertIn('unsupported_time_removed', result['mentions'][0]['validation_warnings'])

    def test_proven_local_time_kept(self):
        result = self.check([self.mention(started_at='2026-11-17T08:30:00-06:00', time_evidence='a las 08:30 horas')])
        self.assertEqual(result['mentions'][0]['started_at'], '2026-11-17T08:30:00-06:00')

    def test_historical_and_planned_dates_are_not_current(self):
        for day, expected in [('2026-03-16', 'historical'), ('2027-02-05', 'planned')]:
            text = f'El {day} hubo bloqueo en Santa Fe'
            result = self.check([self.mention(event_date=day, date_evidence=text)], text=text)
            self.assertEqual(result['mentions'][0]['temporal_class'], expected)

    def test_explicit_relative_date_requires_publication_reference(self):
        m = self.mention(date_evidence='Ayer hubo bloqueo en Santa Fe')
        result = self.check([m], text='Ayer hubo bloqueo en Santa Fe')
        self.assertEqual(result['status'], 'extracted')
        result = validate_mentions({'status': 'extracted', 'mentions': [m]}, 'Ayer hubo bloqueo en Santa Fe')
        self.assertEqual(result['status'], 'error')

    def test_relative_weekdays_are_resolved_from_publication_day(self):
        for evidence, day in [('este martes', '2026-11-17'),
                              ('el pasado martes', '2026-11-10'),
                              ('el próximo martes', '2026-11-24')]:
            with self.subTest(evidence=evidence):
                text = f'{evidence}: bloqueo en Santa Fe'
                value = {'status': 'extracted', 'mentions': [self.mention(event_date=day, date_evidence=evidence)]}
                result = validate_mentions(value, text, published_date='2026-11-17T12:00:00-06:00')
                self.assertEqual(result['status'], 'extracted')
                self.assertEqual(validate_mentions(value, text)['status'], 'error')
        result = self.check([self.mention(date_evidence='martes')], text='martes: bloqueo en Santa Fe')
        self.assertEqual(result['status'], 'error')

    def test_gunfire_work_stoppage_and_arrest_need_type_evidence(self):
        for event_type, evidence in [('shooting', 'aparecieron cuerpos'),
                                      ('arrest', 'investigación de un grupo')]:
            text = f'El 17 de noviembre de 2026 hubo bloqueo en Santa Fe. {evidence}'
            result = self.check([self.mention(event_type=event_type, quote=evidence)], text=text)
            self.assertIn('event_type_not_supported_by_quote', result['rejected_mentions'][0]['reason_codes'])
        for event_type, quote in [('shooting', 'se escucharon disparos'),
                                  ('strike', 'huelga de trabajadores'),
                                  ('arrest', 'detuvieron a un sospechoso')]:
            text = f'El 17 de noviembre de 2026 hubo bloqueo en Santa Fe. {quote}'
            self.assertEqual(self.check([self.mention(event_type=event_type, quote=quote)], text=text)['status'], 'extracted')

    def test_approximate_time_not_converted_to_exact_clock(self):
        text = 'El 17 de noviembre de 2026 hubo bloqueo en Santa Fe, poco antes de las 20:00 horas.'
        result = self.check([self.mention(started_at='2026-11-17T20:00:00-06:00',
            time_evidence='poco antes de las 20:00 horas')], text=text)
        self.assertIsNone(result['mentions'][0]['started_at'])

    def test_trimming_does_not_hide_fabricated_tail(self):
        text = 'El 17 de noviembre de 2026 hubo bloqueo en Santa Fe. ' + 'palabra ' * 50
        quote = 'palabra ' * 50 + 'inventado ' * 20
        result = self.check([self.mention(quote=quote)], text=text)
        self.assertEqual(result['status'], 'error')


if __name__ == '__main__':
    unittest.main()
