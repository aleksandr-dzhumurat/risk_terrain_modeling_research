import unittest

from pipelines.news_feed_aggregation.generate_map import build_features, render, static_request, download_static, add_static_legend
from PIL import Image
import io
from unittest.mock import patch
import httpx


class MapTests(unittest.TestCase):
    def test_legend_preserves_attribution_strip(self):
        image = Image.new('RGB', (800, 600), 'blue')
        raw = io.BytesIO(); image.save(raw, format='PNG')
        output = Image.open(io.BytesIO(add_static_legend(raw.getvalue(), {'features': []})))
        self.assertEqual(output.size, (800, 600))
        self.assertEqual(output.getpixel((20, 590)), (0, 0, 255))
        self.assertNotEqual(output.getpixel((25, 530)), (0, 0, 255))

    def test_boundary_replaces_bbox_and_groups_mentions(self):
        geometry = {'type': 'Polygon', 'coordinates': [[[-99.2,19.2],[-99.1,19.2],[-99.15,19.3],[-99.2,19.2]]]}
        boundary = {'geometry': geometry, 'properties': {'name': 'Iztapalapa', 'level': 'district', 'source': 'OSM'}}
        row = {'status': 'geocoded', 'place_text': 'alcaldía Iztapalapa', 'url': 'https://example.com',
               'event_date': '2026-11-17', 'event_type': 'protest', 'selected': {'precision': 'district'}}
        data, skipped = build_features([row, dict(row, event_type='blockade')], [boundary])
        self.assertEqual(skipped, {})
        self.assertEqual(len(data['features']), 1)
        self.assertEqual(data['features'][0]['geometry'], geometry)
        props = data['features'][0]['properties']
        self.assertEqual(props['n_mentions'], 2)
        self.assertEqual(props['event_types'], ['mass_event'])
        self.assertEqual(props['geometry_role'], 'named_area_boundary')

    def test_static_overlay_omits_article_properties(self):
        data, _ = build_features([{'status': 'geocoded', 'quote': 'private text',
            'url': 'https://private.example', 'selected': {'bbox': [-99.2, 19.2, -99.1, 19.3]}}])
        request = static_request(data, 'mexico_city', 'test-token')
        self.assertNotIn('private', str(request.url))
        self.assertIn('geojson(', str(request.url))
        self.assertIn('auto/1280x900.png', str(request.url))

    def test_static_http_error_never_exposes_token(self):
        with patch('pipelines.news_feed_aggregation.generate_map.httpx.Client') as client:
            client.return_value.__enter__.return_value.send.return_value = httpx.Response(429)
            with self.assertRaisesRegex(ValueError, '^Mapbox static image HTTP 429$'):
                download_static({'features': []}, 'mexico_city', 'secret', 800, 600)

    def test_only_selected_valid_bboxes(self):
        good = {'status': 'geocoded', 'selected': {'bbox': [-99.2, 19.2, -99.1, 19.3]}}
        data, skipped = build_features([good, {'status': 'ambiguous'},
            {'status': 'geocoded', 'selected': {'bbox': [1, 2, 0, 3]}},
            {'status': 'geocoded', 'selected': {'representative_point': [1, 2]}}])
        self.assertEqual(len(data['features']), 1)
        ring = data['features'][0]['geometry']['coordinates'][0]
        self.assertEqual(ring[0], ring[-1])
        self.assertEqual(skipped, {'ambiguous': 1, 'invalid_bbox': 1, 'no_bbox': 1})

    def test_untrusted_text_cannot_close_script(self):
        html = render({'features': [], 'unsafe': '</script><img src=x>'}, {}, 'mexico_city')
        self.assertNotIn('</script><img', html)
        self.assertIn('\\u003c/script', html)


if __name__ == '__main__':
    unittest.main()
