import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from pipelines.news_feed_aggregation.webapp.render_news_static import camera, pixel, render
from pipelines.news_feed_aggregation.webapp.news_cartography import MARKERS, marker_layout, view_bounds
from collections import Counter
from pipelines.news_feed_aggregation.webapp.vector_basemap import geometry_paths, tile_class, decode_tile


class WebappStaticTests(unittest.TestCase):
    def test_vector_tile_coordinates_and_geometry(self):
        # MoveTo (1,1), LineTo (11,1), LineTo (11,11), ClosePath.
        self.assertEqual(geometry_paths([9, 2, 2, 18, 20, 0, 0, 20, 15]),
                         [[(1, 1), (11, 1), (11, 11), (1, 1)]])
        tile = tile_class()()
        layer = tile.layers.add(name='road', extent=4096, version=2)
        layer.keys.append('class')
        layer.values.add(string_value='primary')
        feature = layer.features.add(type=2)
        feature.tags.extend([0, 0])
        feature.geometry.extend([9, 0, 0, 10, 20, 20])
        elements = decode_tile(tile.SerializeToString(), 1, 1, 1)
        self.assertEqual(elements[0]['tags']['highway'], 'primary')
        self.assertAlmostEqual(elements[0]['geometry'][0]['lon'], 0)
        self.assertAlmostEqual(elements[0]['geometry'][0]['lat'], 0)

    def test_categories_at_same_location_remain_distinct(self):
        unique = {'place': {'selected': {'representative_point': [-99.1, 19.4], 'precision': 'poi'},
                            'categories': Counter({'mass_event': 5, 'arrest': 2})}}
        symbols = marker_layout(unique, lambda _: (100, 100))
        self.assertEqual(len(symbols), 2)
        self.assertEqual(sum(s['count'] for s in symbols), 7)
        self.assertEqual(symbols[0]['anchor'], symbols[1]['anchor'])
        self.assertNotEqual(symbols[0]['position'], symbols[1]['position'])
        self.assertEqual(len({v['letter'] for v in MARKERS.values()}), len(MARKERS))
        self.assertEqual(len({v['shape'] for v in MARKERS.values()}), len(MARKERS))

    def test_bounds_match_camera_projection(self):
        center, zoom = camera([[-99.25, 19.3], [-99.1, 19.55]], 1120, 1000)
        w, s, e, n = view_bounds(center, zoom, 1120, 1000)
        self.assertLess(w, -99.25)
        self.assertGreater(e, -99.1)
        self.assertLess(s, 19.3)
        self.assertGreater(n, 19.55)

    def test_camera_projection_fits_points(self):
        points = [[-99.25, 19.3], [-99.1, 19.55]]
        center, zoom = camera(points, 1120, 1000)
        for point in points:
            x, y = pixel(point, center, zoom, 1120, 1000)
            self.assertTrue(69 <= x <= 1051)
            self.assertTrue(69 <= y <= 931)

    def test_offline_export_and_counts_without_network(self):
        manifest = {'batch_id': 'test', 'runs': [{}, {}]}
        rows = [{'status': 'geocoded', 'event_type': 'mass_event', 'event_date': None,
                 'selected': {'provider_id': 'one', 'precision': 'poi',
                              'representative_point': [-99.13, 19.43]}},
                {'status': 'needs_review'}]
        with tempfile.TemporaryDirectory() as directory, patch(
            'pipelines.news_feed_aggregation.webapp.render_news_static.load_gold_batch', return_value=(manifest, rows)), patch(
            'pipelines.news_feed_aggregation.webapp.render_news_static.httpx.get') as api:
            out = Path(directory) / 'map'
            result = render(Path('manifest.json'), 'mexico_city', out, offline=True)
            api.assert_not_called()
            with Image.open(result) as image:
                self.assertEqual(image.size, (2560, 1792))
            self.assertTrue((out / 'map.svg').is_file())
            summary = json.loads((out / 'summary.json').read_text())
            self.assertEqual(summary['n_geocoded_mentions'], 1)
            self.assertEqual(summary['counts']['needs_review'], 1)
            self.assertIsNone(summary['basemap'])

            dark_out = Path(directory) / 'dark'
            render(Path('manifest.json'), 'mexico_city', dark_out, offline=True, style='webapp')
            dark_summary = json.loads((dark_out / 'summary.json').read_text())
            self.assertEqual(Path(dark_summary['style_source']).name, 'news_cartography.py')
            api.assert_not_called()
