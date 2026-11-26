import unittest

from shapely.geometry import box, Polygon, LineString

from pipelines.news_feed_aggregation.webapp.geofabrik_basemap import geometry_elements


class GeofabrikGeometryTests(unittest.TestCase):
    def test_polygons_preserve_holes(self):
        polygon = Polygon([(0,0),(4,0),(4,4),(0,4)], [[(1,1),(1,2),(2,2),(2,1)]])
        result = geometry_elements(polygon, {'natural': 'water'}, box(-1,-1,5,5))
        self.assertEqual(len(result), 1)
        self.assertEqual(len(result[0]['polygon_rings']), 2)

    def test_road_is_clipped_not_relocated(self):
        line = LineString([(-2,1),(4,1)])
        result = geometry_elements(line, {'highway': 'primary'}, box(0,0,2,2))
        self.assertEqual(result[0]['geometry'], [{'lon': 0., 'lat': 1.}, {'lon': 2., 'lat': 1.}])
        self.assertEqual(geometry_elements(line, {'highway': 'primary'}, box(10,10,11,11)), [])
