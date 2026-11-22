import tempfile
import unittest
from pathlib import Path

import h3
import numpy as np
import polars as pl

from research.chicago.common import digest, write_json
from research.chicago.datasets.h3 import MIN_TYPE_EVENTS, build_poi, category_index, verify


class H3DatasetTests(unittest.TestCase):
    def test_train_vocabulary_threshold_and_fallback(self):
        types = pl.Series(["KEPT"] * MIN_TYPE_EVENTS + ["RARE"] * (MIN_TYPE_EVENTS - 1) + [None])
        self.assertEqual(category_index(types), ["KEPT", "other"])

    def test_poi_identity_category_priority_and_outside_support(self):
        lat, lon = 41.88, -87.63

        def poi(osm_type, osm_id, xy):
            return {"properties": {"osm_type": osm_type, "osm_id": osm_id, "amenity": "cafe", "shop": "yes"},
                    "geometry": {"type": "Point", "coordinates": xy}}

        counts, qc = build_poi({"features": [poi("node", 1, [lon, lat]), poi("node", 1, [lon, lat]),
                                             poi("way", 1, [lon, lat]), poi("node", 2, [-87.5, 42.0])]},
                               [h3.latlng_to_cell(lat, lon, 9)])
        np.testing.assert_array_equal(counts[0], [2, 0, 0, 0, 0])
        self.assertEqual((qc["kept"], qc["duplicate"], qc["outside_support"]), (2, 1, 1))

    def test_verify_rejects_changed_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            artifact = root / "data"
            artifact.write_text("first")
            write_json(root / "manifest.json", {"artifacts": {"data": digest(artifact)}})
            verify(root)
            artifact.write_text("changed")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                verify(root)
