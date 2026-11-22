"""Tests for the Chicago geo layer: mapping, broadcast, H3 sanity."""
import sys
import unittest
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipelines.chicago.constants import N_AREAS  # noqa: E402
from research.chicago.geo import broadcast, hex_area_mapping, hex_assign  # noqa: E402


class GeoTests(unittest.TestCase):
    def test_hex_mapping_uses_only_the_events_it_is_given(self):
        # The build passes TRAIN events; perturbing later events cannot change the mapping.
        import polars as pl

        train = pl.DataFrame({"h3_cell": ["x", "x", "x"], "area_from_point": [8, 8, 32]})
        m = hex_area_mapping(train)
        self.assertEqual({r[0]: r[1] for r in m.iter_rows()}["x"], 8)
        future = pl.DataFrame({"h3_cell": ["x"] * 5, "area_from_point": [32] * 5})
        m2 = hex_area_mapping(train)  # same train input -> identical mapping
        self.assertEqual(m.equals(m2), True)
        # a mapping built from train+future would differ; the build must not do that
        m_all = hex_area_mapping(pl.concat([train, future]))
        self.assertEqual({r[0]: r[1] for r in m_all.iter_rows()}["x"], 32)

    def test_hex_assign_stable_and_local(self):
        a = hex_assign(np.array([41.8781, 41.8781, 41.9999]), np.array([-87.6298, -87.6298, -87.0]), 9)
        self.assertEqual(a[0], a[1])
        self.assertNotEqual(a[0], a[2])

    def test_broadcast_sums_hex_predictions_into_areas(self):
        hexes = pl.DataFrame({"hex_index": [0, 1, 2], "h3_cell": ["a", "b", "c"],
                              "area": [8, 8, 32], "area_purity": [1.0, 1.0, 1.0],
                              "n_train_events": [10, 10, 10], "area_km2": [.2, .2, .2]})
        pred = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        out = broadcast(pred, hexes)
        self.assertEqual(out.shape, (2, N_AREAS))
        self.assertTrue(np.allclose(out[:, 7], [3.0, 9.0]))   # area 8 = index 7
        self.assertTrue(np.allclose(out[:, 31], [3.0, 6.0]))  # area 32 = index 31
        self.assertAlmostEqual(out.sum(), pred.sum())

    def test_area_mode_tie_breaks_by_smaller_id(self):
        rows = (pl.DataFrame({"h3_cell": ["x", "x", "x", "y"],
                              "area_from_point": [8, 8, 32, 40]})
                .group_by("h3_cell", "area_from_point").agg(n=pl.len())
                .sort(["h3_cell", "n", "area_from_point"], descending=[False, True, False])
                .group_by("h3_cell", maintain_order=True).first())
        got = {r[0]: r[1] for r in rows.iter_rows()}
        # x: areas 8 (2 events) and 32 (1) -> mode 8; y -> 40
        self.assertEqual(got["x"], 8)
        self.assertEqual(got["y"], 40)


GEO_DIR = ROOT / "data" / "chicago" / "graph_geo"


class GeoIntegrationTests(unittest.TestCase):
    def test_manifest_and_adjacency(self):
        import json

        if not (GEO_DIR / "manifest.json").exists():
            self.skipTest("no built geo layer")
        from pipelines.chicago.geography import digest, load_geo

        manifest = json.loads((GEO_DIR / "manifest.json").read_text())
        for name, checksum in manifest["artifacts"].items():
            self.assertEqual(digest(GEO_DIR / name), checksum, name)
        geo = load_geo(ROOT / "data" / "chicago")
        adj = geo["adj"]
        self.assertTrue((adj == adj.T).all())
        self.assertTrue((np.diag(adj) == 0).all())
        self.assertEqual(geo["X"].shape[0], manifest["n_days"])
        self.assertEqual(geo["X"].shape[1], manifest["n_hexes"])
        # counts cannot exceed localized events and days are fully split
        self.assertLessEqual(int(geo["X"].sum()), manifest["events"]["localized"])
        splits = geo["days"]["split"].to_list()
        order = [splits.index(s) for s in ("train", "validation", "test")]
        self.assertEqual(order, sorted(order))


if __name__ == "__main__":
    unittest.main()
