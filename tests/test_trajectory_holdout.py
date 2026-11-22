import unittest

import polars as pl

from pipelines.trajectories.holdout import DAY, assign


class TrajectoryHoldoutTests(unittest.TestCase):
    def test_utc_cutoffs_and_boundary_crossings(self):
        trips = pl.DataFrame({
            "trajectory_id": [str(i) for i in range(10)] + ["cross-first", "cross-second"],
            "start": [i * DAY for i in range(10)] + [6 * DAY - 1, 8 * DAY - 1],
            "end": [i * DAY + 1 for i in range(10)] + [6 * DAY, 8 * DAY],
        })
        parts, cutoffs = assign(trips)
        self.assertEqual(cutoffs, [6 * DAY, 8 * DAY])
        self.assertEqual({k: v.height for k, v in parts.items()},
                         {"train": 6, "calibration": 2, "test": 2, "excluded_boundary": 2})
        self.assertEqual(parts["excluded_boundary"]["trajectory_id"].to_list(), ["cross-first", "cross-second"])
        with self.assertRaisesRegex(ValueError, "unique"):
            assign(pl.concat([trips, trips.head(1)]))
