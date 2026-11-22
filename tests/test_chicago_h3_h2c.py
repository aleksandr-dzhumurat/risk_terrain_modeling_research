from argparse import Namespace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from research.chicago.datasets.windows import WindowData
from research.chicago.h3_h2c import AreaGRU, MODES, MobilityView, district_mean, mobility_features, paired_blocks
from research.chicago.h3_spatial import gru_fit


class H2cTests(unittest.TestCase):
    def test_mobility_is_strictly_prior_and_train_normalized(self):
        x = np.arange(1., 1. + 8 * 2 * 2).reshape(8, 2, 2)
        mask = np.ones_like(x, dtype=bool)
        mask[:2, 1, 0] = False
        mask[1, 0, 1] = False
        train = np.array([2, 3])
        original, stats = mobility_features(x, mask, train, 2)
        changed = x.copy()
        changed[4:] *= 100
        changed[~mask] = 10000
        new, new_stats = mobility_features(changed, mask, train, 2)
        self.assertEqual(stats, new_stats)
        np.testing.assert_array_equal(original[:5], new[:5])
        self.assertFalse(np.array_equal(original[5:], new[5:]))
        np.testing.assert_array_equal(original[2, 1, [0, 2]], [0, 0])
        self.assertEqual(original[2, 0, 3], .5)

    def test_matched_modes_and_no_cross_district_messages(self):
        incidence = np.array([0, 0, 1])
        d = torch.randn(1, 4, 3, 2)
        other = d.clone()
        other[:, :, 1] += 5
        static, cal, mobility = torch.randn(3, 2), torch.randn(1, 2), torch.randn(1, 3, 4)
        models, inputs = {}, {}
        for mode, (exchange, enabled) in MODES.items():
            torch.manual_seed(0)
            models[mode] = AreaGRU(2, 2, 2, incidence=incidence, exchange=exchange, n_areas=3)
            inputs[mode] = mobility if enabled else torch.zeros_like(mobility)
        for a, b in (("c0", "c1"), ("c2", "c5")):
            torch.testing.assert_close(inputs[a], inputs[b])
        self.assertEqual(len({m.n_params for m in models.values()}), 1)
        for mode, m in models.items():
            p = m(d, static, cal, mobility=inputs[mode])
            q = m(other, static, cal, mobility=inputs[mode])
            torch.testing.assert_close(p[:, 2], q[:, 2])
            if MODES[mode][0]:
                self.assertFalse(torch.allclose(p[:, 0], q[:, 0]))
            else:
                torch.testing.assert_close(p[:, 0], q[:, 0])
        pooled = district_mean(torch.tensor([[[1.], [3.], [8.]]]), torch.tensor(incidence), torch.tensor([2, 1, 0]))
        torch.testing.assert_close(pooled, torch.tensor([[[2.], [8.], [0.]]]))

    def test_tiny_training_and_paired_identity(self):
        x = np.arange(18, dtype=np.float32).reshape(6, 3) % 3 + 1
        wd = WindowData(x[..., None], None, np.ones((3, 1)), np.zeros((6, 1)), x,
                        ["train"] * 4 + ["validation", "test"], window=2, area_km2=np.ones(3))
        rides = np.ones((6, 3, 4), dtype=np.float32)
        disabled, enabled = MobilityView(wd, rides, False), MobilityView(wd, rides, True)
        np.testing.assert_array_equal(disabled.batch(np.array([2]))["mobility"], 0)
        np.testing.assert_array_equal(enabled.batch(np.array([2]))["mobility"], 1)
        builder = partial(AreaGRU, incidence=np.array([0, 0, 1]), exchange=True, n_areas=3)
        with TemporaryDirectory() as temp:
            va, te = gru_fit(enabled, torch.device("cpu"), Namespace(hidden=4, epochs=1, patience=1, batch_days=2),
                             "tiny", None, Path(temp), builder=builder, batch_features=("mobility",))
        self.assertEqual(va.shape, te.shape)
        self.assertTrue((va > 0).all())
        self.assertEqual(paired_blocks(va, va, x[4:5], wd.area_km2, resamples=10), {"delta": 0., "ci95": [0., 0.]})
