import unittest

import numpy as np
import torch

from research.chicago.common import N_AREAS
from research.chicago.h3_history_capacity import (
    FULL, HISTORY, LONG, RESIDUAL, WIDTH, ResidualGRU, View, bounded_ewm, followups, matched_windows,
)
from research.chicago.h3_spatial import history_features


class HistoryCapacityTests(unittest.TestCase):
    def test_equal_targets_and_strict_windows(self):
        raw = np.arange(2 * (LONG + 6), dtype=np.float32).reshape(-1, 2)
        split = ['train'] * (LONG + 4) + ['validation', 'test']
        views = matched_windows(raw, np.ones((2, 2)), np.zeros((len(raw), 1)), split, np.ones(2))
        short, long = views[28], views[LONG]
        np.testing.assert_array_equal(short.target_days('train'), np.arange(LONG, LONG + 4))
        for s in ('train', 'validation', 'test'):
            np.testing.assert_array_equal(short.target_days(s), long.target_days(s))
        self.assertIs(short.dyn, long.dyn)
        for length, wd in views.items():
            np.testing.assert_array_equal(wd.batch(np.array([LONG]))['dyn'][0], wd.dyn[LONG-length:LONG])

    def test_bounded_ewm_matches_h3_baseline_and_is_causal(self):
        raw = np.random.default_rng(42).poisson(3, (LONG + 9, 2)).astype(np.float32)
        np.testing.assert_array_equal(bounded_ewm(raw, 28)[28:], history_features(raw)['ewm30'])
        y = bounded_ewm(raw, LONG)
        changed = raw.copy()
        changed[LONG:] = 10_000
        np.testing.assert_array_equal(y[LONG], bounded_ewm(changed, LONG)[LONG])
        self.assertTrue(np.isnan(y[:LONG]).all())

    def test_residual_starts_as_ewm_and_can_update(self):
        model = ResidualGRU(2, 2, 1, hidden=4, incidence=[0, 1], dual=True)
        base = torch.tensor([[0., 2.]])
        x = model(torch.ones(1, 3, 2, 2), torch.ones(2, 2), torch.ones(1, 1),
                  mobility=torch.zeros(1, N_AREAS, 4), od=torch.zeros(1, 2, N_AREAS, N_AREAS), base=base)
        torch.testing.assert_close(x, base.clamp_min(1e-6), atol=0, rtol=0)
        x.sum().backward()
        self.assertGreater(model.head[-1].bias.grad.item(), 0)

    def test_gate_uses_validation_only(self):
        c = {'-'.join(pair): {'validation': {'ci95': [0., .1]}, 'test': {'ci95': [.01, .1]}}
             for pair in (*WIDTH, *HISTORY, (RESIDUAL, FULL))}
        self.assertEqual(followups(c), [])
        c['l112_h64-l112_h32']['validation']['ci95'][0] = .01
        self.assertEqual(followups(c), ['l28_h32', 'l112_h32', 'l112_h64'])
        c[f'{RESIDUAL}-{FULL}']['validation']['ci95'][0] = .01
        self.assertIn(RESIDUAL, followups(c))
