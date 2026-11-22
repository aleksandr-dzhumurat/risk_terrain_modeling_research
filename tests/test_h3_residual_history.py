import unittest

import numpy as np
import torch

from research.chicago.h3_event_attention import EventResidual
from research.chicago.h3_residual_history import FULL, MAE_LIMIT, MODES, LagResidual, gate, weekly_tokens


class ResidualHistoryTests(unittest.TestCase):
    def test_weekly_packing_keeps_past_order_and_recent_days(self):
        x = np.arange(112, dtype=np.float32).reshape(1, 112, 1, 1)
        packed = weekly_tokens(x)
        self.assertEqual(packed.dtype, np.float32)
        np.testing.assert_array_equal(packed[0, :12, 0, 0], np.arange(3, 84, 7))
        np.testing.assert_array_equal(packed[:, 12:], x[:, 84:])
        with self.assertRaises(ValueError):
            weekly_tokens(x[:, :-1])

    def test_l28_has_identical_initial_state_and_lengths(self):
        torch.manual_seed(0)
        control = EventResidual(2, 2, 1, hidden=4, incidence=[0, 1], mode='lag')
        torch.manual_seed(0)
        model = LagResidual(2, 2, 1, hidden=4, incidence=[0, 1], tokens=28)
        self.assertEqual(control.state_dict().keys(), model.state_dict().keys())
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, control.state_dict()[key], atol=0, rtol=0)
        for _, tokens in MODES.values():
            model = LagResidual(2, 2, 1, hidden=4, incidence=[0, 1], tokens=tokens)
            weights = model.day_weights(torch.zeros(2, tokens, 4))
            torch.testing.assert_close(weights, torch.full((2, tokens), 1/tokens))

    def test_gate_vs_l28_and_mae_vs_ewm(self):
        metrics = {m: {'validation': {'mae': .3}} for m in (FULL, *MODES)}
        contrasts = {f'{m}-l28': {'validation': {'ci95': [0., .1]}, 'test': {'ci95': [.1, .2]}}
                     for m in tuple(MODES)[1:]}
        self.assertEqual(gate(metrics, contrasts), [])
        contrasts['l56-l28']['validation']['ci95'][0] = .01
        self.assertEqual(gate(metrics, contrasts), ['l56'])
        metrics['l56']['validation']['mae'] += MAE_LIMIT + .0001
        self.assertEqual(gate(metrics, contrasts), [])
