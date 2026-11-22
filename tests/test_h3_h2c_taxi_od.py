import unittest

import numpy as np
import torch

from research.chicago.h3_h2c_taxi_od import DUAL_MODES, ODGRU, dual_operators, followups, od_operator, past_flow


class TaxiODTests(unittest.TestCase):
    def test_dual_slots_and_gate(self):
        flow = np.zeros((1, 3, 3), dtype=np.int64)
        flow[0, 0, 1], flow[0, 1, 2] = 2, 6
        ops = dual_operators(flow)
        np.testing.assert_array_equal(ops['dual'][0, :, 1, :], [[1, 0, 0], [0, 0, 1]])
        np.testing.assert_array_equal(ops['inbound'][:, 0], ops['dual'][:, 0])
        np.testing.assert_array_equal(ops['outbound'][:, 1], ops['dual'][:, 1])
        self.assertFalse(ops['inbound'][:, 1].any() or ops['outbound'][:, 0].any() or ops['no_od'].any())
        c = {f'dual-{m}': {'validation': {'ci95': [0.01, 0.02]}} for m in ('inbound', 'outbound')}
        self.assertEqual(followups(c, dual=True), list(DUAL_MODES))
        c['dual-inbound']['validation']['ci95'][0] = 0
        self.assertEqual(followups(c, dual=True), [])

    def test_dual_backward(self):
        model = ODGRU(1, 2, 3, hidden=4, incidence=[0, 0, 1], dual=True)
        op = torch.zeros(2, 2, 77, 77)
        op[:, 0, 1, 0] = op[:, 1, 0, 1] = 1
        x = model(torch.ones(2, 3, 3, 1), torch.ones(3, 2), torch.ones(2, 3),
                  mobility=torch.zeros(2, 77, 4), od=op)
        self.assertEqual(tuple(x.shape), (2, 3))
        self.assertTrue(torch.isfinite(x).all())
        x.mean().backward()

    def test_causal_rolling_and_orientation(self):
        flow = np.zeros((4, 3, 3), dtype=np.int64)
        flow[0, 0, 1], flow[1, 2, 1], flow[2, 1, 0] = 2, 6, 99
        rolling = past_flow(flow, 2)
        self.assertFalse(rolling[0].any())
        np.testing.assert_array_equal(rolling[2], flow[0] + flow[1])
        np.testing.assert_array_equal(rolling[3], flow[1] + flow[2])
        np.testing.assert_array_equal(od_operator(rolling, 'forward')[2, 1], [.25, 0, .75])
        np.testing.assert_array_equal(od_operator(rolling, 'reverse')[2, 0], [0, 1, 0])
        np.testing.assert_array_equal(od_operator(rolling, 'symmetric')[2, 1], [.25, 0, .75])
        self.assertFalse(od_operator(rolling, 'no_od').any())

    def test_model_forward_backward(self):
        model = ODGRU(1, 2, 3, hidden=4, incidence=[0, 0, 1])
        x = model(torch.ones(2, 3, 3, 1), torch.ones(3, 2), torch.ones(2, 3),
                  mobility=torch.zeros(2, 77, 4), od=torch.zeros(2, 77, 77))
        self.assertEqual(tuple(x.shape), (2, 3))
        self.assertTrue(torch.isfinite(x).all())
        x.mean().backward()
