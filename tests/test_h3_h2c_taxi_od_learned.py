import unittest

import numpy as np
import torch

from research.chicago.h3_h2c_taxi_od import N_AREAS
from research.chicago.h3_h2c_taxi_od_learned import (
    AttentionGRU, Protocol, TemporalGRU, decay_flow, fixed_slots, window_order,
)


class LearnedTaxiODTests(unittest.TestCase):
    def test_window_and_mask(self):
        class Base:
            L = 4

            def batch(self, idx):
                return {'idx': idx}

        daily = np.zeros((12, 3, 3), dtype=np.int64)
        daily[[2, 4, 5, 6], 0, 1] = [1, 3, 5, 19]
        for shuffle in (False, True):
            order = window_order(len(daily), Base.L, shuffle)
            np.testing.assert_array_equal(np.sort(order[6]), [2, 3, 4, 5])
            np.testing.assert_array_equal(order, window_order(len(daily), Base.L, shuffle))
            if not shuffle:
                np.testing.assert_array_equal(order[6], [2, 3, 4, 5])
            views = Protocol('temporal').inputs(Base(), np.zeros((12, 3, 4)), [0, 1], np.zeros_like(daily), daily)
            view, _ = views['t_shuffle' if shuffle else 't_gru']
            batch = view.batch(np.array([6]))['od'][0, :, 0, 1]
            self.assertEqual(batch.dtype, np.float32)
            np.testing.assert_allclose(batch[:, 0], np.log1p(daily[order[6], 0, 1]))
            np.testing.assert_array_equal(batch[:, 1], daily[order[6], 0, 1] > 0)
            with self.assertRaises(ValueError):
                view.batch(np.array([3]))
        self.assertFalse(np.array_equal(window_order(12, 4, True), window_order(12, 4)))

    def test_decay_is_causal_and_has_seven_day_half_life(self):
        flow = np.zeros((14, 2, 2), dtype=np.int64)
        flow[1, 0, 1] = flow[8, 1, 0] = 10
        decay = decay_flow(flow, 8)
        self.assertFalse(decay[1].any())
        self.assertEqual(decay[2, 0, 1], 10)
        self.assertFalse(decay[8, 1, 0])
        self.assertEqual(decay[9, 0, 1], 5)
        self.assertEqual(decay[9, 1, 0], 10)
        self.assertFalse(decay[10, 0, 1])

    def test_temporal_forward_backward(self):
        model = TemporalGRU(1, 2, 3, hidden=4, incidence=[0, 1, 2], dual=True)
        x = torch.zeros(2, 4, N_AREAS, N_AREAS, 2)
        x[0, 1, 0, 1] = torch.tensor([1., 1.])
        x[0, 2, 2, 1] = torch.tensor([2., 1.])
        for od in (x, torch.zeros_like(x)):
            y = model(torch.randn(2, 4, 3, 1), torch.ones(3, 2), torch.ones(2, 3),
                      mobility=torch.zeros(2, N_AREAS, 4), od=od)
            self.assertEqual(y.shape, (2, 3))
            self.assertTrue(torch.isfinite(y).all())
            y.mean().backward()
            self.assertTrue(torch.isfinite(model.edge_rnn.weight_ih_l0.grad).all())

    def test_attention_fixed_equivalence_and_backward(self):
        base = torch.zeros(2, N_AREAS, N_AREAS)
        base[0, 0, 1], base[0, 0, 2], base[0, 2, 1] = 5, 17, 2
        od = torch.stack((base, (base > 0).float() / 4), dim=1)
        area = torch.randn(2, N_AREAS, 4)
        for state in (False, True):
            model = AttentionGRU(1, 2, 3, hidden=4, incidence=[0, 1, 2], dual=True, state=state)
            for msg, op in zip(model.messages(od, area), torch.from_numpy(fixed_slots(base.numpy())).unbind(1)):
                torch.testing.assert_close(msg, torch.bmm(op, area)[:, :3])
            y = model(torch.randn(2, 4, 3, 1), torch.ones(3, 2), torch.ones(2, 3),
                      mobility=torch.zeros(2, N_AREAS, 4), od=od)
            self.assertEqual(y.shape, (2, 3))
            self.assertTrue(torch.isfinite(y).all())
            y.mean().backward()
            self.assertTrue(torch.isfinite(model.edge_head.weight.grad).all())

    def test_followup_keeps_passed_pair_and_control(self):
        p = Protocol('temporal')
        c = {f'{a}-{b}': {'validation': {'ci95': [0., .01]}} for a, b in p.primary}
        self.assertEqual(p.followups(c), [])
        c['t_gru-t_decay']['validation']['ci95'][0] = .001
        self.assertEqual(p.followups(c), ['no_od', 't_decay', 't_gru'])
