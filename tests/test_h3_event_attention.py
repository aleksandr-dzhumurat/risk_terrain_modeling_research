import unittest

import numpy as np
import torch

from research.chicago.common import N_AREAS
from research.chicago.h3_event_attention import FULL, MAE_LIMIT, MODES, PAIRS, SHRINK, EventResidual, passed, shrink


class EventAttentionTests(unittest.TestCase):
    def model(self, mode):
        return EventResidual(2, 2, 1, hidden=4, incidence=[0, 1], mode=mode)

    def test_all_modes_start_at_same_anchor_and_backpropagate(self):
        base = torch.tensor([[0., 2.]])
        for mode in MODES:
            model = self.model(mode)
            pred = model(torch.randn(1, 28, 2, 2), torch.ones(2, 2), torch.ones(1, 1),
                         mobility=torch.zeros(1, N_AREAS, 4), od=torch.zeros(1, 2, N_AREAS, N_AREAS), base=base)
            torch.testing.assert_close(pred, base.clamp_min(1e-6), atol=0, rtol=0)
            pred.mean().backward()
            self.assertGreater(model.head[-1].bias.grad.item(), 0)

    def test_positional_weights_shared_and_content_weights_local(self):
        states = torch.zeros(2, 28, 4)
        states[1, -1] = 2
        lag, dynamic = self.model('lag'), self.model('attention')
        torch.testing.assert_close(lag.day_weights(states), dynamic.day_weights(states))
        with torch.no_grad():
            dynamic.content[0].weight.fill_(1)
            dynamic.content[0].bias.zero_()
            dynamic.content[-1].weight.fill_(1)
        weights = dynamic.day_weights(states)
        torch.testing.assert_close(weights.sum(-1), torch.ones(2))
        self.assertGreater(weights[1, -1], weights[0, -1])
        self.assertTrue(torch.equal(*lag.day_weights(states)))

    def test_shrink_and_gate(self):
        base = np.array([1., 4.])
        pred = np.array([4., 1.], dtype=np.float32)
        np.testing.assert_array_equal(shrink(pred, base), [2., 2.])
        quality = {name: {'validation': {'mae': .3}} for name in (FULL, *MODES, SHRINK)}
        contrasts = {f'{a}-{b}': {'validation': {'ci95': [0., .1]}, 'test': {'ci95': [.1, .2]}}
                     for a, b in PAIRS}
        key = f'attention-{FULL}'
        contrasts[key]['validation']['ci95'][0] = .001
        self.assertEqual(passed(quality, contrasts), [key])
        quality['attention']['validation']['mae'] += MAE_LIMIT + .0001
        self.assertEqual(passed(quality, contrasts), [])
