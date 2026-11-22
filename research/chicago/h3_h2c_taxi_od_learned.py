"""Separate tests of learned OD temporal weights and learned district pooling."""
from __future__ import annotations

import argparse
import hashlib
import logging
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .h3_h2c_taxi_od import ODGRU, ODView, od_operator, past_flow, prepare, run, verify

WIDTH = 8
SHUFFLE_SEED = 3087
HALF_LIFE = 7


def window_order(days, length, shuffled=False):
    order = np.arange(days)[:, None] - length + np.arange(length)
    if shuffled:
        rng = np.random.default_rng(SHUFFLE_SEED)
        order = np.take_along_axis(order, rng.permuted(np.broadcast_to(np.arange(length), order.shape), axis=1), 1)
    return order


def decay_flow(daily, length):
    weighted = np.zeros(daily.shape, dtype=np.float32)
    for lag in range(1, length + 1):
        weighted[lag:] += daily[:-lag] * np.float32(2 ** (-(lag - 1) / HALF_LIFE))
    return weighted


def fixed_slots(flow):
    return np.stack([od_operator(flow, m) for m in ('forward', 'reverse')], axis=1)


def row_normalize(w):
    total = w.sum(-1, keepdim=True)
    return w / torch.where(total > 0, total, 1.)


def attention_weights(base, adjustment):
    # No softmax on completely masked rows; these produce exactly zero messages.
    logits = (torch.where(base > 0, base, 1.).log() + adjustment).masked_fill(base == 0, -torch.inf)
    peak = logits.amax(-1, keepdim=True)
    return row_normalize((logits - torch.where(torch.isfinite(peak), peak, 0.)).exp())


class HistoryView(ODView):
    def __init__(self, wd, mobility, daily, *, shuffled):
        self.wd, self.mobility, self.daily = wd, mobility, daily
        self.order = window_order(len(daily), wd.L, shuffled)

    def batch(self, idx):
        ix = self.order[idx]
        if (ix < 0).any():
            raise ValueError('OD history requires a full prior window')
        return {**self.wd.batch(idx), 'mobility': self.mobility[idx], 'od': self.daily[ix]}


class TemporalGRU(ODGRU):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.edge_rnn = nn.GRU(2, WIDTH, batch_first=True)
        self.edge_head = nn.Linear(WIDTH, 1)
        self.n_params = sum(p.numel() for p in self.parameters())

    def messages(self, od, area):
        # [batch, lag, origin, destination, value/mask] -> one sequence per edge.
        b, length, n, _, _ = od.shape
        x = od.permute(0, 2, 3, 1, 4).reshape(-1, length, 2)
        active = x[..., 1].any(-1)
        indices = active.nonzero(as_tuple=True)[0]
        _, h = self.edge_rnn(x.index_select(0, indices))
        value = F.softplus(self.edge_head(h[0]).flatten()) + 1e-6
        w = value.new_zeros(len(x)).index_copy(0, indices, value).reshape(b, n, n)
        slots = torch.stack((row_normalize(w.transpose(1, 2)), row_normalize(w)), dim=1)
        return super().messages(slots, area)


class AttentionGRU(ODGRU):
    def __init__(self, n_dynamic, n_static, n_cal, hidden=32, *, state, **kwargs):
        super().__init__(n_dynamic, n_static, n_cal, hidden, **kwargs)
        self.state = state
        self.origin = nn.Linear(hidden, WIDTH, bias=False)
        self.destination = nn.Linear(hidden, WIDTH, bias=False)
        self.edge = nn.Linear(2, WIDTH)
        self.edge_head = nn.Linear(WIDTH, 1, bias=False)
        nn.init.zeros_(self.edge_head.weight)
        self.n_params = sum(p.numel() for p in self.parameters())

    def messages(self, od, area):
        base, coverage = od.unbind(1)
        z = self.edge(torch.stack((base.log1p(), coverage), -1))
        state = area if self.state else torch.zeros_like(area)
        z = z + self.origin(state).unsqueeze(2) + self.destination(state).unsqueeze(1)
        adjustment = self.edge_head(torch.tanh(z)).squeeze(-1)
        slots = torch.stack((attention_weights(base.transpose(1, 2), adjustment.transpose(1, 2)),
                             attention_weights(base, adjustment)), dim=1)
        return super().messages(slots, area)


class Protocol:
    def __init__(self, name):
        self.name = name
        if name == 'temporal':
            self.modes = ('no_od', 't_flat', 't_decay', 't_gru', 't_shuffle')
            self.primary = tuple(('t_gru', m) for m in ('t_flat', 't_decay', 't_shuffle'))
            self.contrasts = (*self.primary, ('t_gru', 'no_od'), ('t_decay', 't_flat'))
            self.description = ('taxi OD temporal weights', 'Chronological, shuffled and fixed L28 edge weights; district pooling is fixed.')
        elif name == 'attention':
            self.modes = ('no_od', 'a_fixed', 'a_edge', 'a_state')
            self.primary = (('a_state', 'a_fixed'), ('a_state', 'a_edge'), ('a_edge', 'a_fixed'))
            self.contrasts = (*self.primary, ('a_state', 'no_od'), ('a_edge', 'no_od'))
            self.description = ('taxi OD neighborhood attention', 'L28 edge totals are fixed; only the pooling operator changes.')
        else:
            raise ValueError(name)

    def followups(self, contrasts):
        selected = {m for a, b in self.primary if contrasts[f'{a}-{b}']['validation']['ci95'][0] > 0 for m in (a, b)}
        if selected:
            selected.add('no_od')
        return [m for m in self.modes if m in selected]

    def metadata(self, daily, length):
        return {'learned_protocol': self.name, 'primary': [list(p) for p in self.primary], 'edge_width': WIDTH,
                'decay_half_life_days': HALF_LIFE, 'shuffle_seed': SHUFFLE_SEED,
                'daily_od_sha256': hashlib.sha256(np.asarray(daily, dtype='<i8', order='C')).hexdigest(),
                'shuffled_window_sha256': hashlib.sha256(np.asarray(
                    window_order(len(daily), length, True), dtype='<i8', order='C')).hexdigest()}

    def inputs(self, wd, mobility, incidence, rolling, daily):
        fixed = partial(ODGRU, incidence=incidence, dual=True)
        base = fixed_slots(rolling)
        result = {'no_od': (ODView(wd, mobility, np.zeros_like(base)), fixed)}
        if self.name == 'temporal':
            encoded = np.stack((np.log1p(daily).astype(np.float32), daily > 0), -1)
            temporal = partial(TemporalGRU, incidence=incidence, dual=True)
            result.update(t_flat=(ODView(wd, mobility, base), fixed),
                          t_decay=(ODView(wd, mobility, fixed_slots(decay_flow(daily, wd.L))), fixed),
                          t_gru=(HistoryView(wd, mobility, encoded, shuffled=False), temporal),
                          t_shuffle=(HistoryView(wd, mobility, encoded, shuffled=True), temporal))
        else:
            edge = np.stack((rolling, past_flow(daily > 0, wd.L) / wd.L), 1).astype(np.float32)
            result['a_fixed'] = ODView(wd, mobility, base), fixed
            for mode in ('a_edge', 'a_state'):
                result[mode] = ODView(wd, mobility, edge), partial(AttentionGRU, incidence=incidence,
                                                                 dual=True, state=mode == 'a_state')
        return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('experiment', choices=('temporal', 'attention'))
    p.add_argument('--out', type=Path, default=Path('data/chicago'))
    p.add_argument('--verify', type=Path)
    p.add_argument('--check-inputs', action='store_true')
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    protocol = Protocol(args.experiment)
    if args.check_inputs:
        wd, _, hexes, _, _, _, _, pins, rolling, _, daily = prepare(args.out.resolve(), include_daily=True)
        print('PINNED_LEARNED_OD_OK', protocol.metadata(daily, wd.L), len(hexes), 'hexes;',
              'rolling shape:', rolling.shape, 'inputs:', pins, flush=True)
    elif args.verify:
        verify(args.out.resolve(), args.verify, dual=True, protocol=protocol)
    else:
        run(args.out.resolve(), dual=True, protocol=protocol)
