"""Directional district taxi OD with train-fixed H3 incidence and causal L28 weights."""
from __future__ import annotations

import argparse
from functools import partial
import json
import logging
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

from .prediction_io import save_hex_predictions
from .common import N_AREAS, digest, run_id, write_json
from .datasets.windows import ewm_past
from .h3_h2c import AreaGRU, CONFIG, FEATURES, SPLITS, district_mean, paired_blocks, score
from .h3_h2c_taxi import prepare as prepare_taxi, VERSION
from .h3_spatial import gru_fit, history_features
from .models.gru import make_head

TRACK = 'geo_h3_h2c_taxi_od'
MODES = ('no_od', 'forward', 'symmetric', 'reverse')
CONTRASTS = tuple(('forward', m) for m in MODES if m != 'forward')
DUAL_MODES = ('no_od', 'inbound', 'outbound', 'dual')
DUAL_CONTRASTS = (('dual', 'inbound'), ('dual', 'outbound'), ('dual', 'no_od'),
                  ('inbound', 'no_od'), ('outbound', 'no_od'))


def past_flow(flow, width):
    """Flow[t,o,d] -> sum of strictly prior published counts in [t-width,t)."""
    cumulative = np.empty_like(flow, dtype=np.int64)
    cumulative[0] = 0
    np.cumsum(flow[:-1], axis=0, dtype=np.int64, out=cumulative[1:])
    rolling = cumulative.copy()
    rolling[width:] -= cumulative[:-width]
    return rolling


def od_operator(flow, mode):
    """Output [day, receiver, sender] with incoming weights summing to 1 or 0."""
    if mode == 'no_od':
        return np.zeros_like(flow, dtype=np.float32)
    if mode == 'forward':
        msg = flow.swapaxes(-1, -2)
    elif mode == 'reverse':
        msg = flow
    elif mode == 'symmetric':
        # Summation is equivalent to averaging after receiver normalization.
        msg = flow + flow.swapaxes(-1, -2)
    else:
        raise ValueError(f'unknown OD control: {mode}')
    total = msg.sum(-1, keepdims=True)
    return np.divide(msg, np.where(total > 0, total, 1), dtype=np.float32)


def prepare(out, *, include_daily=False):
    wd, days, hexes, raw, incidence, _, _, mobility, stats, pins = prepare_taxi(out)
    file = out / 'versions/silver' / VERSION / 'data/od_area_day.parquet'
    pins[str(file.relative_to(out))] = digest(file)
    od = (pl.scan_parquet(file).filter(pl.col('source') == 'taxi').collect()
          .join(days.select('day', 'day_index'), on='day', how='left'))
    if (any(od.null_count().row(0)) or not (od['trips'] > 0).all()
            or not all(od[c].is_between(1, N_AREAS).all() for c in ('origin', 'destination'))
            or od.select('day', 'origin', 'destination').n_unique() != len(od)
            or od['day_index'].n_unique() != len(days)):
        raise ValueError('invalid or incomplete taxi OD calendar or keys')
    flow = np.zeros((len(days), N_AREAS, N_AREAS), np.int64)
    flow[od['day_index'].to_numpy(), od['origin'].to_numpy() - 1, od['destination'].to_numpy() - 1] = od['trips'].to_numpy()
    observed = flow > 0  # Published rows only; absence contributes no weight, not an observed zero.
    active = np.bincount(incidence, minlength=N_AREAS) > 0
    usable = active[:, None] & active[None, :] & ~np.eye(N_AREAS, dtype=bool)
    daily = flow * usable
    rolling = past_flow(daily, wd.L)
    audit = days.with_columns(pl.Series('published_pairs', observed.sum((1, 2))),
                              pl.Series('usable_published_pairs', (observed & usable).sum((1, 2))),
                              pl.Series('usable_prior_pairs', (rolling > 0).sum((1, 2))),
                              pl.Series('usable_prior_trips', rolling.sum((1, 2))))
    result = (wd, days, hexes, raw, incidence, mobility, stats, pins, rolling, audit)
    return (*result, daily) if include_daily else result


class ODView:
    def __init__(self, wd, mobility, operator):
        self.wd, self.mobility, self.operator = wd, mobility, operator

    def __getattr__(self, name):
        return getattr(self.wd, name)

    def batch(self, idx):
        return {**self.wd.batch(idx), 'mobility': self.mobility[idx], 'od': self.operator[idx]}


def dual_operators(rolling):
    zero, inbound, outbound = (od_operator(rolling, m) for m in ('no_od', 'forward', 'reverse'))
    return {mode: np.stack(pair, axis=1) for mode, pair in zip(DUAL_MODES,
            ((zero, zero), (inbound, zero), (zero, outbound), (inbound, outbound)))}


class ODGRU(AreaGRU):
    def __init__(self, n_dynamic, n_static, n_cal, hidden=32, *, incidence, dual=False):
        super().__init__(n_dynamic, n_static, n_cal, hidden, incidence=incidence, exchange=True)
        self.dual = dual
        self.head = make_head(hidden, n_static + (3 if dual else 2) * hidden + len(FEATURES), n_cal)
        self.n_params = sum(p.numel() for p in self.parameters())

    def messages(self, od, area):
        slots = od.unbind(1) if self.dual else (od,)
        return [torch.bmm(op, area).index_select(1, self.incidence) for op in slots]

    def forward(self, dyn, static, cal, graphs=None, *, mobility, od):
        b, l, n, f = dyn.shape
        _, h = self.rnn(dyn.transpose(1, 2).reshape(b * n, l, f))
        own = h[-1].reshape(b, n, -1)
        area = district_mean(own, self.incidence, self.counts)
        ctx = area.index_select(1, self.incidence)
        messages = self.messages(od, area)
        m = mobility.index_select(1, self.incidence)
        z = torch.cat((own, ctx, *messages, m, static.expand(b, -1, -1), cal[:, None].expand(-1, n, -1)), -1)
        return F.softplus(self.head(z).squeeze(-1)).add(1e-6)


def followups(contrasts, dual=False):
    if dual:
        return list(DUAL_MODES) if all(contrasts[f'dual-{m}']['validation']['ci95'][0] > 0
                                      for m in ('inbound', 'outbound')) else []
    # Direction claim requires improving on both no OD and undirected OD on validation.
    return list(MODES) if all(contrasts[f'forward-{m}']['validation']['ci95'][0] > 0
                              for m in ('no_od', 'symmetric')) else []


def report(folder, metrics, dual=False, protocol=None):
    title = 'taxi OD with separate inbound and outbound channels' if dual else 'taxi OD direction'
    controls = ('All arms use the same two-slot head; disabled slots are zeroed.' if dual else
                'Symmetric and reversed controls are not degree/strength-matched topology rewires.')
    weights = 'OD weights sum published off-diagonal counts over [t−28,t), normalized separately for each channel.'
    if protocol:
        title, weights = protocol.description
    lines = [f'# Chicago H3 — {title}', '',
             '2,848 hexes; train 2023 / validation 2024 / exploratory test 2025.',
             'Taxi pickup/dropoff marginals and H3↔district incidence in every arm; publication lag unknown.',
             weights,
             controls, '',
             '| Seed | Model | Val PAI@5% | Test PAI@5% | Val hit@5% | Test hit@5% | Val MAE | Test MAE |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for seed, arms in [('baseline', metrics['baselines']), *metrics['arms'].items()]:
        for mode, values in arms.items():
            v, t = (values[s] for s in SPLITS)
            lines.append(f"| {seed} | {mode} | {v['pai@5%']:.3f} | {t['pai@5%']:.3f} | "
                         f"{v['hit@5%']:.4f} | {t['hit@5%']:.4f} | {v['mae']:.3f} | {t['mae']:.3f} |")
    lines += ['', '| Seed | Contrast | Val ΔPAI [95% CI] | Test ΔPAI [95% CI] |', '|---|---|---|---|']
    for seed, contrasts in metrics['contrasts'].items():
        for name, values in contrasts.items():
            cells = [f"{v['delta']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for v in (values[s] for s in SPLITS)]
            lines.append(f'| {seed} | {name} | {cells[0]} | {cells[1]} |')
    gate = 'passed' if metrics['followup_arms'] else 'did not pass'
    lines += ['', f'Validation gate for seeds 1–2: {gate}. Intervals use paired 7-day blocks.']
    if metrics['followup_arms']:
        lines.append('Follow-up arms: ' + ', '.join(metrics['followup_arms']) + '.')
    (folder/'report.md').write_text('\n'.join(lines) + '\n')


def run(out, dual=False, protocol=None):
    if not torch.cuda.is_available():
        raise RuntimeError('H2c taxi OD requires CUDA')
    torch.set_num_threads(4)
    prepared = prepare(out, include_daily=protocol is not None)
    wd, days, hexes, raw, incidence, mobility, stats, pins, rolling, audit = prepared[:10]
    all_modes, comparisons = (DUAL_MODES, DUAL_CONTRASTS) if dual else (MODES, CONTRASTS)
    suffix = '_dual' if dual else ''
    if protocol:
        all_modes, comparisons, suffix = protocol.modes, protocol.contrasts, '_' + protocol.name
    folder = out / 'results' / (TRACK + suffix) / run_id()
    folder.mkdir(parents=True)
    print(f'run directory: {folder}', flush=True)
    audit.write_csv(folder/'daily_coverage.csv')
    np.savez_compressed(folder/'od_input.npz', incidence=incidence, rolling=rolling)
    sources = (Path(__file__), *(Path(__file__).with_name(n) for n in ('h3_h2c.py', 'h3_h2c_taxi.py', 'h3_spatial.py')))
    details = {}
    if protocol:
        sources = (*sources, Path(__file__).with_name('h3_h2c_taxi_od_learned.py'))
        details = protocol.metadata(prepared[10], wd.L)
    write_json(folder/'manifest.json', {'inputs': pins, 'code': {p.name: digest(p) for p in sources},
        'modes': all_modes, 'normalization': stats, 'config': CONFIG, 'window': wd.L, 'device': torch.cuda.get_device_name(),
        'dual_channels': dual, 'contrasts': comparisons,
        'od': 'L28, receiver-normalized published between represented districts, diagonal excluded',
        'bootstrap': {'block_days': 7, 'resamples': 10000, 'seed': 0}, **details})
    idx = {s: wd.target_days(s) for s in SPLITS}
    y = {s: wd.targets(idx[s]) for s in SPLITS}
    baselines = [('ewm30_l28', history_features(raw)['ewm30'], wd.L), ('ewm30_full', ewm_past(raw, 30), 0)]
    metrics = {'baselines': {name: {s: score(p[idx[s]-offset], y[s], wd.area_km2) for s in SPLITS}
                            for name, p, offset in baselines}, 'arms': {}, 'contrasts': {}, 'followup_arms': []}
    builder = partial(ODGRU, incidence=incidence, dual=dual)
    if protocol:
        arm_inputs = protocol.inputs(wd, mobility, incidence, rolling, prepared[10])
    else:
        operators = dual_operators(rolling) if dual else {mode: od_operator(rolling, mode) for mode in all_modes}
        arm_inputs = {m: (ODView(wd, mobility, op), builder) for m, op in operators.items()}
    for seed in (0, 1, 2):
        modes = all_modes if seed == 0 else metrics['followup_arms']
        if not modes:
            break
        arms = metrics['arms'][str(seed)] = {}
        preds = {}
        for mode in modes:
            arm = f'{mode}_seed{seed}'
            path = folder / arm
            path.mkdir()
            print(f'ARM_START {arm}', flush=True)
            view, arm_builder = arm_inputs[mode]
            p = gru_fit(view, torch.device('cuda'), argparse.Namespace(**CONFIG),
                         arm, None, path, builder=arm_builder, seed=seed, batch_features=('mobility', 'od'))
            preds[mode] = dict(zip(SPLITS, p))
            arms[mode] = {}
            for s, x in preds[mode].items():
                if x.shape != y[s].shape or not np.isfinite(x).all() or (x < 0).any():
                    raise ValueError(f'invalid predictions: {arm}/{s}')
                save_hex_predictions(path/f'{s}.parquet', days, hexes, idx[s], y[s], x)
                arms[mode][s] = score(x, y[s], wd.area_km2)
            write_json(path/'metrics.json', arms[mode])
            print(f'ARM_DONE {arm}', flush=True)
        contrasts = metrics['contrasts'][str(seed)] = {
            f'{a}-{b}': {s: paired_blocks(preds[a][s], preds[b][s], y[s], wd.area_km2) for s in SPLITS}
            for a, b in comparisons if a in preds and b in preds}
        if seed == 0:
            metrics['followup_arms'] = protocol.followups(contrasts) if protocol else followups(contrasts, dual)
            print(f"VALIDATION_GATE {'passed' if metrics['followup_arms'] else 'none'}", flush=True)
        write_json(folder/'metrics.json', metrics)
        report(folder, metrics, dual, protocol)
        print(f'SEED_DONE {seed}', flush=True)


def verify(out, folder, dual=False, protocol=None):
    prepared = prepare(out, include_daily=protocol is not None)
    wd, days, hexes, _, incidence, _, stats, pins, rolling, audit = prepared[:10]
    m = json.loads((folder/'manifest.json').read_text())
    all_modes, comparisons = (DUAL_MODES, DUAL_CONTRASTS) if dual else (MODES, CONTRASTS)
    if protocol:
        all_modes, comparisons = protocol.modes, protocol.contrasts
        for k, v in protocol.metadata(prepared[10], wd.L).items():
            assert m[k] == v
        assert m['contrasts'] == [list(pair) for pair in comparisons]
        sources = ('h3_h2c_taxi_od.py', 'h3_h2c_taxi_od_learned.py', 'h3_h2c.py', 'h3_h2c_taxi.py', 'h3_spatial.py')
        assert m['code'] == {n: digest(Path(__file__).with_name(n)) for n in sources}
    else:
        assert not m.get('learned_protocol')
    assert m.get('dual_channels', False) == dual
    assert (m['inputs'], m['modes'], m['config'], m['window'], m['normalization']) == (pins, list(all_modes), CONFIG, wd.L, stats)
    with np.load(folder/'od_input.npz', allow_pickle=False) as f:
        np.testing.assert_array_equal(f['incidence'], incidence)
        np.testing.assert_array_equal(f['rolling'], rolling)
    assert pl.read_csv(folder/'daily_coverage.csv', schema_overrides=audit.schema).equals(audit)
    metrics = json.loads((folder/'metrics.json').read_text())
    gate = protocol.followups(metrics['contrasts']['0']) if protocol else followups(metrics['contrasts']['0'], dual)
    seeds = ['0', '1', '2'] if gate else ['0']
    assert metrics['followup_arms'] == gate and sorted(metrics['arms']) == seeds
    for seed in seeds:
        modes = all_modes if seed == '0' else gate
        assert set(metrics['arms'][seed]) == set(modes)
        for s in SPLITS:
            idx = wd.target_days(s)
            y = wd.targets(idx)
            preds = {}
            for mode in modes:
                p = pl.read_parquet(folder / f'{mode}_seed{seed}' / f'{s}.parquet').sort('day_index', 'hex_index')
                np.testing.assert_array_equal(p['day_index'], np.repeat(idx, len(hexes)))
                np.testing.assert_array_equal(p['day'], np.repeat(days['day'].to_numpy()[idx], len(hexes)))
                np.testing.assert_array_equal(p['h3_cell'], np.tile(hexes['h3_cell'].to_numpy(), len(idx)))
                np.testing.assert_array_equal(p['y'], y.ravel())
                x = preds[mode] = p['pred'].to_numpy().reshape(y.shape)
                assert np.isfinite(x).all() and (x >= 0).all()
                assert score(x, y, wd.area_km2) == metrics['arms'][seed][mode][s]
            for a, b in comparisons:
                if a not in preds or b not in preds:
                    continue
                q = paired_blocks(preds[a], preds[b], y, wd.area_km2)
                saved = metrics['contrasts'][seed][f'{a}-{b}'][s]
                np.testing.assert_allclose([q['delta'], *q['ci95']], [saved['delta'], *saved['ci95']], atol=1e-12)
    print(f'Verified causal OD inputs, matched predictions and contrasts for {len(all_modes)+2*len(gate)} arms.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('data/chicago'))
    p.add_argument('--dual', action='store_true')
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--check-inputs', action='store_true')
    mode.add_argument('--verify', type=Path)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    out = args.out.resolve()
    if args.check_inputs:
        _, days, hexes, _, _, _, _, pins, rolling, audit = prepare(out)
        print(f'PINNED_TAXI_OD_OK {len(days)} days, {len(hexes)} hexes; '
              f'last prior window: {(rolling[-1] > 0).sum()} directed pairs; {pins}')
    elif args.verify:
        verify(out, args.verify, args.dual)
    else:
        run(out, args.dual)
