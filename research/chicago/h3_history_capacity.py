"""Matched Chicago H3 history × GRU width screen with a conditional EWM residual."""
from __future__ import annotations

import argparse
from copy import copy
from functools import partial
import json
import logging
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .prediction_io import save_hex_predictions
from .common import N_AREAS, digest, run_id, write_json
from .datasets.windows import WindowData, ewm_past
from .h3_h2c import CONFIG, SPLITS, district_mean, mobility_features, paired_blocks, score
from .h3_h2c_taxi import prepare as prepare_taxi
from .h3_h2c_taxi_od import ODGRU
from .h3_spatial import gru_fit

TRACK = 'geo_h3_history_capacity'
LONG = 112
MATRIX = {'l28_h32': (28, 32), 'l112_h32': (LONG, 32), 'l28_h64': (28, 64), 'l112_h64': (LONG, 64)}
WIDTH = (('l28_h64', 'l28_h32'), ('l112_h64', 'l112_h32'))
HISTORY = (('l112_h32', 'l28_h32'), ('l112_h64', 'l28_h64'))
RESIDUAL = 'ewm_residual'
FULL = 'ewm30_full'
PAIRS = (*WIDTH, *HISTORY, (RESIDUAL, 'l112_h32'), (RESIDUAL, FULL))


def bounded_ewm(raw, length):
    """Strictly past, normalized exponential weights; row t corresponds to target t."""
    result = np.full(raw.shape, np.nan, dtype=np.float32)
    weights = np.exp2(-np.arange(length - 1, -1, -1) / 30)
    windows = np.lib.stride_tricks.sliding_window_view(raw, length, axis=0)[:-1]
    result[length:] = np.einsum('dha,a->dh', windows, weights / weights.sum())
    return result


def matched_windows(raw, static, cal, split, area):
    long = WindowData(raw[..., None], None, static, cal, raw, split, window=LONG, area_km2=area)
    short = copy(long)
    short.L = 28  # Same warmup, target days and train-only scaling as the long view.
    return {28: short, LONG: long}


class View:
    def __init__(self, wd, mobility, base=None):
        self.wd, self.mobility, self.base = wd, mobility, base

    def __getattr__(self, name):
        return getattr(self.wd, name)

    def batch(self, idx):
        extra = {'base': self.base[idx].astype(np.float32)} if self.base is not None else {}
        return {**self.wd.batch(idx), 'mobility': self.mobility[idx],
                'od': np.zeros((len(idx), 2, N_AREAS, N_AREAS), dtype=np.float32), **extra}


class ResidualGRU(ODGRU):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        torch.nn.init.zeros_(self.head[-1].weight)
        torch.nn.init.zeros_(self.head[-1].bias)

    def forward(self, dyn, static, cal, graphs=None, *, mobility, od, base):
        b, length, n, f = dyn.shape
        _, h = self.rnn(dyn.transpose(1, 2).reshape(b * n, length, f))
        own = h[-1].reshape(b, n, -1)
        area = district_mean(own, self.incidence, self.counts)
        ctx = area.index_select(1, self.incidence)
        m = mobility.index_select(1, self.incidence)
        features = torch.cat((own, ctx, *self.messages(od, area), m, static.expand(b, -1, -1),
                              cal[:, None].expand(-1, n, -1)), -1)
        z = self.head(features).squeeze(-1)
        # Bounded log-rate correction, initially zero; counts stay nonnegative.
        return base.clamp_min(1e-6) * (4 * torch.tanh(z / 4)).exp()


def prepare(out):
    wd, days, hexes, raw, incidence, counts, observed, _, _, pins = prepare_taxi(out)
    area = wd.area_km2
    windows = matched_windows(raw, np.column_stack((area, np.log1p(hexes['n_train_events'].to_numpy()))),
                              wd.cal, wd.split, area)
    train = windows[LONG].target_days('train')
    mobility, stats = mobility_features(counts, observed, train, 28)
    baselines = {'ewm30_l28': bounded_ewm(raw, 28), 'ewm30_l112': bounded_ewm(raw, LONG),
                 FULL: ewm_past(raw, 30)}
    sources = ('h3_history_capacity.py', 'h3_h2c_taxi.py', 'h3_h2c_taxi_od.py', 'h3_h2c.py',
               'h3_spatial.py', 'h3_h1.py', 'datasets/windows.py', 'models/gru.py')
    manifest = {'inputs': pins, 'code': {p: digest(Path(__file__).parent / p) for p in sources},
                'matrix': {k: list(v) for k, v in MATRIX.items()}, 'config': CONFIG,
                'target_days': {s: windows[LONG].target_days(s).tolist() for s in ('train', *SPLITS)},
                'mobility_normalization_l28': stats, 'event_mean': windows[LONG].mean.tolist(),
                'event_std': windows[LONG].std.tolist(), 'contrasts': [list(p) for p in PAIRS]}
    return windows, days, hexes, incidence, mobility, baselines, manifest


def passed(contrasts, pair):
    return contrasts['-'.join(pair)]['validation']['ci95'][0] > 0


def followups(contrasts):
    selected = {m for pair in (*WIDTH, *HISTORY) if passed(contrasts, pair) for m in pair}
    if '-'.join((RESIDUAL, FULL)) in contrasts and passed(contrasts, (RESIDUAL, FULL)):
        selected.update((RESIDUAL, 'l112_h32'))
    if selected:
        selected.add('l28_h32')
    return [m for m in (*MATRIX, RESIDUAL) if m in selected]


def report(folder, metrics):
    lines = ['# Chicago H3 — event history and GRU capacity', '',
             'Matched target days: 253 train / 366 validation / 365 exploratory test; 2,848 hexes.',
             'No OD messages; identical L28 taxi marginals. EWM-full has more history than the direct GRUs.', '',
             '| Seed | Model | Params | Epochs | Seconds | s/epoch | Val PAI@5% | Test PAI@5% | Val hit@5% | Test hit@5% | Val MAE | Test MAE |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for seed, arms in [('baseline', metrics['baselines']), *metrics['arms'].items()]:
        for arm, values in arms.items():
            v, t = (values[s] for s in SPLITS)
            timing = '— | — | — | —'
            if seed != 'baseline':
                info = json.loads((folder / f'{arm}_seed{seed}' / 'training.json').read_text())
                n = len(info['epochs'])
                timing = f"{info['n_params']} | {n} | {info['seconds']:.1f} | {info['seconds']/n:.2f}"
            lines.append(f"| {seed} | {arm} | {timing} | {v['pai@5%']:.3f} | {t['pai@5%']:.3f} | "
                         f"{v['hit@5%']:.4f} | {t['hit@5%']:.4f} | {v['mae']:.3f} | {t['mae']:.3f} |")
    lines += ['', '| Seed | Contrast | Val ΔPAI [95% CI] | Test ΔPAI [95% CI] |', '|---|---|---|---|']
    for seed, contrasts in metrics['contrasts'].items():
        for label, values in contrasts.items():
            cells = [f"{q['delta']:+.3f} [{q['ci95'][0]:+.3f}, {q['ci95'][1]:+.3f}]" for q in (values[s] for s in SPLITS)]
            lines.append(f'| {seed} | {label} | {cells[0]} | {cells[1]} |')
    lines += ['', 'Paired 7-day bootstrap. Seconds per epoch includes validation and checkpoint overhead.',
              'Residual screen: ' + ('ran (no width contrast passed).' if RESIDUAL in metrics['arms']['0'] else 'not run (a width contrast passed).'),
              'Follow-up arms: ' + (', '.join(metrics['followup_arms']) or 'none') + '.']
    tmp = folder / 'report.md.tmp'
    tmp.write_text('\n'.join(lines) + '\n')
    tmp.replace(folder/'report.md')


def run(out):
    if not torch.cuda.is_available():
        raise RuntimeError('H3 history/capacity requires CUDA')
    torch.set_num_threads(4)
    windows, days, hexes, incidence, mobility, baselines, manifest = prepare(out)
    folder = out / 'results' / TRACK / run_id()
    folder.mkdir(parents=True)
    print(f'run directory: {folder}', flush=True)
    write_json(folder/'manifest.json', {**manifest, 'device': torch.cuda.get_device_name()})
    wd = windows[LONG]
    idx = {s: wd.target_days(s) for s in SPLITS}
    targets = {s: wd.targets(idx[s]) for s in SPLITS}
    base = {k: {s: p[idx[s]] for s in SPLITS} for k, p in baselines.items()}
    metrics = {'baselines': {k: {s: score(p[s], targets[s], wd.area_km2) for s in SPLITS} for k, p in base.items()},
               'arms': {}, 'contrasts': {}, 'followup_arms': []}
    for seed in (0, 1, 2):
        modes = list(MATRIX) if seed == 0 else metrics['followup_arms']
        if not modes:
            break
        preds = {FULL: base[FULL]}
        arms = metrics['arms'][str(seed)] = {}

        def fit(mode):
            residual = mode == RESIDUAL
            length, hidden = (LONG, 32) if residual else MATRIX[mode]
            arm = f'{mode}_seed{seed}'
            dest = folder / arm
            dest.mkdir()
            print(f'ARM_START {arm}', flush=True)
            view = View(windows[length], mobility, baselines[FULL] if residual else None)
            builder = partial(ResidualGRU if residual else ODGRU, incidence=incidence, dual=True)
            keys = ('mobility', 'od', 'base') if residual else ('mobility', 'od')
            p = gru_fit(view, torch.device('cuda'), argparse.Namespace(**(CONFIG | {'hidden': hidden})),
                        arm, None, dest, builder=builder, seed=seed, batch_features=keys)
            preds[mode] = dict(zip(SPLITS, p))
            arms[mode] = {}
            for s, x in preds[mode].items():
                if x.shape != targets[s].shape or not np.isfinite(x).all() or (x < 0).any():
                    raise ValueError(f'invalid predictions for {arm}/{s}')
                save_hex_predictions(dest/f'{s}.parquet', days, hexes, idx[s], targets[s], x)
                arms[mode][s] = score(x, targets[s], wd.area_km2)
            write_json(dest/'metrics.json', arms[mode])
            print(f'ARM_DONE {arm}', flush=True)

        def compare(pairs):
            return {'-'.join((a, b)): {s: paired_blocks(preds[a][s], preds[b][s], targets[s], wd.area_km2)
                                      for s in SPLITS} for a, b in pairs if a in preds and b in preds}

        for mode in modes:
            fit(mode)
        contrasts = compare((*WIDTH, *HISTORY))
        if seed == 0:
            width_pass = any(passed(contrasts, p) for p in WIDTH)
            print(f'WIDTH_GATE {"passed" if width_pass else "none; running residual"}', flush=True)
            if not width_pass:
                fit(RESIDUAL)
        contrasts.update(compare(PAIRS[-2:]))
        metrics['contrasts'][str(seed)] = contrasts
        if seed == 0:
            metrics['followup_arms'] = followups(contrasts)
            print('VALIDATION_GATE ' + (','.join(metrics['followup_arms']) or 'none'), flush=True)
        write_json(folder/'metrics.json', metrics)
        report(folder, metrics)
        print(f'SEED_DONE {seed}', flush=True)


def verify(out, folder):
    windows, days, hexes, _, _, baselines, manifest = prepare(out)
    saved = json.loads((folder/'manifest.json').read_text())
    assert all(saved[k] == v for k, v in manifest.items())
    wd = windows[LONG]
    metrics = json.loads((folder/'metrics.json').read_text())
    screen = metrics['contrasts']['0']
    extra = [] if any(passed(screen, p) for p in WIDTH) else [RESIDUAL]
    repeat = followups(screen)
    assert metrics['followup_arms'] == repeat
    expected = {'0': [*MATRIX, *extra], **({'1': repeat, '2': repeat} if repeat else {})}
    assert set(metrics['arms']) == set(metrics['contrasts']) == set(expected)
    for s in SPLITS:
        idx = wd.target_days(s)
        y, area = wd.targets(idx), wd.area_km2
        for k, p in baselines.items():
            assert score(p[idx], y, area) == metrics['baselines'][k][s]
        for seed, modes in expected.items():
            assert set(metrics['arms'][seed]) == set(modes)
            preds = {FULL: baselines[FULL][idx]}
            for mode in modes:
                dest = folder/f'{mode}_seed{seed}'
                f = pl.read_parquet(dest/f'{s}.parquet').sort('day_index', 'hex_index')
                np.testing.assert_array_equal(f['day_index'], np.repeat(idx, len(hexes)))
                np.testing.assert_array_equal(f['day'], np.repeat(days['day'].to_numpy()[idx], len(hexes)))
                np.testing.assert_array_equal(f['h3_cell'], np.tile(hexes['h3_cell'].to_numpy(), len(idx)))
                np.testing.assert_array_equal(f['y'], y.ravel())
                p = preds[mode] = f['pred'].to_numpy().reshape(y.shape)
                assert np.isfinite(p).all() and (p >= 0).all()
                assert score(p, y, area) == metrics['arms'][seed][mode][s]
                assert (dest/'best.pt').stat().st_size > 0
            pairs = [(a, b) for a, b in PAIRS if a in preds and b in preds]
            assert set(metrics['contrasts'][seed]) == {'-'.join(pair) for pair in pairs}
            for a, b in pairs:
                q = paired_blocks(preds[a], preds[b], y, area)
                r = metrics['contrasts'][seed]['-'.join((a, b))][s]
                np.testing.assert_allclose([q['delta'], *q['ci95']], [r['delta'], *r['ci95']], atol=1e-12)
    print(f'Verified H3 inputs, aligned predictions and contrasts for {sum(map(len, expected.values()))} runs.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('data/chicago'))
    group = p.add_mutually_exclusive_group()
    group.add_argument('--check-inputs', action='store_true')
    group.add_argument('--verify', type=Path)
    args = p.parse_args()
    out = args.out.resolve()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    if args.check_inputs:
        *_, manifest = prepare(out)
        print('PINNED_H3_HISTORY_OK', {s: len(v) for s, v in manifest['target_days'].items()}, manifest['inputs'])
    elif args.verify:
        verify(out, args.verify)
    else:
        run(out)
