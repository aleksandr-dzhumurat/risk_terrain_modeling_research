"""History-length ablation for the local lag-weighted EWM residual."""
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
from .common import digest, run_id, write_json
from .h3_event_attention import EventResidual, MAE_LIMIT
from .h3_h2c import CONFIG, SPLITS, paired_blocks, score
from .h3_history_capacity import FULL, View, prepare as prepare_history
from .h3_spatial import gru_fit

TRACK = 'geo_h3_residual_history'
MODES = {'l28': (28, 28), 'l56': (56, 56), 'l112': (112, 112), 'weekly': (112, 40)}
PAIRS = tuple((mode, FULL) for mode in MODES) + tuple((mode, 'l28') for mode in tuple(MODES)[1:]) + (
    ('l112', 'l56'), ('weekly', 'l112'))


def weekly_tokens(dyn):
    """Twelve old weekly means + the unchanged 28 most recent daily rows."""
    if dyn.shape[1] != 112:
        raise ValueError('weekly history requires 112 days')
    b, _, n, f = dyn.shape
    weekly = dyn[:, :84].reshape(b, 12, 7, n, f).mean(2)
    return np.concatenate((weekly, dyn[:, 84:]), axis=1)


class HistoryView(View):
    def __init__(self, wd, mobility, base, *, weekly):
        super().__init__(wd, mobility, base)
        self.weekly = weekly

    def batch(self, idx):
        batch = super().batch(idx)
        if self.weekly:
            batch['dyn'] = weekly_tokens(batch['dyn'])
        return batch


class LagResidual(EventResidual):
    def __init__(self, *args, tokens, **kwargs):
        super().__init__(*args, mode='lag', **kwargs)
        self.lag_bias = torch.nn.Parameter(torch.zeros(tokens))
        self.n_params = sum(p.numel() for p in self.parameters())


def prepare(out):
    views, days, hexes, incidence, mobility, baselines, source = prepare_history(out)
    views[56] = copy(views[112])
    views[56].L = 56
    keep = ('inputs', 'code', 'config', 'target_days', 'mobility_normalization_l28', 'event_mean', 'event_std')
    manifest = {k: source[k] for k in keep}
    for name in (Path(__file__).name, 'h3_event_attention.py'):
        manifest['code'][name] = digest(Path(__file__).with_name(name))
    manifest.update({'modes': {k: list(v) for k, v in MODES.items()}, 'mae_limit': MAE_LIMIT,
                     'contrasts': [list(p) for p in PAIRS], 'mae_reference': FULL})
    return views, days, hexes, incidence, mobility, baselines[FULL], manifest


def evaluate(preds, targets, area):
    quality = {m: {s: score(p[s], targets[s], area) for s in SPLITS} for m, p in preds.items()}
    contrasts = {f'{a}-{b}': {s: paired_blocks(preds[a][s], preds[b][s], targets[s], area) for s in SPLITS}
                 for a, b in PAIRS}
    return {'quality': quality, 'contrasts': contrasts, 'passing': gate(quality, contrasts)}


def gate(quality, contrasts):
    ewm_mae = quality[FULL]['validation']['mae']
    return [m for m in tuple(MODES)[1:] if quality[m]['validation']['mae'] - ewm_mae <= MAE_LIMIT
            and contrasts[f'{m}-l28']['validation']['ci95'][0] > 0]


def report(folder, results):
    lines = ['# Chicago H3 — history length for the lag-weighted EWM residual', '',
             'Full-history EWM-30; 2,848 cells, shared 112-day warmup, L28 taxi marginals, no OD.',
             'weekly = 12 older weekly mean tokens + the latest 28 daily tokens.', '',
             '| Seed | Model | Params | Epochs | Seconds | s/epoch | Val PAI@5% | Test PAI@5% | Val hit@5% | Test hit@5% | Val MAE | Test MAE |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for seed, r in results.items():
        for m, values in r['quality'].items():
            cost = '— | — | — | —'
            if m in MODES:
                t = json.loads((folder/f'{m}_seed{seed}'/'training.json').read_text())
                n = len(t['epochs'])
                cost = f"{t['n_params']} | {n} | {t['seconds']:.1f} | {t['seconds']/n:.2f}"
            v, t = (values[s] for s in SPLITS)
            lines.append(f"| {seed} | {m} | {cost} | {v['pai@5%']:.3f} | {t['pai@5%']:.3f} | "
                         f"{v['hit@5%']:.4f} | {t['hit@5%']:.4f} | {v['mae']:.3f} | {t['mae']:.3f} |")
    lines += ['', '| Seed | Contrast | Val ΔPAI [95% CI] | Test ΔPAI [95% CI] |', '|---|---|---|---|']
    for seed, r in results.items():
        for name, values in r['contrasts'].items():
            v, t = [f"{q['delta']:+.3f} [{q['ci95'][0]:+.3f}, {q['ci95'][1]:+.3f}]" for q in (values[s] for s in SPLITS)]
            lines.append(f'| {seed} | {name} | {v} | {t} |')
    lines += ['', 'Seven-day paired blocks; validation MAE cap is full EWM-30 + 0.005. Test is exploratory.',
              'Validation gate versus l28: ' + (', '.join(results['0']['passing']) or 'none') + '.']
    tmp = folder/'report.md.tmp'
    tmp.write_text('\n'.join(lines) + '\n')
    tmp.replace(folder/'report.md')


def run(out):
    if not torch.cuda.is_available():
        raise RuntimeError('H3 residual history requires CUDA')
    torch.set_num_threads(4)
    views, days, hexes, incidence, mobility, base, manifest = prepare(out)
    folder = out/'results'/TRACK/run_id()
    folder.mkdir(parents=True)
    print(f'run directory: {folder}', flush=True)
    write_json(folder/'manifest.json', {**manifest, 'device': torch.cuda.get_device_name()})
    wd = views[28]
    idx = {s: wd.target_days(s) for s in SPLITS}
    target = {s: wd.targets(idx[s]) for s in SPLITS}
    results = {}
    for seed in (0, 1, 2):
        if seed and not results['0']['passing']:
            break
        preds = {FULL: {s: base[idx[s]] for s in SPLITS}}
        for mode, (length, tokens) in MODES.items():
            arm = f'{mode}_seed{seed}'
            dest = folder/arm
            dest.mkdir()
            print(f'ARM_START {arm}', flush=True)
            view = HistoryView(views[length], mobility, base, weekly=mode == 'weekly')
            build = partial(LagResidual, incidence=incidence, tokens=tokens)
            p = gru_fit(view, torch.device('cuda'), argparse.Namespace(**CONFIG), arm, None, dest,
                        builder=build, seed=seed, batch_features=('mobility', 'od', 'base'))
            preds[mode] = dict(zip(SPLITS, p))
            for s, x in preds[mode].items():
                if x.shape != target[s].shape or not np.isfinite(x).all() or (x < 0).any():
                    raise ValueError(f'invalid predictions for {arm}/{s}')
                save_hex_predictions(dest/f'{s}.parquet', days, hexes, idx[s], target[s], x)
            print(f'ARM_DONE {arm}', flush=True)
        results[str(seed)] = evaluate(preds, target, wd.area_km2)
        if seed == 0:
            print('VALIDATION_GATE ' + (','.join(results['0']['passing']) or 'none'), flush=True)
        write_json(folder/'metrics.json', results)
        report(folder, results)
        print(f'SEED_DONE {seed}', flush=True)


def verify(out, folder):
    views, days, hexes, _, _, base, manifest = prepare(out)
    saved = json.loads((folder/'manifest.json').read_text())
    assert all(saved[k] == v for k, v in manifest.items())
    results = json.loads((folder/'metrics.json').read_text())
    expected = ['0', '1', '2'] if results['0']['passing'] else ['0']
    assert sorted(results) == expected
    wd = views[28]
    idx = {s: wd.target_days(s) for s in SPLITS}
    target = {s: wd.targets(idx[s]) for s in SPLITS}
    for seed in expected:
        preds = {FULL: {s: base[idx[s]] for s in SPLITS}}
        for mode in MODES:
            dest = folder/f'{mode}_seed{seed}'
            assert (dest/'best.pt').stat().st_size > 0
            preds[mode] = {}
            for s in SPLITS:
                f = pl.read_parquet(dest/f'{s}.parquet').sort('day_index', 'hex_index')
                np.testing.assert_array_equal(f['day_index'], np.repeat(idx[s], len(hexes)))
                np.testing.assert_array_equal(f['day'], np.repeat(days['day'].to_numpy()[idx[s]], len(hexes)))
                np.testing.assert_array_equal(f['h3_cell'], np.tile(hexes['h3_cell'].to_numpy(), len(idx[s])))
                np.testing.assert_array_equal(f['y'], target[s].ravel())
                p = preds[mode][s] = f['pred'].to_numpy().reshape(target[s].shape)
                assert np.isfinite(p).all() and (p >= 0).all()
        checked = evaluate(preds, target, wd.area_km2)
        assert checked['quality'] == results[seed]['quality'] and checked['passing'] == results[seed]['passing']
        assert checked['contrasts'].keys() == results[seed]['contrasts'].keys()
        for key, values in checked['contrasts'].items():
            for s, q in values.items():
                saved_q = results[seed]['contrasts'][key][s]
                np.testing.assert_allclose([q['delta'], *q['ci95']], [saved_q['delta'], *saved_q['ci95']], atol=1e-12)
    print(f'Verified matched inputs and contrasts for {len(expected) * len(MODES)} residual history runs.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('data/chicago'))
    group = p.add_mutually_exclusive_group()
    group.add_argument('--check-inputs', action='store_true')
    group.add_argument('--verify', type=Path)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    out = args.out.resolve()
    if args.check_inputs:
        *_, m = prepare(out)
        print('PINNED_H3_RESIDUAL_HISTORY_OK', {s: len(v) for s, v in m['target_days'].items()}, m['inputs'])
    elif args.verify:
        verify(out, args.verify)
    else:
        run(out)
