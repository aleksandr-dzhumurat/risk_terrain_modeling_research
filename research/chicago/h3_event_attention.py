"""Controlled local readout ablation for corrections to full-history EWM-30."""
from __future__ import annotations

import argparse
from functools import partial
import json
import logging
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from .prediction_io import save_hex_predictions
from .common import digest, run_id, write_json
from .h3_h2c import CONFIG, SPLITS, district_mean, paired_blocks, score
from .h3_h2c_taxi_od import ODGRU
from .h3_history_capacity import FULL, View, prepare as prepare_history
from .h3_spatial import gru_fit

TRACK = 'geo_h3_event_attention'
MODES = ('mlp', 'last', 'lag', 'attention')
SHRINK = 'attention_half'
MAE_LIMIT = 0.005
PAIRS = tuple((m, FULL) for m in (*MODES, SHRINK)) + (
    ('last', 'mlp'), ('lag', 'last'), ('attention', 'last'), ('attention', 'lag'), (SHRINK, 'attention'))


class EventResidual(ODGRU):
    def __init__(self, n_dynamic, n_static, n_cal, hidden=32, *, incidence, mode):
        super().__init__(n_dynamic, n_static, n_cal, hidden, incidence=incidence, dual=True)
        self.mode = mode
        if mode == 'mlp':
            self.rnn = nn.Sequential(nn.Linear(3 * n_dynamic, hidden), nn.Tanh(), nn.Linear(hidden, hidden))
        elif mode in ('lag', 'attention'):
            self.lag_bias = nn.Parameter(torch.zeros(28))
            if mode == 'attention':
                self.content = nn.Sequential(nn.Linear(hidden, 8), nn.Tanh(), nn.Linear(8, 1, bias=False))
                nn.init.zeros_(self.content[-1].weight)
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.n_params = sum(p.numel() for p in self.parameters())

    def day_weights(self, states):
        logits = self.lag_bias.expand(states.shape[:2])
        if self.mode == 'attention':
            logits = logits + self.content(states).squeeze(-1)
        return logits.softmax(-1)

    def forward(self, dyn, static, cal, graphs=None, *, mobility, od, base):
        b, length, n, f = dyn.shape
        x = dyn.transpose(1, 2).reshape(b * n, length, f)
        if self.mode == 'mlp':
            pooled = self.rnn(torch.cat((x[:, -1], x[:, -7:].mean(1), x.mean(1)), -1))
        else:
            states, _ = self.rnn(x)
            pooled = (states[:, -1] if self.mode == 'last' else
                      (self.day_weights(states).unsqueeze(-1) * states).sum(1))
        own = pooled.reshape(b, n, -1)
        region = district_mean(own, self.incidence, self.counts)
        features = torch.cat((own, region.index_select(1, self.incidence), *self.messages(od, region),
                              mobility.index_select(1, self.incidence), static.expand(b, -1, -1),
                              cal[:, None].expand(-1, n, -1)), -1)
        z = self.head(features).squeeze(-1)
        return base.clamp_min(1e-6) * (4 * torch.tanh(z / 4)).exp()


def shrink(pred, base):
    """Halve the log-rate correction using the same floored float32 EWM as the model."""
    anchor = np.maximum(base.astype(np.float32), np.float32(1e-6))
    return np.sqrt(pred * anchor)


def prepare(out):
    windows, days, hexes, incidence, mobility, baselines, source = prepare_history(out)
    keep = ('inputs', 'code', 'config', 'target_days', 'mobility_normalization_l28', 'event_mean', 'event_std')
    manifest = {k: source[k] for k in keep}
    manifest['code'][Path(__file__).name] = digest(Path(__file__))
    manifest.update({'window': 28, 'modes': list(MODES), 'shrink_factor': 0.5, 'mae_limit': MAE_LIMIT,
                     'contrasts': [list(pair) for pair in PAIRS]})
    return windows[28], days, hexes, incidence, mobility, baselines[FULL], manifest


def summarize(pred, target, area):
    quality = {m: {s: score(p[s], target[s], area) for s in SPLITS} for m, p in pred.items()}
    contrasts = {f'{a}-{b}': {s: paired_blocks(pred[a][s], pred[b][s], target[s], area) for s in SPLITS}
                 for a, b in PAIRS}
    return quality, contrasts


def passed(quality, contrasts):
    ref = quality[FULL]['validation']['mae']
    return [f'{a}-{b}' for a, b in PAIRS
            if quality[a]['validation']['mae'] - ref <= MAE_LIMIT
            and contrasts[f'{a}-{b}']['validation']['ci95'][0] > 0]


def report(folder, results):
    lines = ['# Chicago H3 — attention over past event days in EWM residuals', '',
             'L28 for all trained corrections, full-history EWM-30 anchor, no OD messages.',
             'Same 253 train / 366 validation / 365 exploratory test target days and 2,848 cells.', '',
             '| Seed | Model | Params | Epochs | Seconds | s/epoch | Val PAI@5% | Test PAI@5% | Val hit@5% | Test hit@5% | Val MAE | Test MAE |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for seed, values in results.items():
        for mode, quality in values['quality'].items():
            timing = '— | — | — | —'
            if mode in MODES:
                t = json.loads((folder/f'{mode}_seed{seed}'/'training.json').read_text())
                n = len(t['epochs'])
                timing = f"{t['n_params']} | {n} | {t['seconds']:.1f} | {t['seconds']/n:.2f}"
            v, t = (quality[s] for s in SPLITS)
            lines.append(f"| {seed} | {mode} | {timing} | {v['pai@5%']:.3f} | {t['pai@5%']:.3f} | "
                         f"{v['hit@5%']:.4f} | {t['hit@5%']:.4f} | {v['mae']:.3f} | {t['mae']:.3f} |")
    lines += ['', '| Seed | Contrast | Val ΔPAI [95% CI] | Test ΔPAI [95% CI] |', '|---|---|---|---|']
    for seed, values in results.items():
        for name, contrast in values['contrasts'].items():
            cells = [f"{q['delta']:+.3f} [{q['ci95'][0]:+.3f}, {q['ci95'][1]:+.3f}]" for q in (contrast[s] for s in SPLITS)]
            lines.append(f'| {seed} | {name} | {cells[0]} | {cells[1]} |')
    lines += ['', 'Validation screen: ' + (', '.join(results['0']['passing']) or 'no contrast passed') + '.',
              'Seven-day paired blocks; validation MAE cap: EWM baseline + 0.005. Test is exploratory.',
              'attention_half reuses the attention checkpoint and halves its log-rate correction; no separate fit.']
    tmp = folder/'report.md.tmp'
    tmp.write_text('\n'.join(lines) + '\n')
    tmp.replace(folder/'report.md')


def run(out):
    if not torch.cuda.is_available():
        raise RuntimeError('H3 event attention requires CUDA')
    torch.set_num_threads(4)
    wd, days, hexes, incidence, mobility, base, manifest = prepare(out)
    folder = out/'results'/TRACK/run_id()
    folder.mkdir(parents=True)
    print(f'run directory: {folder}', flush=True)
    write_json(folder/'manifest.json', {**manifest, 'device': torch.cuda.get_device_name()})
    idx = {s: wd.target_days(s) for s in SPLITS}
    target = {s: wd.targets(idx[s]) for s in SPLITS}
    ref = {s: base[idx[s]] for s in SPLITS}
    results = {}
    for seed in (0, 1, 2):
        if seed and not results['0']['passing']:
            break
        pred = {FULL: ref}
        for mode in (*MODES, SHRINK):
            arm = f'{mode}_seed{seed}'
            dest = folder/arm
            dest.mkdir()
            print(f'ARM_START {arm}', flush=True)
            if mode == SHRINK:
                pred[mode] = {s: shrink(pred['attention'][s], ref[s]) for s in SPLITS}
            else:
                output = gru_fit(View(wd, mobility, base), torch.device('cuda'), argparse.Namespace(**CONFIG),
                                 arm, None, dest, builder=partial(EventResidual, incidence=incidence, mode=mode),
                                 seed=seed, batch_features=('mobility', 'od', 'base'))
                pred[mode] = dict(zip(SPLITS, output))
            for s, p in pred[mode].items():
                if p.shape != target[s].shape or not np.isfinite(p).all() or (p < 0).any():
                    raise ValueError(f'invalid predictions for {arm}/{s}')
                save_hex_predictions(dest/f'{s}.parquet', days, hexes, idx[s], target[s], p)
            print(f'ARM_DONE {arm}', flush=True)
        quality, contrasts = summarize(pred, target, wd.area_km2)
        results[str(seed)] = {'quality': quality, 'contrasts': contrasts, 'passing': passed(quality, contrasts)}
        if seed == 0:
            print('VALIDATION_GATE ' + (','.join(results['0']['passing']) or 'none'), flush=True)
        write_json(folder/'metrics.json', results)
        report(folder, results)
        print(f'SEED_DONE {seed}', flush=True)


def verify(out, folder):
    wd, days, hexes, _, _, base, manifest = prepare(out)
    saved = json.loads((folder/'manifest.json').read_text())
    assert all(saved[k] == v for k, v in manifest.items())
    results = json.loads((folder/'metrics.json').read_text())
    expected = ['0', '1', '2'] if results['0']['passing'] else ['0']
    assert sorted(results) == expected
    idx = {s: wd.target_days(s) for s in SPLITS}
    target = {s: wd.targets(idx[s]) for s in SPLITS}
    ref = {s: base[idx[s]] for s in SPLITS}
    for seed in expected:
        pred = {FULL: ref}
        for mode in (*MODES, SHRINK):
            dest = folder/f'{mode}_seed{seed}'
            pred[mode] = {}
            if mode != SHRINK:
                assert (dest/'best.pt').stat().st_size > 0
            for s in SPLITS:
                f = pl.read_parquet(dest/f'{s}.parquet').sort('day_index', 'hex_index')
                np.testing.assert_array_equal(f['day_index'], np.repeat(idx[s], len(hexes)))
                np.testing.assert_array_equal(f['day'], np.repeat(days['day'].to_numpy()[idx[s]], len(hexes)))
                np.testing.assert_array_equal(f['h3_cell'], np.tile(hexes['h3_cell'].to_numpy(), len(idx[s])))
                np.testing.assert_array_equal(f['y'], target[s].ravel())
                p = pred[mode][s] = f['pred'].to_numpy().reshape(target[s].shape)
                assert np.isfinite(p).all() and (p >= 0).all()
                if mode == SHRINK:
                    np.testing.assert_array_equal(p, shrink(pred['attention'][s], ref[s]))
        quality, contrasts = summarize(pred, target, wd.area_km2)
        assert results[seed]['quality'] == quality
        for key, values in contrasts.items():
            for s, q in values.items():
                r = results[seed]['contrasts'][key][s]
                np.testing.assert_allclose([q['delta'], *q['ci95']], [r['delta'], *r['ci95']], atol=1e-12)
        assert results[seed]['passing'] == passed(quality, contrasts)
    print(f'Verified H3 inputs, predictions, shrinkage and contrasts for {len(expected)} seed(s).')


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
        print('PINNED_H3_EVENT_ATTENTION_OK', {s: len(v) for s, v in m['target_days'].items()}, m['inputs'])
    elif args.verify:
        verify(out, args.verify)
    else:
        run(out)
