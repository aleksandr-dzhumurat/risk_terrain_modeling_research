"""H2c-taxi: matched GRU screening and validation-gated confirmation."""
from __future__ import annotations

import argparse
from functools import partial
import json
import logging
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .prediction_io import save_hex_predictions
from pipelines.chicago.versions import validate_snapshot
from .common import N_AREAS, SIDES, digest, run_id, write_json
from .datasets.windows import ewm_past
from .h3_h1 import inputs
from .h3_h2c import AreaGRU, CONFIG, FEATURES, H3_SHA, MobilityView, SPLITS, mobility_features, paired_blocks, score
from .h3_spatial import gru_fit, history_features

VERSION = 'chicago_20261118_taxi2023'
TRACK = 'geo_h3_h2c_taxi'
MODES = {'t0': (False, False), 't1': (True, False), 't2': (False, True), 't3': (True, True)}
PRIMARY = (('t2', 't0'), ('t3', 't1'), ('t3', 't2'))
CONTRASTS = (*PRIMARY, ('t1', 't0'))


def taxi_grid(rows, days):
    rows = rows.filter(pl.col('source') == 'taxi')
    if (not rows.height or any(rows.null_count().row(0)) or not (rows['trips'] > 0).all()
            or not rows['area'].is_between(1, N_AREAS).all() or set(rows['side'].unique()) != set(SIDES)):
        raise ValueError('invalid published taxi marginals')
    keys = ['day', 'area', 'side']
    if rows.select(keys).n_unique() != rows.height:
        raise ValueError('duplicate taxi marginal')
    rows = rows.join(days.select('day', 'day_index'), on='day', how='left')
    if rows['day_index'].null_count():
        raise ValueError('taxi dates outside the H3 calendar')
    counts = np.zeros((len(days), N_AREAS, len(SIDES)), np.int64)
    observed = np.zeros(counts.shape, bool)
    for i, side in enumerate(SIDES):
        frame = rows.filter(pl.col('side') == side)
        key = (frame['day_index'].to_numpy(), frame['area'].to_numpy() - 1, i)
        counts[key] = frame['trips'].to_numpy()
        observed[key] = True
    return counts, observed


def prepare(out):
    path, wd, days, hexes, raw, _ = inputs(out)
    h3 = path / 'manifest.json'
    silver, gold = (out / 'versions' / layer / VERSION for layer in ('silver', 'gold'))
    s, g = map(validate_snapshot, (silver, gold))
    if digest(h3) != H3_SHA or {s['version'], g['version'], g['silver_version']} != {VERSION}:
        raise ValueError('unexpected H3 / Silver / Gold provenance')
    if g['outputs']['crime_events_geo.parquet'] != json.loads(h3.read_text())['sources']['gold_crime_sha256']:
        raise ValueError('taxi snapshot does not match the pinned H3 crime source')
    if hexes['area'].null_count() or not hexes['area'].is_between(1, N_AREAS).all():
        raise ValueError('invalid H3 district incidence')
    incidence = hexes['area'].to_numpy() - 1
    rides = silver / 'data/rides_area_day.parquet'
    counts, observed = taxi_grid(pl.read_parquet(rides), days)
    for split in ('train', *SPLITS):
        if not observed[days['split'].to_numpy() == split].any(axis=1).all():
            raise ValueError(f'missing taxi side on at least one source day in {split}')
    mobility, stats = mobility_features(counts, observed, wd.target_days('train'), wd.L)
    pins = {str(f.relative_to(out)): digest(f) for f in (h3, silver/'manifest.json', gold/'manifest.json', rides)}
    return wd, days, hexes, raw, incidence, counts, observed, mobility, stats, pins


def followups(screen):
    return sorted({arm for a, b in PRIMARY if screen[f'{a}-{b}']['validation']['ci95'][0] > 0 for arm in (a, b)})


def write_report(folder, metrics):
    lines = ['# Chicago H2c-taxi: district membership and taxi counts', '',
             'H3 res9 v1, 2,848 cells. Train 2023 / validation 2024 / exploratory test 2025.',
             'No rideshare, H3 adjacency, POI or OD edges. Publication lag unknown.', '',
             '| Seed | Arm | Val PAI@5% | Test PAI@5% | Val MAE | Test MAE |', '|---|---|---:|---:|---:|---:|']
    for seed, arms in [('baseline', metrics['baselines']), *metrics['arms'].items()]:
        for arm, m in arms.items():
            v, t = (m[s] for s in SPLITS)
            lines.append(f"| {seed} | {arm} | {v['pai@5%']:.3f} | {t['pai@5%']:.3f} | {v['mae']:.3f} | {t['mae']:.3f} |")
    lines += ['', '| Seed | Contrast | Val ΔPAI [95% CI] | Test ΔPAI [95% CI] |', '|---|---|---|---|']
    for seed, contrasts in metrics['contrasts'].items():
        for name, m in contrasts.items():
            cells = [f"{q['delta']:+.3f} [{q['ci95'][0]:+.3f}, {q['ci95'][1]:+.3f}]" for q in (m[s] for s in SPLITS)]
            lines.append(f'| {seed} | {name} | {cells[0]} | {cells[1]} |')
    selection = metrics['followup_arms']
    lines += ['', 'Intervals are paired by 7-day calendar blocks, not across seeds.',
              f"Validation gate, seeds 1–2: {', '.join(selection) if selection else 'no primary contrast passed' }."]
    (folder / 'report.md').write_text('\n'.join(lines) + '\n')


def run(out):
    if not torch.cuda.is_available():
        raise RuntimeError('H2c-taxi requires CUDA')
    torch.set_num_threads(4)
    wd, days, hexes, raw, incidence, counts, observed, mobility, stats, pins = prepare(out)
    folder = out / 'results' / TRACK / run_id()
    folder.mkdir(parents=True)
    print(f'run directory: {folder}', flush=True)
    write_json(folder/'manifest.json', {'inputs': pins, 'version': VERSION, 'modes': MODES, 'config': CONFIG,
        'window': wd.L, 'normalization': stats, 'channels': FEATURES, 'device': torch.cuda.get_device_name(),
        'bootstrap': {'block_days': 7, 'resamples': 10000, 'seed': 0},
        'code': {f: digest(Path(__file__).with_name(f)) for f in ('h3_h2c_taxi.py', 'h3_h2c.py', 'h3_spatial.py')}})
    np.savez_compressed(folder/'inputs_audit.npz', incidence=incidence, observed=observed, counts=counts)
    days.with_columns(*[pl.Series(f'{side}_observed_areas', observed[..., j].sum(1))
                        for j, side in enumerate(SIDES)]).write_csv(folder/'daily_coverage.csv')
    idx = {s: wd.target_days(s) for s in SPLITS}
    y = {s: wd.targets(idx[s]) for s in SPLITS}
    short, full = history_features(raw)['ewm30'], ewm_past(raw, 30)
    metrics = {'baselines': {name: {s: score(p[idx[s]-offset], y[s], wd.area_km2) for s in SPLITS}
                            for name, p, offset in [('ewm30_l28', short, wd.L), ('ewm30_full', full, 0)]},
               'arms': {}, 'contrasts': {}, 'followup_arms': []}
    for seed in (0, 1, 2):
        modes = MODES if seed == 0 else metrics['followup_arms']
        if not modes:
            break
        preds = {}
        arm_metrics = metrics['arms'][str(seed)] = {}
        for mode in modes:
            exchange, enabled = MODES[mode]
            arm = f'{mode}_seed{seed}'
            d = folder / arm
            d.mkdir()
            print(f'ARM_START {arm}', flush=True)
            p = gru_fit(MobilityView(wd, mobility, enabled), torch.device('cuda'), argparse.Namespace(**CONFIG),
                        arm, None, d, builder=partial(AreaGRU, incidence=incidence, exchange=exchange),
                        seed=seed, batch_features=('mobility',))
            preds[mode] = dict(zip(SPLITS, p))
            for s, x in preds[mode].items():
                if x.shape != y[s].shape or not np.isfinite(x).all() or (x < 0).any():
                    raise ValueError(f'invalid predictions: {arm}/{s}')
                save_hex_predictions(d/f'{s}.parquet', days, hexes, idx[s], y[s], x)
            arm_metrics[mode] = {s: score(preds[mode][s], y[s], wd.area_km2) for s in SPLITS}
            write_json(d/'metrics.json', arm_metrics[mode])
            print(f'ARM_DONE {arm}', flush=True)
        metrics['contrasts'][str(seed)] = {
            f'{a}-{b}': {s: paired_blocks(preds[a][s], preds[b][s], y[s], wd.area_km2) for s in SPLITS}
            for a, b in CONTRASTS if a in preds and b in preds}
        if seed == 0:
            metrics['followup_arms'] = followups(metrics['contrasts']['0'])
            print('VALIDATION_GATE ' + (','.join(metrics['followup_arms']) or 'none'), flush=True)
        write_json(folder/'metrics.json', metrics)
        write_report(folder, metrics)
        print(f'SEED_DONE {seed}', flush=True)


def verify(out, folder):
    wd, days, hexes, _, incidence, counts, observed, _, stats, pins = prepare(out)
    manifest = json.loads((folder/'manifest.json').read_text())
    assert manifest['inputs'] == pins and manifest['config'] == CONFIG
    assert manifest['modes'] == {k: list(v) for k, v in MODES.items()}
    for key in stats:
        np.testing.assert_allclose(manifest['normalization'][key], stats[key], rtol=1e-12, atol=1e-12)
    with np.load(folder/'inputs_audit.npz', allow_pickle=False) as audit:
        for key, value in [('incidence', incidence), ('counts', counts), ('observed', observed)]:
            np.testing.assert_array_equal(audit[key], value)
    m = json.loads((folder/'metrics.json').read_text())
    chosen = followups(m['contrasts']['0'])
    assert m['followup_arms'] == chosen
    expected = {'0': set(MODES), **({'1': set(chosen), '2': set(chosen)} if chosen else {})}
    assert {s: set(a) for s, a in m['arms'].items()} == expected
    for seed, arms in expected.items():
        for mode in arms:
            for s in SPLITS:
                p = pl.read_parquet(folder/f'{mode}_seed{seed}'/f'{s}.parquet').sort('day_index', 'hex_index')
                idx = wd.target_days(s)
                np.testing.assert_array_equal(p['day_index'], np.repeat(idx, len(hexes)))
                np.testing.assert_array_equal(p['day'], np.repeat(days['day'].to_numpy()[idx], len(hexes)))
                np.testing.assert_array_equal(p['h3_cell'], np.tile(hexes['h3_cell'].to_numpy(), len(idx)))
                np.testing.assert_array_equal(p['y'], wd.targets(idx).ravel())
                x = p['pred'].to_numpy().reshape(len(idx), len(hexes))
                assert np.isfinite(x).all() and (x >= 0).all()
                assert score(x, wd.targets(idx), wd.area_km2) == m['arms'][seed][mode][s]
    print(f'Verified taxi inputs, queue gate and {sum(map(len, expected.values()))} completed arms.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('data/chicago'))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument('--check-inputs', action='store_true')
    mode.add_argument('--verify', type=Path)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    out = args.out.resolve()
    if args.check_inputs:
        _, days, hexes, _, _, _, masks, _, _, pins = prepare(out)
        print(f'PINNED_TAXI_INPUTS_OK {len(days)} days, {len(hexes)} hexes, observed area-days by side: '
              f'{masks.sum(axis=(0, 1)).tolist()}; input hashes: {pins}')
    elif args.verify:
        verify(out, args.verify)
    else:
        run(out)
