"""Build, check, train and compare pinned CDMX experiments (no network)."""

import argparse
import time
from pathlib import Path

import numpy as np

from pipelines.mexico_city.versions import ROOT, digest, identifier, publish, read_json, verify, write_json
from .dataset import build, ewm, load_arrays
from .evaluation import metrics, paired
from .models import fit


def train(path, target, config, config_sha, *, confirm_test=False):
    doc, sha = verify(path, 'dataset')
    panel = load_arrays(path)
    plan = read_json(path / 'protocol.json')
    split = 2 if confirm_test else 1
    if confirm_test and config_sha not in plan.get('confirmatory_config_sha256', []):
        raise ValueError('Test access needs a predeclared config hash in the frozen protocol')
    window = plan.get('window', 28)
    if config.get('window', window) != window:
        raise ValueError('Matched arms must share a protocol history window')
    config = dict(config, window=window)
    tr, ev = panel.eligible(window, 0), panel.eligible(window, split)
    if not len(tr) or not len(ev):
        raise ValueError('No eligible training or evaluation days after warmup and coverage checks')
    seed = config.get('seed', 0)
    if seed not in (0, 1, 2):
        raise ValueError('Protocol seeds are 0/1/2')
    if config.get('osm') and (not doc['osm'] or (confirm_test and doc['osm']['mode'] != 'historical'
                                               and not plan.get('allow_retrospective_osm_test'))):
        raise ValueError('Strict OSM confirmation requires historical OSM; retrospective runs need separate protocol approval')
    tags = dict(dataset=path.name, dataset_sha256=sha, config_sha256=config_sha, method=config['method'], seed=seed,
                evaluation='test' if confirm_test else 'validation', support=doc['support'], fixture_only=doc['fixture_only'])
    with publish(target, 'run', tags) as out:
        start = time.perf_counter()
        pred = fit(panel, config, tr, ev, out)
        elapsed = time.perf_counter()-start
        y = panel.total[ev]
        result = metrics(pred, y, panel.area)
        ref = ewm(panel)[ev]
        result['versus_ewm_30'] = {str(b): paired(pred, ref, y, panel.area, block=b) for b in (7, 28)
                                   if b <= len(ev) and y.any() and np.all(np.diff(ev) == 1)}
        np.savez_compressed(out / 'predictions.npz', index=ev, pred=pred, target=y, area=panel.area)
        write_json(out / 'config.json', config)
        write_json(out / 'protocol.json', plan)
        write_json(out / 'metrics.json', result)
        write_json(out / 'timing.json', dict(fit_predict_seconds=elapsed, training_days=len(tr), evaluation_days=len(ev),
                                             device=config.get('device', 'cpu')))


def compare(lhs, rhs):
    ma, _ = verify(lhs, 'run')
    mb, _ = verify(rhs, 'run')
    if any(ma[k] != mb[k] for k in ('dataset_sha256', 'evaluation', 'support')):
        raise ValueError('Comparisons require identical datasets, support and split')
    with np.load(lhs / 'predictions.npz') as a, np.load(rhs / 'predictions.npz') as b:
        if any(not np.array_equal(a[k], b[k]) for k in ('index', 'target', 'area')):
            raise ValueError('Evaluation axes do not match')
        if not np.all(np.diff(a['index']) == 1):
            raise ValueError('Block comparison requires contiguous days')
        return {f'block_{n}': paired(a['pred'], b['pred'], a['target'], a['area'], block=n)
                for n in (7, 28) if len(a['index']) >= n and a['target'].any()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    sub = p.add_subparsers(dest='stage', required=True)
    for name in ('build', 'check', 'train'):
        sub.add_parser(name).add_argument('--dataset-version', type=identifier, required=True)
    b = sub.choices['build']
    b.add_argument('--gold-version', type=identifier, required=True)
    b.add_argument('--protocol', type=Path, required=True)
    t = sub.choices['train']
    t.add_argument('--config', type=Path, required=True)
    t.add_argument('--experiment-id', type=identifier, required=True)
    t.add_argument('--run-id', type=identifier, required=True)
    t.add_argument('--confirm-test', action='store_true')
    c = sub.add_parser('compare')
    c.add_argument('candidate', type=Path)
    c.add_argument('reference', type=Path)
    a = p.parse_args(argv)
    if a.stage == 'compare':
        import json
        print(json.dumps(compare(a.candidate, a.reference), indent=2))
        return
    path = a.root / 'versions/research' / a.dataset_version
    if a.stage == 'build':
        build(a.root / 'versions/gold' / a.gold_version, path, read_json(a.protocol))
    elif a.stage == 'check':
        doc, sha = verify(path, 'dataset')
        panel = load_arrays(path)
        print(f'CDMX_CHECK_OK manifest={sha} support={doc["support"]} days={len(panel.total)} nodes={len(panel.area)}')
    else:
        doc, _ = verify(path, 'dataset')
        out = a.root / 'results' / doc['support'] / a.experiment_id / a.run_id
        train(path, out, read_json(a.config), digest(a.config), confirm_test=a.confirm_test)
        print(f'ARM_DONE {a.experiment_id}/{a.run_id} {out}')


if __name__ == '__main__':
    main()
