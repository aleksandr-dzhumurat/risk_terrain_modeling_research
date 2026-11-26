"""Pinned tensors, train-only scaling and strictly causal forecast inputs."""

import shutil
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq

from pipelines.mexico_city.versions import publish, verify, write_json
from .protocol import splits


def build(gold, target, plan):
    doc, sha = verify(gold, 'gold')
    t = pq.read_table(gold / 'days.parquet')
    days, observed = t['day'].to_pylist(), np.asarray(t['covered'].to_pylist(), dtype=bool)
    split = splits(days, observed, plan, doc, sha)
    with publish(target, 'dataset', dict(gold=gold.name, gold_sha256=sha, support=doc['support'],
                                         target_clock=doc['target_clock'], osm=doc['osm'], fixture_only=doc['fixture_only'])) as out:
        for name in ('days.parquet', 'node_index.parquet', 'crime_type_index.parquet', 'crime_total.npy',
                     'crime_categories.npy', 'calendar.npy', 'static_features.npy', 'feature_index.json',
                     'observed_masks.npz', 'graph_static.npz', 'occurrence_asof.parquet', 'coverage.json', 'coverage.parquet'):
            shutil.copyfile(gold / name, out / name)
        np.save(out / 'split.npy', split)
        write_json(out / 'protocol.json', plan)
        load_arrays(out)


@dataclass(frozen=True)
class Panel:
    total: np.ndarray
    calendar: np.ndarray
    static: np.ndarray
    observed: np.ndarray
    edge: np.ndarray
    split: np.ndarray
    area: np.ndarray

    def eligible(self, length, split_index):
        if type(length) is not int or length < 1:
            raise ValueError('Window length must be positive')
        c = np.r_[0, np.cumsum(~self.observed)]
        t = np.arange(length, len(self.total))
        return t[(self.split[t] == split_index) & self.observed[t] & (c[t] == c[t-length])]

    def history(self, t, length):
        if t < length or not self.observed[t-length:t].all():
            raise ValueError('Missing or insufficient history')
        return np.log1p(self.total[t-length:t].T).astype(np.float32)


def load_arrays(path):
    def arr(name):
        return np.load(path / name, allow_pickle=False, mmap_mode='r')

    total, cat = arr('crime_total.npy'), arr('crime_categories.npy')
    split, cal, static = arr('split.npy'), arr('calendar.npy'), arr('static_features.npy')
    with np.load(path / 'observed_masks.npz', allow_pickle=False) as m, np.load(path / 'graph_static.npz', allow_pickle=False) as g:
        observed, edge = m['day'], g['edge_index']
    nodes = pq.read_table(path / 'node_index.parquet', columns=['node_id', 'area_km2'])
    area = nodes['area_km2'].to_numpy()
    if total.shape != cat.shape[:2] or total.ndim != 2 or (cat < 0).any() or not np.array_equal(total, cat.sum(-1)):
        raise ValueError('Category counts do not sum to totals')
    n, a = total.shape
    if (len(observed) != n or observed.dtype != bool or np.any(total[~observed] != 0) or split.shape != (n,)
            or set(split) != {0, 1, 2} or (np.diff(split) < 0).any() or cal.shape != (n, 3)
            or static.ndim != 2 or len(static) != a or len(area) != a or (area <= 0).any() or not np.isfinite(area).all()
            or not np.isfinite(static).all() or edge.ndim != 2 or edge.shape[0] != 2 or (edge < 0).any() or (edge >= a).any()
            or nodes['node_id'].to_pylist() != sorted(set(nodes['node_id'].to_pylist()))):
        raise ValueError('Invalid mask, split, support, graph or features')
    return Panel(total, cal, static, observed, edge, split, area)


def occurrence_history(rows, forecast_day, start, length, n_nodes):
    """Construct a trailing event history knowing only records opened before forecast_day."""
    if (forecast_day - start).days != length or length < 1:
        raise ValueError('Expected exactly the trailing [start, forecast_day) window')
    window = np.zeros((length, n_nodes), np.int64)
    for r in rows:
        if start <= r['event_day'] < forecast_day and r['open_day'] < forecast_day:
            window[(r['event_day']-start).days, r['node']] += r['count']
    return window


def ewm(panel, span=30):
    """Recursive causal EWM; gaps break history rather than contributing a zero."""
    if span <= 0:
        raise ValueError('EWM span must be positive')
    out = np.empty(panel.total.shape, dtype=np.float32)
    alpha, state = 2 / (span + 1), None
    for t, y in enumerate(panel.total):
        out[t] = np.nan if state is None else state
        state = (y.astype(np.float32) if state is None else (1-alpha)*state + alpha*y) if panel.observed[t] else None
    return out
