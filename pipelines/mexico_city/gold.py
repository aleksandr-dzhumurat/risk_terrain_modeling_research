"""Build daily tensors on full CDMX support, with explicit coverage and OSM lineage."""

from collections import Counter
from datetime import date, timedelta

import h3
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from shapely import STRtree, from_wkb

from .geography import Geography, METRIC
from .osm import features
from .versions import publish, read_json, verify, write_json


def day(value):
    return date.fromisoformat(value)


def pairs(nodes, resolution):
    idx = {n['node_id']: i for i, n in enumerate(nodes)}
    if resolution:
        edge = [(i, idx[other]) for cell, i in idx.items() for other in h3.grid_disk(cell, 1)
                if other in idx and idx[other] != i]
    else:
        shapes = [from_wkb(n['geometry']) for n in nodes]
        tree = STRtree(shapes)
        edge = [(i, int(j)) for i, p in enumerate(shapes) for j in tree.query(p, predicate='touches')
                if p.boundary.intersection(shapes[j].boundary).length > 0]
    return np.asarray(sorted(edge), dtype=np.int32).reshape(-1, 2).T


def covered_days(plan):
    start, end = map(day, (plan['start'], plan['end']))
    if start >= end or not plan.get('coverage_evidence'):
        raise ValueError('Require an explicit coverage review and nonempty date span')
    ds = [start + timedelta(days=i) for i in range((end-start).days)]
    covered = np.zeros(len(ds), dtype=bool)
    for left, right in plan['covered_intervals']:
        a, b = day(left), day(right)
        if not start <= a < b <= end:
            raise ValueError('Coverage interval outside the approved date span')
        covered[(a-start).days:(b-start).days] = True
    if not covered.any():
        raise ValueError('No dates explicitly covered')
    return ds, covered


def build(source, target, *, support='alcaldia', osm_source=None, osm_plan=None):
    doc, sha = verify(source, 'silver')
    plan = read_json(source / 'approved_plan.json')
    ds, covered = covered_days(plan)
    train_end = day(plan['train_end'])
    if not ds[0] < train_end <= ds[-1]:
        raise ValueError('Invalid train cut in approval')
    resolution = {'alcaldia': None, 'h3_8': 8, 'h3_9': 9}[support]
    if resolution and not plan.get('approved_h3', {}).get(support):
        raise ValueError('H3 requires explicit resolution-specific geography QC approval')
    geog = Geography(pq.read_table(source / 'alcaldias.parquet').to_pylist())
    nodes = geog.support(resolution)
    idx = {n['node_id']: i for i, n in enumerate(nodes)}
    ns = len(nodes)
    types = sorted({c for c in plan['crime_mapping'].values() if c is not None} | ({'other'} if plan['unmapped'] == 'other' else set()))
    if not types:
        raise ValueError('The approved category list is empty')
    codes = {c: i for i, c in enumerate(types)}
    counts = np.zeros((len(ds), ns, len(types)), dtype=np.int32)
    dims = Counter()
    clocks = Counter()
    columns = ('resource_id', 'row_number', 'included', 'category', 'open_day', 'event_day', 'open_status', 'event_status', 'lag_days')
    geo_key = support if resolution else 'source_district'  # no implicit fallback
    locations = ('resource_id', 'row_number', geo_key, 'source_district', 'point_status')
    unique_locations = list(dict.fromkeys(locations))
    daily_available = 0
    occurrence = Counter()
    for a, b in zip(pq.ParquetFile(source / 'crime_records.parquet').iter_batches(columns=columns),
                    pq.ParquetFile(source / 'record_geography.parquet').iter_batches(columns=unique_locations), strict=True):
        for r, u in zip(a.to_pylist(), b.to_pylist(), strict=True):
            if (r['resource_id'], r['row_number']) != (u['resource_id'], u['row_number']):
                raise ValueError('Silver crime/geography row identity mismatch')
            reason = 'retained'
            j = (r['open_day'] - ds[0]).days if r['open_day'] else -1
            node = u[geo_key]
            if not r['included']:
                reason = 'excluded_universe'
            elif r['open_status'] != 'valid':
                reason = 'invalid_open_day'
            elif j < 0 or j >= len(ds):
                reason = 'outside_span'
            elif not covered[j]:
                reason = 'uncovered_day'
            elif node is None:
                reason = 'no_spatial_support'
            elif node not in idx:
                raise ValueError(f'Valid point or district missing from support: {node}')
            else:
                counts[j, idx[node], codes[r['category']]] += 1
                daily_available += 1
                if r['event_status'] == 'valid' and r['lag_days'] >= 0:
                    occurrence[(r['event_day'], r['open_day'], idx[node], codes[r['category']])] += 1
            dims[reason] += 1
            clocks[(str(r['open_day'].year) if r['open_day'] else 'invalid', u['source_district'] or '',
                    r['category'] or '', u['point_status'], reason)] += 1
    if daily_available != counts.sum(dtype=np.int64) or not daily_available:
        raise ValueError('Empty or nonreconciling target')
    holiday_days = {day(d) for d in plan['calendar']['holidays']}
    if not plan['calendar'].get('version') or not plan['calendar'].get('source'):
        raise ValueError('Calendar must name a pinned Mexican/CDMX ruleset')
    cal = np.array([[d.weekday(), d.month, int(d in holiday_days)] for d in ds], dtype=np.int16)
    meta = dict(silver=source.name, silver_sha256=sha, support=support, metric_crs=METRIC, fixture_only=doc['fixture_only'],
                target_clock='investigation_open_day', train_end=train_end.isoformat(), osm=osm_plan, counts=dims,
                water_policy='no_water_mask_full_boundary', history_policy='retrospective_pinned_snapshot')
    with publish(target, 'gold', meta) as out:
        pq.write_table(pa.Table.from_pylist(nodes), out / 'node_index.parquet')
        pq.write_table(pa.table({'day': pa.array(ds, type=pa.date32()), 'covered': covered}), out / 'days.parquet')
        pq.write_table(pa.table({'index': np.arange(len(types)), 'category': types}), out / 'crime_type_index.parquet')
        schema = pa.schema([('event_day', pa.date32()), ('open_day', pa.date32()), ('node', pa.int32()),
                            ('category', pa.int32()), ('count', pa.int32())])
        pq.write_table(pa.Table.from_pylist([dict(event_day=e, open_day=o, node=n, category=c, count=v)
                                           for (e, o, n, c), v in sorted(occurrence.items())], schema=schema),
                       out / 'occurrence_asof.parquet')
        pq.write_table(pa.Table.from_pylist([dict(year=y, district=d, category=c, point_status=p, disposition=s, rows=v)
                                           for (y, d, c, p, s), v in sorted(clocks.items())]), out / 'coverage.parquet')
        np.save(out / 'crime_total.npy', counts.sum(axis=-1, dtype=np.int32))
        np.save(out / 'crime_categories.npy', counts)
        np.save(out / 'calendar.npy', cal)
        np.savez_compressed(out / 'observed_masks.npz', day=covered)
        np.savez_compressed(out / 'graph_static.npz', edge_index=pairs(nodes, resolution))
        static, names = features(nodes, geog.city, osm_source, osm_plan, out, train_end) if osm_source else (
            np.empty((ns, 0), dtype=np.float32), [])
        np.save(out / 'static_features.npy', static)
        write_json(out / 'feature_index.json', dict(static=names, calendar=['weekday', 'month', 'pinned_cdmx_holiday']))
        write_json(out / 'coverage.json', dict(counts=dims, support_nodes=ns, covered_days=int(covered.sum()),
                                              active_train_nodes=int((counts[:(train_end-ds[0]).days].sum((0, 2)) > 0).sum()),
                                              train_empty_cell_day_fraction=float((counts[:(train_end-ds[0]).days].sum(2)[covered[:(train_end-ds[0]).days]] == 0).mean())
                                              if covered[:(train_end-ds[0]).days].any() else None))
