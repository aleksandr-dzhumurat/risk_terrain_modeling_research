"""Offline Bronze audit: observed dates are evidence, not a completeness declaration."""

from collections import Counter
import pyarrow as pa
import pyarrow.parquet as pq

from .geography import key
from .silver import geo_from_bronze, parse_day, field
from .sources import multiset
from .versions import publish, verify, write_json


def audit(source, target, boundary=None):
    manifest, sha = verify(source, 'bronze')
    geog = geo_from_bronze(source, manifest, boundary) if boundary else None
    report = {}
    months = Counter()
    meta = dict(bronze=source.name, bronze_sha256=sha, gate='requires_manual_review')
    with publish(target, 'source_audit', meta) as out:
        for r in manifest['resources']:
            if r['role'] not in ('crime', 'comparison'):
                continue
            ids, quality, points = Counter(), Counter(), Counter()
            lo, hi = {}, {}
            for batch in pq.ParquetFile(source / r['id'] / 'records.parquet').iter_batches():
                for row in batch.to_pylist():
                    ids[row['_cdmx_hash']] += 1
                    days = {}
                    for clock, default in [('open', 'fecha_inicio'), ('event', 'fecha_hecho')]:
                        day, status = parse_day(field(row, r, clock + '_day', default), r['date_formats'][clock])
                        days[clock] = day
                        quality[f'{clock}_{status}'] += 1
                        if day:
                            lo[clock] = min(lo.get(clock, day), day)
                            hi[clock] = max(hi.get(clock, day), day)
                    if all(days.values()):
                        lag = (days['open'] - days['event']).days
                        quality['negative_lag' if lag < 0 else 'lag_gt_365' if lag > 365 else 'lag_0_to_365'] += 1
                    sd = field(row, r, 'source_district', 'alcaldia_hecho')
                    cat = field(row, r, 'delito', 'delito')
                    month = days['open'].strftime('%Y-%m') if days['open'] else 'invalid'
                    status = 'not_checked'
                    if geog:
                        lon, lat, pd, status = geog.locate(field(row, r, 'lon', 'longitud'), field(row, r, 'lat', 'latitud'))
                        if pd:
                            points[(lon, lat)] += 1
                        for label, name in [('source', sd), ('catalog', field(row, r, 'catalog_district', 'alcaldia_catalogo'))]:
                            declared = geog.aliases.get(key(name))
                            quality[label + '_point_conflict'] += bool(declared and pd and declared != pd)
                    months[(r['id'], month, sd or '', cat or '', status)] += 1
            report[r['id']] = dict(parse=r['parse'], open_min=str(lo.get('open')), open_max=str(hi.get('open')),
                                   event_min=str(lo.get('event')), event_max=str(hi.get('event')), qc=dict(quality),
                                   identical_groups=sum(v > 1 for v in ids.values()),
                                   rows_in_identical_groups=sum(v for v in ids.values() if v > 1),
                                   identical_row_share=sum(v for v in ids.values() if v > 1) / max(sum(ids.values()), 1),
                                   top_repeated_points=[dict(lon=x, lat=y, count=n) for (x, y), n in points.most_common(20)])
        if not months:
            raise ValueError('No parsed records to audit')
        comparisons = []
        canon = [r for r in manifest['resources'] if r['role'] == 'crime']
        for alt in (r for r in manifest['resources'] if r['role'] == 'comparison' and r.get('compare_fields')):
            fields = alt['compare_fields']
            selected = set(alt.get('compare_resource_ids', [r['id'] for r in canon]))
            if not selected or not selected <= {r['id'] for r in canon}:
                raise ValueError('Comparison references noncanonical or missing resources')
            available = Counter()
            for r in canon:
                if r['id'] in selected:
                    available.update(multiset(source / r['id'] / 'records.parquet', fields))
            alternative = multiset(source / alt['id'] / 'records.parquet', fields)
            comparisons.append(dict(comparison=alt['id'], canonical=sorted(selected), fields=fields,
                                    common_rows=sum((available & alternative).values()),
                                    only_canonical=sum((available - alternative).values()),
                                    only_comparison=sum((alternative - available).values())))
        write_json(out / 'representation_comparisons.json', comparisons)
        pq.write_table(pa.Table.from_pylist([dict(resource_id=r, month=m, district=d, delito=c, point_status=p, rows=n)
                                           for (r, m, d, c, p), n in sorted(months.items())]), out / 'monthly_qc.parquet')
        write_json(out / 'qc.json', report)
        lines = [f'# FGJ source audit: {source.name}', '', f'Bronze manifest SHA-256: `{sha}`', '',
                 '**P0 requires manual approval. Observed date ranges do not establish complete coverage.**', '',
                 '| Resource | Parsed | Malformed | Opening range | Occurrence range | Identical rows (%) |',
                 '|---|---:|---:|---|---|---:|']
        for r, q in report.items():
            lines.append(f'| {r} | {q["parse"]["parsed"]} | {q["parse"]["malformed"]} | {q["open_min"]} → {q["open_max"]} | '
                         f'{q["event_min"]} → {q["event_max"]} | {100*q["identical_row_share"]:.2f} |')
        (out / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
