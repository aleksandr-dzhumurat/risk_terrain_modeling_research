"""Retain source positions, separate clocks, and independent geography validity."""

from collections import Counter
from datetime import UTC, datetime
from functools import lru_cache
from zoneinfo import ZoneInfo

import h3
import pyarrow as pa
import pyarrow.parquet as pq

from .geography import boundaries, key
from .sources import canonical
from .versions import publish, verify, write_json

CDMX = ZoneInfo('America/Mexico_City')


@lru_cache(maxsize=65536)
def parse_day(text, fmt):
    if not text or not text.strip():
        return None, 'missing'
    try:
        return datetime.strptime(text.strip(), fmt).date(), 'valid'
    except ValueError:
        return None, 'invalid'


def parse_clock(day, text, fmt):
    if day is None:
        return None, 'no_date'
    if not text or not text.strip():
        return None, 'date_only'
    try:
        naive = datetime.combine(day, datetime.strptime(text.strip(), fmt).time())
    except ValueError:
        return None, 'invalid_time'
    candidates = {d for i in (0, 1) if (d := naive.replace(tzinfo=CDMX, fold=i).astimezone(UTC))
                  .astimezone(CDMX).replace(tzinfo=None) == naive}
    return (next(iter(candidates)), 'valid') if len(candidates) == 1 else (
        None, 'ambiguous' if candidates else 'nonexistent')


def field(row, spec, name, fallback):
    return row.get(spec.get('fields', {}).get(name, fallback))


def dates(row, spec, clock):
    default = 'inicio' if clock == 'open' else 'hecho'
    source = field(row, spec, clock + '_day', 'fecha_' + default)
    hour = field(row, spec, clock + '_hour', 'hora_' + default)
    day, quality = parse_day(source, spec['date_formats'][clock])
    for i, name in enumerate(('year', 'month', 'day')):
        column = spec.get('components', {}).get(clock, {}).get(name)
        if day and column and row.get(column, '').strip():
            try:
                agrees = int(row[column]) == (day.year, day.month, day.day)[i]
            except ValueError:
                agrees = False
            if not agrees:
                quality = 'component_conflict'
    ts, time_status = parse_clock(day, hour, spec.get('time_format', '%H:%M:%S'))
    return day, quality, ts, time_status


IDENTITY = [('resource_id', pa.string()), ('row_number', pa.int64())]
S = pa.string()
D = pa.date32()
TS = pa.timestamp('us', tz='UTC')
CRIMES = pa.schema(IDENTITY + [('row_hash', S), ('delito', S), ('source_category', S), ('category', S),
                              ('included', pa.bool_()), ('open_day', D), ('event_day', D), ('open_status', S),
                              ('event_status', S), ('open_ts', TS), ('event_ts', TS), ('open_time_status', S),
                              ('event_time_status', S), ('lag_days', pa.int32())])
GEO = pa.schema(IDENTITY + [('source_district', S), ('catalog_district', S), ('point_district', S),
                           ('source_district_raw', S), ('catalog_district_raw', S), ('lon', pa.float64()),
                           ('lat', pa.float64()), ('point_status', S), ('h3_8', S), ('h3_9', S),
                           ('point_source_conflict', pa.bool_()), ('point_catalog_conflict', pa.bool_())])
QC = pa.schema(IDENTITY + [('reasons', pa.list_(S))])


def geo_from_bronze(path, doc, plan):
    sources = [r for r in doc['resources'] if r['role'] == 'boundaries']
    if len(sources) != 1:
        raise ValueError('Exactly one pinned alcaldía boundary resource is required')
    return boundaries(path / sources[0]['id'] / 'source', plan['boundary'],
                      district_count=plan.get('fixture_district_count', 16) if plan.get('fixture_only') is True else 16)


def silver(bronze_path, target, plan, *, plan_sha256):
    doc, sha = verify(bronze_path, 'bronze')
    if (plan.get('approved_bronze_sha256') != sha or plan.get('approved_row_unit') != 'public_fgj_record'
            or not plan.get('approval_note')):
        raise ValueError('P0 approval must pin this Bronze manifest and confirm the public FGJ record unit')
    resources = canonical(doc['resources'])
    if any(r['parse']['malformed'] or r['parse']['fatal'] or r['parse'].get('expected_rows_mismatch') for r in resources):
        raise ValueError('Unresolved canonical CSV parse failures; see Bronze parse diagnostics')
    geog = geo_from_bronze(bronze_path, doc, plan)
    mapping = {key(name): category for name, category in plan['crime_mapping'].items()}
    if not mapping or len(mapping) != len(plan['crime_mapping']) or not all(
        name and (category is None or isinstance(category, str) and category.strip()) for name, category in mapping.items()
    ) or plan.get('unmapped') not in ('other', 'exclude'):
        raise ValueError('Explicit, unambiguous crime mapping and unmapped policy are required')
    qc = Counter()
    meta = dict(bronze=bronze_path.name, bronze_sha256=sha, approval_sha256=plan_sha256,
                fixture_only=plan.get('fixture_only') is True, counts=qc)
    with publish(target, 'silver', meta) as out:
        write_json(out / 'approved_plan.json', plan)
        pq.write_table(pa.Table.from_pylist(geog.rows), out / 'alcaldias.parquet')
        with (pq.ParquetWriter(out / 'crime_records.parquet', CRIMES) as crimes,
              pq.ParquetWriter(out / 'record_geography.parquet', GEO) as geography,
              pq.ParquetWriter(out / 'quarantine.parquet', QC) as quarantine):
            for r in resources:
                parquet = pq.ParquetFile(bronze_path / r['id'] / 'records.parquet')
                defaults = {'open_day': 'fecha_inicio', 'event_day': 'fecha_hecho', 'delito': 'delito'}
                if any(r.get('fields', {}).get(k, v) not in parquet.schema_arrow.names for k, v in defaults.items()):
                    raise ValueError(f'Missing pinned required fields: {r["id"]}')
                for batch in parquet.iter_batches(batch_size=8192):
                    a, b, c = [], [], []
                    for row in batch.to_pylist():
                        ident = dict(resource_id=r['id'], row_number=row['_cdmx_row'])
                        op, oq, ot, ots = dates(row, r, 'open')
                        ev, eq, et, ets = dates(row, r, 'event')
                        if r['representation'] == 'annual' and oq == 'valid' and op.year != r['year']:
                            raise ValueError(f'Annual resource contains opening dates outside declared year: {r["id"]}')
                        raw_type = field(row, r, 'delito', 'delito')
                        category = mapping.get(key(raw_type), 'other' if plan['unmapped'] == 'other' else None)
                        lag = (op - ev).days if op and ev else None
                        a.append(dict(ident, row_hash=row['_cdmx_hash'], delito=raw_type,
                                      source_category=field(row, r, 'category', 'categoria_delito'), category=category,
                                      included=category is not None, open_day=op, event_day=ev, open_status=oq,
                                      event_status=eq, open_ts=ot, event_ts=et, open_time_status=ots,
                                      event_time_status=ets, lag_days=lag))
                        source = field(row, r, 'source_district', 'alcaldia_hecho')
                        catalog = field(row, r, 'catalog_district', 'alcaldia_catalogo')
                        sd, cd = geog.aliases.get(key(source)), geog.aliases.get(key(catalog))
                        lon, lat, pd, point = geog.locate(field(row, r, 'lon', 'longitud'), field(row, r, 'lat', 'latitud'))
                        b.append(dict(ident, source_district=sd, catalog_district=cd, point_district=pd,
                                      source_district_raw=source, catalog_district_raw=catalog, lon=lon, lat=lat,
                                      point_status=point, h3_8=h3.latlng_to_cell(lat, lon, 8) if pd else None,
                                      h3_9=h3.latlng_to_cell(lat, lon, 9) if pd else None,
                                      point_source_conflict=bool(pd and sd and pd != sd),
                                      point_catalog_conflict=bool(pd and cd and pd != cd)))
                        reasons = [label for label, bad in [('excluded_universe', category is None),
                                   ('open_' + oq, oq != 'valid'), ('event_' + eq, eq != 'valid'),
                                   ('negative_lag', lag is not None and lag < 0), ('source_district_invalid', sd is None),
                                   ('point_' + point, pd is None)] if bad]
                        if reasons:
                            c.append(dict(ident, reasons=reasons))
                            qc.update(reasons)
                        qc['raw_records'] += 1
                        qc['selected_records'] += category is not None
                    for writer, rows, schema in [(crimes, a, CRIMES), (geography, b, GEO), (quarantine, c, QC)]:
                        writer.write_table(pa.Table.from_pylist(rows, schema=schema))
        write_json(out / 'coverage.json', qc)
