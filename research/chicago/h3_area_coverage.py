"""Describe annual crime occupancy on a fixed, pinned H3 research grid."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('data/chicago/research_h3/h3_res9_v1'))
    parser.add_argument('--out', type=Path, default=Path('data/chicago/reports/h3_area_coverage'))
    args = parser.parse_args()
    root = args.dataset.resolve()
    manifest = json.loads((root / 'manifest.json').read_text())
    for filename in ('crime_total.npy', 'hex_index.parquet', 'days.parquet'):
        actual = hashlib.sha256((root / filename).read_bytes()).hexdigest()
        if actual != manifest['artifacts'][filename]:
            raise ValueError(f'Dataset checksum mismatch: {filename}')
    gold = Path('data/chicago/versions/gold') / manifest['gold'] / 'data'
    areas = pl.read_parquet(gold / 'model_table.parquet').select('area').unique()
    # Names belong to the pinned Silver snapshot used to build this Gold.
    gm = json.loads((gold.parent / 'manifest.json').read_text())
    silver = gm.get('silver_version')
    if silver is None:
        raise ValueError('Gold manifest must identify its pinned Silver version')
    names = pl.read_parquet(Path('data/chicago/versions/silver') / silver / 'data/areas.parquet')
    areas = areas.join(names.select('area', 'name'), on='area', validate='1:1').sort('area')
    cells = pl.read_parquet(root / 'hex_index.parquet').sort('hex_index')
    days = pl.read_parquet(root / 'days.parquet').sort('day_index')
    y = np.load(root / 'crime_total.npy', allow_pickle=False)
    if y.shape != (len(days), len(cells)) or (y < 0).any():
        raise ValueError('Invalid crime tensor')
    years = days['day'].dt.year().to_numpy()
    rows, detail, annual = [], [], []
    for year in sorted(set(years)):
        block = y[years == year]
        counts = block.sum(axis=0, dtype=np.int64)
        positive = (block > 0).sum(axis=0)
        for area, name in areas.iter_rows():
            mask = cells['area'].to_numpy() == area
            c, p = counts[mask], positive[mask]
            n, events = len(c), int(c.sum())
            row = dict(year=int(year), area=area, name=name, days=len(block), hexes=n,
                       active_hexes=int((c > 0).sum()), empty_hexes=int((c == 0).sum()),
                       active_hex_pct=float(100 * (c > 0).mean()) if n else None,
                       crimes=events, crimes_per_hex=float(c.mean()) if n else None,
                       median_crimes_per_hex=float(np.median(c)) if n else None,
                       p25_crimes_per_hex=float(np.quantile(c, .25)) if n else None,
                       p75_crimes_per_hex=float(np.quantile(c, .75)) if n else None,
                       p90_crimes_per_hex=float(np.quantile(c, .90)) if n else None,
                       max_crimes_per_hex=int(c.max()) if n else None,
                       positive_hex_day_pct=float(100 * p.sum() / (n * len(block))) if n else None,
                       crimes_per_hex_day=float(events / (n * len(block))) if n else None)
            rows.append(row)
        for cell, area, count, pos in zip(cells['h3_cell'], cells['area'], counts, positive):
            detail.append(dict(year=int(year), area=area, h3_cell=cell, crimes=int(count),
                               positive_days=int(pos), days=len(block)))
        annual.append(dict(year=int(year), days=len(block), hexes=len(cells),
                           active_hexes=int((counts > 0).sum()), crimes=int(counts.sum()),
                           crimes_per_hex=float(counts.mean()),
                           positive_hex_day_pct=float(100 * (block > 0).mean())))
    table = pl.DataFrame(rows).sort('year', 'area')
    assert table['crimes'].sum() == int(y.sum())
    assert all(table.filter(pl.col('year') == yr)['hexes'].sum() == len(cells) for yr in set(years))
    args.out.mkdir(parents=True, exist_ok=True)
    table.write_csv(args.out / 'year_area.csv')
    table.write_parquet(args.out / 'year_area.parquet')
    pl.DataFrame(detail).sort('year', 'area', 'h3_cell').write_csv(args.out / 'year_area_hex.csv')
    pl.DataFrame(annual).write_csv(args.out / 'year_city.csv')
    lines = ['# Наполненность H3 по годам и районам', '',
             f'Источник: `{root}`; Gold `{manifest["gold"]}`, Silver `{silver}`.',
             'SHA-256 манифеста: `' + hashlib.sha256((root / 'manifest.json').read_bytes()).hexdigest() + '`.', '',
             'Фиксированная исследовательская сетка H3 res9: ≥30 событий в train‑2023. '
             'Это не все геометрические гексы города. Принадлежность гекса району зафиксирована '
             'по большинству его train-событий; пограничные гексы целиком относятся к одному району. '
             'Район — community area, а не полицейский округ. Учитываются события внутри выбранной '
             'сетки, включая все дни года без исключения L28 warmup. Поездки в этой таблице не считаются.', '',
             'Активный гекс имеет ≥1 преступление за год. Среднее и медиана включают пустые гексы. '
             'Доля положительных гексо-дней — доля пар «гекс × день» с ≥1 событием; '
             'это более строгая мера разреженности, чем годовая активность.', '',
             'Полные показатели и квартильные значения: `year_area.csv` / `year_area.parquet`. '
             'Детализация каждого гекса: `year_area_hex.csv`. Городские итоги: `year_city.csv`.', '']
    for year in sorted(set(years)):
        lines += [f'## {year}', '', '| Район | Название | Гексы | Активные | Преступления | Среднее/гекс | Медиана/гекс | Положительные гексо-дни, % |',
                  '|---:|---|---:|---:|---:|---:|---:|---:|']
        for r in table.filter(pl.col('year') == year).iter_rows(named=True):
            fmt = lambda key: '—' if r[key] is None else f'{r[key]:.2f}'
            lines.append(f'| {r["area"]} | {r["name"]} | {r["hexes"]} | {r["active_hexes"]} | {r["crimes"]} | {fmt("crimes_per_hex")} | {fmt("median_crimes_per_hex")} | {fmt("positive_hex_day_pct")} |')
        lines.append('')
    (args.out / 'report.md').write_text('\n'.join(lines))
    print(pl.DataFrame(annual))
    print(f'Wrote {len(table)} area-year rows to {args.out}')


if __name__ == '__main__':
    main()
