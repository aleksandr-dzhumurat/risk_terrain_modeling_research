"""Step 2: crime events from silver → crimes_clean.parquet (one row per event, with H3 cell and slot index).

Silver already did the heavy cleaning: Lima only, stacked coordinates flagged (coord_apilada, a coordinate
shared by ≥10 reports) and tiene_ubicacion = own usable coordinate. Here:
  * one row per report (id_dgc), since silver's grain is report × offence;
  * reports without own coordinate are excluded from points (counted in the quality report by district);
  * near-duplicates (same day, turno, coordinate and category under different id_dgc) are dropped;
  * event time = event date + turno_hecho (not fecha_hora_registro, which is the report time).
"""
from __future__ import annotations

import h3
import polars as pl

from .common import SILVER_DELITOS, TURNOS, cfg, date, log, path, save_json, slots_per_day


def run() -> None:
    res, spd = cfg()["h3_res"], slots_per_day()
    raw = pl.read_parquet(SILVER_DELITOS / "anio=*" / "mes=*" / "part-0.parquet", hive_partitioning=True)
    reports = (
        raw.sort("id_tipo_hecho")                        # deterministic "first offence" per report
        .group_by("id_dgc", maintain_order=True)
        .agg(pl.col("anio", "mes", "dia", "turno_hecho", "distrito_hecho", "categoria",
                    "subtipo_hecho", "modalidad_hecho",
                    "latitud", "longitud", "tiene_ubicacion", "coord_apilada").first(),
             n_offences=pl.len())
        .with_columns(date=pl.date("anio", "mes", "dia"))
    )
    by_district = (reports.group_by("distrito_hecho")
                   .agg(n=pl.len(), located_share=pl.col("tiene_ubicacion").mean().round(3))
                   .sort("n", descending=True))

    ev = reports.filter("tiene_ubicacion", pl.col("turno_hecho").is_in(list(TURNOS)),
                        pl.col("date").is_between(date("data_start"), date("data_end")))
    n_located = ev.height
    ev = ev.unique(["date", "turno_hecho", "latitud", "longitud", "categoria"], keep="first", maintain_order=True)
    n_dupes = n_located - ev.height

    ev = ev.with_columns(
        slot_of_day=pl.col("turno_hecho").replace_strict(TURNOS, return_dtype=pl.Int8),
        cell=pl.Series([h3.latlng_to_cell(a, b, res) for a, b in zip(ev["latitud"], ev["longitud"])]),
    ).with_columns(
        t=((pl.col("date") - date("data_start")).dt.total_days() * spd + pl.col("slot_of_day")).cast(pl.Int32)
    )
    out = ev.select("id_dgc", "date", "slot_of_day", "t", "cell", "categoria", "subtipo_hecho",
                    "modalidad_hecho", "distrito_hecho", "latitud", "longitud", "n_offences")
    out.write_parquet(path("crimes_clean.parquet"))

    report = {
        "silver_rows": raw.height, "reports": reports.height,
        "reports_located": int(reports["tiene_ubicacion"].sum()),
        "reports_stacked_coord": int(reports["coord_apilada"].sum()),
        "events_in_range": n_located, "near_duplicates_dropped": n_dupes, "events": out.height,
        "cells_with_events": out["cell"].n_unique(),
        "events_per_slot_mean": round(out.height / out["t"].n_unique(), 1),
        "located_share_by_district": by_district.head(50).to_dicts(),
    }
    save_json(report, "report_prep.json")
    log.info("prep: %d reports → %d located events (%d near-duplicates dropped), %d cells, %.1f events/slot",
             reports.height, out.height, n_dupes, report["cells_with_events"], report["events_per_slot_mean"])
