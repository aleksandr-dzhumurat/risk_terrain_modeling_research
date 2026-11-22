"""ST-SHN step 1: day × cell × channel tensor from crimes_clean.parquet (plan §3.3).

Reads data/lima/h3/res<R>/{crimes_clean.parquet, cells.parquet} (same res), writes into data/lima/h3/res<R>/stshn/:
  X_counts.npy uint16 [D, R, C], days.parquet, categories.json, report_tensor.json.

The exclude list (`stshn_exclude_categories`, default violencia_familiar) is applied HERE, not in prep,
so crimes_clean.parquet stays shared with the rest of the project (plan §3.2).
"""
from __future__ import annotations

import numpy as np
import polars as pl

from ..common import SILVER_DELITOS, cfg, date, day_calendar, day_splits, log, n_days, path
from . import save_json, spath
from .categories import CHANNELS, MODALIDAD_TO_CHANNEL


def silver_checks(exclude: list[str]) -> dict:
    """Plan §3.2 caveats, straight from silver (crimes_clean is already filtered to located events):
    (a) reports whose FIRST composition is excluded but that also carry a patrimonio composition
        (plan: if noticeable, fall back to the patrimonio composition — decision is manual);
    (b) estafa/extorsion reports: located share and stacked-coordinate share (phone/online offences
        may carry the reporter's address)."""
    raw = pl.read_parquet(SILVER_DELITOS / "anio=*" / "mes=*" / "part-0.parquet", hive_partitioning=True)
    raw = (raw.filter(pl.col("dia").is_not_null())
           .with_columns(date=pl.date("anio", "mes", "dia"))
           .filter(pl.col("date").is_between(date("data_start"), date("data_end"))))
    first = (raw.sort("id_tipo_hecho").group_by("id_dgc", maintain_order=True)
             .agg(pl.col("categoria", "modalidad_hecho", "tiene_ubicacion", "coord_apilada").first(),
                  has_patrimonio=pl.col("categoria").eq("patrimonio").any()))
    out: dict = {"reports_first_excluded_with_patrimonio":
                 int((first["categoria"].is_in(exclude) & first["has_patrimonio"]).sum())}
    m = first["modalidad_hecho"].is_in(["ESTAFA", "ESTAFA AGRAVADA", "EXTORSION", "EXTORSION AGRAVADA"])
    for name, sel in [("estafa_extorsion", m), ("other", ~m)]:
        g = first.filter(sel)
        out[f"{name}_reports"] = g.height
        out[f"{name}_located_share"] = round(float(g["tiene_ubicacion"].mean() or 0), 3)
        out[f"{name}_stacked_share"] = round(float(g["coord_apilada"].mean() or 0), 3)
    return out


def run() -> None:
    exclude = list(cfg()["stshn_exclude_categories"])
    cells = pl.read_parquet(path("cells.parquet"))["cell"].to_list()
    idx = {c: i for i, c in enumerate(cells)}

    ev = pl.read_parquet(path("crimes_clean.parquet"))
    by_cat = dict(ev.group_by("categoria").len().sort("len", descending=True).iter_rows())
    n_all = ev.height
    ev = ev.filter(~pl.col("categoria").is_in(exclude))
    n_excluded = n_all - ev.height

    ev = ev.with_columns(chan=pl.col("modalidad_hecho").replace_strict(
        MODALIDAD_TO_CHANNEL, default="otros", return_dtype=pl.String))
    inside = ev.filter(pl.col("cell").is_in(cells))

    d = (inside["date"] - date("data_start")).dt.total_days().to_numpy()
    r = inside["cell"].replace_strict(idx, return_dtype=pl.Int64).to_numpy()
    c = inside["chan"].replace_strict({ch: i for i, ch in enumerate(CHANNELS)}, return_dtype=pl.Int64).to_numpy()

    x = np.zeros((n_days(), len(cells), len(CHANNELS)), dtype=np.uint16)
    np.add.at(x, (d, r, c), 1)
    np.save(spath("X_counts.npy"), x)
    day_calendar().write_parquet(spath("days.parquet"))
    save_json({"channels": CHANNELS, "modalidad_to_channel": MODALIDAD_TO_CHANNEL,
               "exclude_categories": exclude, "excluded_events": n_excluded}, "categories.json")

    yany = x.sum(2) > 0
    splits = day_splits()
    pos = {"any": {k: round(float(yany[a:b].mean()), 4) for k, (a, b) in splits.items()}}
    for i, ch in enumerate(CHANNELS):
        pos[ch] = {k: round(float((x[a:b, :, i] > 0).mean()), 4) for k, (a, b) in splits.items()}

    report = {
        "cells": len(cells), "days": int(x.shape[0]), "channels": CHANNELS,
        "events_before_exclude": n_all, "events_excluded": int(n_excluded),
        "excluded_by_category": by_cat,
        "events_outside_cells": int(ev.height - inside.height),
        "events": int(x.sum()),
        "events_by_channel": {ch: int(x[:, :, i].sum()) for i, ch in enumerate(CHANNELS)},
        "otros_share_of_events": round(float(x[:, :, CHANNELS.index("otros")].sum() / max(x.sum(), 1)), 4),
        "cells_never_any_event": int((yany.sum(0) == 0).sum()),
        "positive_rate": pos,
        "silver_checks": silver_checks(exclude),
    }
    save_json(report, "report_tensor.json")
    log.info("stshn tensor: X[%d, %d, %d], %d events (excluded %d, outside cells %d), "
             "any-positive rate train %.3f / val %.3f / test %.3f, otros share %.3f",
             *x.shape, report["events"], n_excluded, report["events_outside_cells"],
             pos["any"]["train"], pos["any"]["val"], pos["any"]["test"], report["otros_share_of_events"])
