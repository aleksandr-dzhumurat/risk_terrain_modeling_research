"""Shared config, paths and helpers for the H3 crime-forecast pipeline."""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
from functools import cache
from pathlib import Path

import h3
import numpy as np
import polars as pl
import scipy.sparse as sp
import yaml

PKG = Path(__file__).resolve().parent
ROOT = PKG.parent
SILVER_DELITOS = ROOT / "data" / "lima" / "silver" / "delitos"
OSM_BRONZE = ROOT / "data" / "lima" / "bronze" / "osm"

TURNOS = {"madrugada": 0, "mañana": 1, "tarde": 2, "noche": 3}   # 6 h slots of the day

log = logging.getLogger("crime_h3")


@cache
def cfg() -> dict:
    c = yaml.safe_load((PKG / "config.yaml").read_text())
    if r := os.environ.get("H3_RES"):       # run any stage at another resolution without editing the yaml
        c["h3_res"] = int(r)
    return c


def out_dir() -> Path:
    d = ROOT / "data" / "lima" / "h3" / f"res{cfg()['h3_res']}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def path(name: str) -> Path:
    return out_dir() / name


def osm_pbf() -> Path:
    snaps = sorted(OSM_BRONZE.glob("snapshot=*/lima.osm.pbf"))
    if not snaps:
        raise SystemExit("No OSM extract: run `uv run -m pipelines.lima.sidpol --stage osm` first")
    return snaps[-1]


def save_json(obj, name: str) -> None:
    path(name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))


# ---------- time slots ----------

def slots_per_day() -> int:
    return 24 // cfg()["slot_hours"]


def date(key: str) -> dt.date:
    return dt.date.fromisoformat(cfg()[key])


def slot_index(d: dt.date, slot_of_day: int = 0) -> int:
    """Index of a (date, slot-of-day) pair in the panel; slot 0 = data_start madrugada."""
    return (d - date("data_start")).days * slots_per_day() + slot_of_day


def n_slots() -> int:
    return slot_index(date("data_end")) + slots_per_day()


def split_ranges() -> dict[str, tuple[int, int]]:
    """Half-open slot ranges [a, b) for train / val / test targets (plan §9.1, time split with gaps)."""
    c, g = cfg(), dt.timedelta(days=cfg()["gap_days"])
    train_a = slot_index(date("data_start") + dt.timedelta(days=c["warmup_days"]))
    train_b = slot_index(date("train_end") + dt.timedelta(days=1))
    val_a = slot_index(date("train_end") + dt.timedelta(days=1) + g)
    val_b = slot_index(date("val_end") + dt.timedelta(days=1))
    test_a = slot_index(date("val_end") + dt.timedelta(days=1) + g)
    return {"train": (train_a, train_b), "val": (val_a, val_b), "test": (test_a, n_slots())}


# ---------- day level (ST-SHN, docs/archive/st_shn_implementation_plan.md §3.4) ----------

def n_days() -> int:
    """Number of days in the daily tensor (data_start .. data_end inclusive)."""
    return (date("data_end") - date("data_start")).days + 1


def day_splits() -> dict[str, tuple[int, int]]:
    """Half-open day ranges [a, b) for train / val / test targets: same dates as split_ranges(), unit = day."""
    c = cfg()
    train_a = c["warmup_days"]
    train_b = (date("train_end") - date("data_start")).days + 1
    val_a = train_b + c["gap_days"]
    val_b = (date("val_end") - date("data_start")).days + 1
    test_a = val_b + c["gap_days"]
    return {"train": (train_a, train_b), "val": (val_a, val_b), "test": (test_a, n_days())}


def day_calendar() -> pl.DataFrame:
    """One row per day: date, dow (0 = Monday), holiday, payday (ST-SHN days.parquet)."""
    days = [date("data_start") + dt.timedelta(days=i) for i in range(n_days())]
    last_dom = pl.col("date").dt.month_end().dt.day()
    return pl.DataFrame({"date": days}).with_columns(
        dow=pl.col("date").dt.weekday().cast(pl.Int8) - 1,
        is_holiday=pl.col("date").is_in(PE_HOLIDAYS_2026),
        is_payday=(pl.col("date").dt.day() == 15) | (pl.col("date").dt.day() == last_dom),
    )


def slot_calendar() -> pl.DataFrame:
    """One row per panel slot: date, slot_of_day, dow, calendar flags."""
    spd = slots_per_day()
    t = np.arange(n_slots())
    days = [date("data_start") + dt.timedelta(days=int(i)) for i in t // spd]
    df = pl.DataFrame({"t": t, "date": days, "slot_of_day": (t % spd).astype(np.int8)})
    last_dom = pl.col("date").dt.month_end().dt.day()
    return df.with_columns(
        dow=pl.col("date").dt.weekday().cast(pl.Int8) - 1,          # 0 = Monday
        month=pl.col("date").dt.month().cast(pl.Int8),
        is_holiday=pl.col("date").is_in(PE_HOLIDAYS_2026),
        # pay days in Peru: 15th and last day of month (plan §6.2)
        is_payday=(pl.col("date").dt.day() == 15) | (pl.col("date").dt.day() == last_dom),
    )


PE_HOLIDAYS_2026 = [dt.date(2026, m, d) for m, d in [
    (1, 1), (4, 2), (4, 3), (5, 1), (6, 7), (6, 29), (7, 23), (7, 28), (7, 29),
    (8, 6), (8, 30), (10, 8), (11, 1), (12, 8), (12, 9), (12, 25)]]


# ---------- cells / graph ----------

def load_cells() -> pl.DataFrame:
    p = path("cells.parquet")
    if not p.exists():
        raise SystemExit("No cells: run `uv run -m crime_h3.run --stage cells` first")
    return pl.read_parquet(p)


def kring_matrix(cells: list[str], k: int, include_self: bool = True) -> sp.csr_matrix:
    """Sparse 0/1 matrix A_k[i, j] = 1 if cell j is within grid distance k of cell i (both in `cells`)."""
    idx = {c: i for i, c in enumerate(cells)}
    rows, cols = [], []
    for i, c in enumerate(cells):
        for n in h3.grid_disk(c, k):
            j = idx.get(n)
            if j is not None and (include_self or j != i):
                rows.append(i)
                cols.append(j)
    n = len(cells)
    return sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))


def row_normalize(a: sp.spmatrix) -> sp.csr_matrix:
    d = np.asarray(a.sum(1)).ravel()
    d[d == 0] = 1
    return (sp.diags(1 / d) @ a).tocsr()


def setup_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
