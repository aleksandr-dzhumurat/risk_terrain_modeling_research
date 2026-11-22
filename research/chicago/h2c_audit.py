"""Local H2c audit of versioned district aggregates; no model fitting."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl

from .common import SIDES, SOURCES, digest, write_json
from .datasets.h3 import verify


def prior_cumsum(x, width):
    """Compute [max(0,t-width),t) without reading target day t."""
    prefix = np.empty_like(x, dtype=np.int32)
    prefix[0] = 0
    np.cumsum(x[:-1], axis=0, dtype=np.int32, out=prefix[1:])
    result = prefix.copy()
    result[width:] -= prefix[:-width]
    return result


def count_grid(frame, columns, shape):
    grid = np.zeros(shape, np.int32)
    key = tuple(frame[c].to_numpy() for c in columns)
    grid[key] = frame["trips"].to_numpy()
    if np.count_nonzero(grid) != len(frame):
        raise ValueError("duplicate keys or nonpositive/overflowed counts")
    return grid


def audit(out, report):
    hdir, rdir = out / "research_h3/h3_res9_v1", out / "research/v1"
    h, r = verify(hdir), json.loads((rdir / "manifest.json").read_text())
    gold = out / "versions/gold" / h["gold"] / "manifest.json"
    silver_id = json.loads(gold.read_text())["silver_version"]
    if silver_id != r["silver_version"]:
        raise ValueError("H3 Gold and district research use different Silver versions")
    sdir = out / "versions/silver" / silver_id
    files = [hdir / "manifest.json", rdir / "manifest.json", gold, sdir / "manifest.json"]
    for base, checksums, names in (
        (rdir, r["artifacts"], ("days.parquet", "area_index.parquet", "X.npy", "observed_masks.npz",
                                "graph_od_train.npz", "graph_od_rolling.npz")),
        (sdir / "data", {k.removeprefix("silver/"): v for k, v in r["sources"].items() if k.startswith("silver/")},
         ("rides_area_day.parquet", "od_area_day.parquet")),
    ):
        for name in names:
            p = base / name
            if digest(p) != checksums[name]:
                raise ValueError(f"checksum mismatch: {p}")
            files.append(p)
    days = pl.read_parquet(hdir / "days.parquet").sort("day_index")
    if not days.equals(pl.read_parquet(rdir / "days.parquet").sort("day_index")):
        raise ValueError("H3 and district calendars differ")
    day0 = days["day"].min()
    D = len(days)
    np.testing.assert_array_equal((days["day"].to_numpy() - np.datetime64(day0)).astype(int), np.arange(D))
    areas = pl.read_parquet(rdir / "area_index.parquet").sort("area_index")
    np.testing.assert_array_equal(areas["area_index"].to_numpy(), np.arange(77))
    np.testing.assert_array_equal(areas["area_id"].to_numpy(), np.arange(1, 78))
    hexes = pl.read_parquet(hdir / "hex_index.parquet").sort("hex_index")
    if hexes["area"].null_count() or not hexes["area"].is_between(1, 77).all():
        raise ValueError("invalid H3-to-district mapping")
    np.testing.assert_array_equal(hexes["hex_index"].to_numpy(), np.arange(len(hexes)))
    incidence = hexes.select("hex_index", "h3_cell", pl.col("area").alias("area_id"), "area_purity")

    def source_rows(name, keys):
        df = pl.read_parquet(sdir / "data" / name)
        if any(df.null_count().row(0)) or not set(df["source"].unique()) <= set(SOURCES):
            raise ValueError(f"null or unknown source in {name}")
        if not (df["trips"] > 0).all() or not (df["trips"] <= np.iinfo(np.int32).max).all():
            raise ValueError(f"zero/invalid counts in {name}; audit mask rule must be reviewed")
        if not df["day"].is_between(day0, days["day"].max()).all():
            raise ValueError(f"out-of-range dates in {name}")
        if not all(df[k].is_between(1, 77).all() for k in keys):
            raise ValueError(f"out-of-range districts in {name}")
        return df.with_columns((pl.col("day") - day0).dt.total_days().alias("di"),
                               *[(pl.col(k) - 1).alias(k) for k in keys])

    od = source_rows("od_area_day.parquet", ("origin", "destination"))
    rides = source_rows("rides_area_day.parquet", ("area",))
    if not set(rides["side"].unique()) <= set(SIDES):
        raise ValueError("unknown pickup/dropoff side")
    train = days["split"].to_numpy() == "train"
    records = []
    x = np.load(rdir / "X.npy", mmap_mode="r", allow_pickle=False)
    with np.load(rdir / "graph_od_train.npz", allow_pickle=False) as fixed, \
         np.load(rdir / "graph_od_rolling.npz", allow_pickle=False) as rolling, \
         np.load(rdir / "observed_masks.npz", allow_pickle=False) as masks:
        flow = np.stack([count_grid(od.filter(pl.col("source") == s), ("di", "origin", "destination"),
                                    (D, 77, 77)) for s in SOURCES], axis=1)
        present = flow > 0
        np.testing.assert_array_equal(flow[train].sum(0), fixed["flow"])
        np.testing.assert_array_equal(present[train].sum(0), fixed["obs_days"])
        od_day = present.any(axis=(2, 3))
        # Counts of each pair across all pinned days must fit the audit's prefix dtype.
        if flow.sum(0, dtype=np.int64).max() > np.iinfo(np.int32).max:
            raise ValueError("OD prefix sum would overflow")
        metrics = {"od_pairs": present.sum(axis=(2, 3)), "published_od_trips": flow.sum(axis=(2, 3))}
        for w in (7, 28):
            np.testing.assert_array_equal(prior_cumsum(flow, w), rolling[f"flow_{w}d"])
            obs = prior_cumsum(present, w)
            np.testing.assert_array_equal(obs, rolling[f"obs_pair_days_{w}d"])
            np.testing.assert_array_equal(prior_cumsum(od_day, w), rolling[f"source_obs_days_{w}d"])
            metrics[f"od_pairs_prior_{w}d"] = (obs > 0).sum(axis=(2, 3))
            metrics[f"od_source_days_prior_{w}d"] = prior_cumsum(od_day, w)
        ride_mask = masks["ride_observed"]
        for si, s in enumerate(SOURCES):
            sides = {}
            for sj, side in enumerate(SIDES):
                a = rides.filter((pl.col("source") == s) & (pl.col("side") == side))
                g = count_grid(a, ("di", "area"), (D, 77))
                np.testing.assert_array_equal(g, x[..., 1 + si * 2 + sj])
                np.testing.assert_array_equal(g > 0, ride_mask[..., si * 2 + sj])
                sides[f"{side}_areas"] = (g > 0).sum(1)
            records.append(days.with_columns(pl.lit(s).alias("source"),
                *[pl.Series(k, v[:, si]) for k, v in metrics.items()], *[pl.Series(k, v) for k, v in sides.items()]))
    daily = pl.concat(records)
    coverage = daily.group_by("split", "source").agg(
        pl.len().alias("days"), (pl.col("od_pairs") > 0).sum().alias("od_days"),
        pl.col("od_pairs").sum().alias("observed_pair_days"),
        pl.col("pickup_areas").sum().alias("observed_pickup_area_days"),
        pl.col("dropoff_areas").sum().alias("observed_dropoff_area_days"),
        (pl.col("od_source_days_prior_7d") == 7).sum().alias("full_prior_7d"),
        (pl.col("od_source_days_prior_28d") == 28).sum().alias("full_prior_28d"),
    ).sort("split", "source")
    report.mkdir(parents=True, exist_ok=True)
    daily.write_csv(report / "daily_coverage.csv")
    coverage.write_csv(report / "coverage_by_split.csv")
    incidence.write_parquet(report / "incidence.parquet")
    write_json(report / "manifest.json", {"sha256": {str(p.relative_to(out)): digest(p) for p in files},
        "audit_code_sha256": digest(Path(__file__)), "silver_version": silver_id, "gold_version": h["gold"],
        "districts_without_hexes": sorted(set(range(1, 78)) - set(hexes["area"])),
        "hexes_purity_below_half": hexes.filter(pl.col("area_purity") < .5).height,
        "rolling_parity": "all dates, [max(0,t-w),t), w=7/28", "has_publication_timestamp": False,
        "c4_exact_pair_mask_topology_rewire": False, "training_run": False})
    print(coverage)
    print("Verified pinned inputs, masks and strictly prior OD on all dates.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/chicago"))
    p.add_argument("--report", type=Path, default=Path("data/chicago/reports/geo_h3_h2c_audit"))
    a = p.parse_args()
    audit(a.out, a.report)
