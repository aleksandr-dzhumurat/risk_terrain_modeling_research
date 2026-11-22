"""Build versioned research tensors from pinned Silver/Gold versions (§6.2, Queue 1).

Produces data/chicago/research/<dataset_version>/:
  manifest.json, days.parquet, area_index.parquet, crime_type_index.parquet,
  X.npy [day, area, dynamic], static_features.npy [area, static],
  Y_counts.npy [day, area, crime_type], observed_masks.npz,
  graph_static.npz (adjacency, POI similarity), graph_od_train.npz (fixed train-only OD),
  graph_od_rolling.npz (causal per-day OD windows 7/28; dense because stage-B models
  slice arbitrary days — a deviation from the parquet sketch, documented in the manifest).

Crime-type vocabulary uses train days only (>=100 events and >=30 positive days);
everything else maps to a single "other" channel. Unobserved mobility stays
masked, never zero demand. All graph windows exclude the forecast day.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import re
from pathlib import Path

import numpy as np
import polars as pl

from ..common import (DYNAMIC_FEATURES, N_AREAS, SIDES, SOURCES, digest, now,
                      research_dir, resolve_layer, write_json)

log = logging.getLogger("research.build")

MIN_TYPE_EVENTS = 100
MIN_TYPE_DAYS = 30
SUBCATEGORY_TOP = 40


def build_crime_vocab(train_events: pl.DataFrame,
                      min_events: int = MIN_TYPE_EVENTS, min_days: int = MIN_TYPE_DAYS):
    """Train-only category vocabulary; every type maps to itself or to `other`."""
    stats = (train_events.group_by("primary_type")
             .agg(events=pl.len(), positive_days=pl.col("event_date").n_unique())
             .sort("primary_type"))
    vocab = stats.filter((pl.col("events") >= min_events) & (pl.col("positive_days") >= min_days))
    names = sorted(vocab["primary_type"].to_list())
    channels = names + ["other"]
    other = len(channels) - 1
    mapping = {t: (names.index(t) if t in names else other)
               for t in stats["primary_type"].drop_nulls().to_list()}
    return channels, mapping, stats


def daily_crime(events: pl.DataFrame, days: list[dt.date]) -> np.ndarray:
    day_index = {d: i for i, d in enumerate(days)}
    counts = np.zeros((len(days), N_AREAS), np.int64)
    rows = (events.filter(pl.col("area").is_between(1, N_AREAS))
            .group_by("event_date", "area").agg(n=pl.len()))
    for day, area, n in rows.iter_rows():
        counts[day_index[dt.date.fromisoformat(str(day))], area - 1] = n
    return counts


def rides_matrices(rides: pl.DataFrame, days: list[dt.date]):
    """Per-(day, area, source, side) trips and observation masks; absent rows stay unobserved."""
    day_index = {d: i for i, d in enumerate(days)}
    cols, masks = {}, {}
    for source in SOURCES:
        for side in SIDES:
            x = np.zeros((len(days), N_AREAS), np.float64)
            rows = rides.filter((pl.col("source") == source) & (pl.col("side") == side))
            arr = rows.with_columns(pl.col("day").replace_strict(day_index, return_dtype=pl.Int64).alias("di"))
            for di, area, trips in arr.select("di", "area", "trips").iter_rows():
                x[di, area - 1] = trips
            cols[f"{source}_{'pickups' if side == 'pickup' else 'dropoffs'}"] = x
            masks[(source, side)] = x > 0
    source_day = np.zeros((len(days), len(SOURCES)), bool)
    for si, source in enumerate(SOURCES):
        for d in rides.filter(pl.col("source") == source)["day"].unique().to_list():
            if d in day_index:
                source_day[day_index[d], si] = True
    return cols, np.stack([masks[(s, sd)] for s in SOURCES for sd in SIDES], axis=-1), source_day


def od_tensor(od: pl.DataFrame, days: list[dt.date]) -> tuple[np.ndarray, np.ndarray]:
    """Raw per-day OD [day, source, origin, destination] and pair observation flags."""
    day_index = {d: i for i, d in enumerate(days)}
    flow = np.zeros((len(days), len(SOURCES), N_AREAS, N_AREAS), np.float64)
    observed = np.zeros_like(flow, dtype=bool)
    rows = od.filter(pl.col("origin").is_between(1, N_AREAS) &
                     pl.col("destination").is_between(1, N_AREAS) & (pl.col("trips") > 0))
    if rows.unique(["day", "source", "origin", "destination"]).height != rows.height:
        raise ValueError("duplicate OD keys")
    for day, source, o, d, trips in rows.iter_rows():
        si = SOURCES.index(source)
        flow[day_index[day], si, o - 1, d - 1] = trips
        observed[day_index[day], si, o - 1, d - 1] = True
    return flow, observed


def rolling_od(flow: np.ndarray, observed: np.ndarray, windows=(7, 28)):
    """Causal OD supports: every window for forecast day t uses only days < t.

    Flows are published counts, not true demand: pairs absent from disclosure
    keep their observation flags separate and are never claimed as zero demand.
    """
    D = flow.shape[0]
    ti = np.arange(D)
    cs = np.vstack([np.zeros((1,) + flow.shape[1:]), np.cumsum(flow, axis=0)])
    ob = np.vstack([np.zeros((1,) + observed.shape[1:], dtype=np.int32),
                    np.cumsum(observed.astype(np.int32), axis=0)])
    out = {}
    for w in windows:
        lo = np.maximum(0, ti - w)
        out[f"flow_{w}d"] = (cs[ti] - cs[lo]).astype(np.float32)
        out[f"obs_pair_days_{w}d"] = (ob[ti] - ob[lo]).astype(np.int16)
    # source-day observation counts per window (whole-city publication indicator)
    for w in windows:
        cov = np.zeros((D, len(SOURCES)), np.int16)
        for si in range(len(SOURCES)):
            any_pair = observed[:, si].any(axis=(1, 2))
            cc = np.r_[0, np.cumsum(any_pair)]
            cov[:, si] = (cc[ti] - cc[np.maximum(0, ti - w)]).astype(np.int16)
        out[f"source_obs_days_{w}d"] = cov
    return out


def static_features(areas: pl.DataFrame, poi_objects: pl.DataFrame, poi_area: pl.DataFrame):
    """Area_km2 + five POI groups + deterministic top subcategories (log1p), from pinned Silver."""
    from pipelines.chicago.constants import POI_KEYS

    rows = {r["area"]: {"area_km2": r["area_km2"]} for r in areas.iter_rows(named=True)}
    if poi_area["poi_total"].sum() != poi_objects.height:
        raise ValueError("POI totals do not reconcile with objects")
    for row in poi_area.iter_rows(named=True):
        for c in POI_KEYS:
            rows[row["area"]][f"poi_{c}"] = row[f"poi_{c}"]
        rows[row["area"]]["poi_total_per_km2"] = row["poi_total_per_km2"]
    sub = (poi_objects.group_by("category", "subcategory").agg(n=pl.len())
           .sort(["n", "category", "subcategory"], descending=[True, False, False]).head(SUBCATEGORY_TOP))
    names = ["area_km2"] + [f"poi_{c}" for c in POI_KEYS] + ["poi_total_per_km2"] \
        + [f"poi_sub_{re.sub(r'[^a-z0-9]+', '_', f'{c}_{s}').strip('_')}"
           for c, s, _ in sub.iter_rows()]
    for category, subcategory, _ in sub.iter_rows():
        name = f"poi_sub_{re.sub(r'[^a-z0-9]+', '_', f'{category}_{subcategory}').strip('_')}"
        cnt = (poi_objects.filter((pl.col("category") == category) &
                                 (pl.col("subcategory") == subcategory))
               .group_by("area").agg(n=pl.len()))
        for area, n in cnt.iter_rows():
            rows[area][name] = n
    mat = np.zeros((N_AREAS, len(names)), np.float64)
    for area, feats in rows.items():
        for j, name in enumerate(names):
            mat[area - 1, j] = feats.get(name, 0)
    return mat, names


def build(out: Path, silver_version: str | None, gold_version: str | None,
          dataset_version: str) -> dict:
    from pipelines.chicago.constants import POI_KEYS

    sv, sdir, sman = resolve_layer(out, "silver", silver_version)
    gv, gdir, gman = resolve_layer(out, "gold", gold_version)
    if gman.get("silver_version") not in (sv, None):
        raise ValueError(f"gold {gv} was built from silver {gman.get('silver_version')}, "
                         f"not the pinned {sv}")
    d = research_dir(out, dataset_version)
    if (d / "manifest.json").exists():
        raise ValueError(f"dataset version exists: {d}; choose a new --dataset-version")
    d.mkdir(parents=True)

    areas = pl.read_parquet(sdir / "areas.parquet").sort("area")
    if areas["area"].to_list() != list(range(1, N_AREAS + 1)):
        raise ValueError("expected areas 1..77")
    events = pl.read_parquet(sdir / "crime_events.parquet")
    rides = pl.read_parquet(sdir / "rides_area_day.parquet")
    od = pl.read_parquet(sdir / "od_area_day.parquet")
    poi_objects = pl.read_parquet(sdir / "poi_objects.parquet")
    poi_area = pl.read_parquet(sdir / "poi_area.parquet").sort("area")

    mt = pl.read_parquet(gdir / "model_table.parquet").sort("day", "area")
    splits = mt.group_by("day", "split").agg(n=pl.len()).sort("day")
    if splits["n"].unique().to_list() != [N_AREAS]:
        raise ValueError("gold grid broken")
    days = splits["day"].to_list()
    if days != [days[0] + dt.timedelta(days=i) for i in range(len(days))]:
        raise ValueError("gold days must be contiguous")
    split_of = dict(zip(splits["day"], splits["split"]))
    order = {"train": 0, "validation": 1, "test": 2}
    if [order[split_of[d]] for d in days] != sorted(order[split_of[d]] for d in days):
        raise ValueError("train/validation/test must be chronological")
    log.info("days=%d (%s..%s), gold=%s silver=%s", len(days), days[0], days[-1], gv, sv)

    train_days = [d for d in days if split_of[d] == "train"]
    train_events = events.filter(pl.col("event_date").is_in(train_days))
    channels, mapping, type_stats = build_crime_vocab(train_events)
    other = len(channels) - 1
    day_index = {d: i for i, d in enumerate(days)}
    y = np.zeros((len(days), N_AREAS, len(channels)), np.int32)
    rows = (events.filter(pl.col("area").is_between(1, N_AREAS))
            .with_columns(channel=pl.col("primary_type").replace_strict(
                mapping, default=None, return_dtype=pl.Int64).fill_null(other))
            .group_by("event_date", "area", "channel").agg(n=pl.len()))
    for day, area, channel, n in rows.iter_rows():
        y[day_index[dt.date.fromisoformat(str(day))], area - 1, channel] = n
    np.save(d / "Y_counts.npy", y)

    crime = daily_crime(events, days)
    if not np.array_equal(y.sum(axis=2), crime):
        raise ValueError("Y channel totals differ from total event counts")
    ride_cols, ride_observed, source_day = rides_matrices(rides, days)
    x = np.stack([crime.astype(np.float64)] +
                 [ride_cols[name] for name in DYNAMIC_FEATURES[1:]], axis=-1).astype(np.float32)
    if not np.array_equal(x[..., 0], crime):
        raise ValueError("X crime channel corrupted")
    np.save(d / "X.npy", x)
    np.savez_compressed(d / "observed_masks.npz", ride_observed=ride_observed,
                        source_day_observed=source_day)

    static, static_names = static_features(areas, poi_objects, poi_area)
    np.save(d / "static_features.npy", static.astype(np.float32))

    pl.DataFrame({"day_index": range(len(days)), "day": days,
                  "split": [split_of[d] for d in days]}).write_parquet(d / "days.parquet")
    areas.rename({"area": "area_id"}).with_row_index("area_index").write_parquet(d / "area_index.parquet")
    pl.DataFrame({"crime_type_id": range(len(channels)), "channel": channels,
                  "is_vocabulary": [c != "other" for c in channels]}).write_parquet(
        d / "crime_type_index.parquet")

    from pipelines.chicago.geography import adjacency
    boundaries = json.loads((out / "bronze/boundaries/community_areas.json").read_text())
    adj_df = adjacency(boundaries)
    adj = np.zeros((N_AREAS, N_AREAS), np.float32)
    for src, dst, _ in adj_df.iter_rows():
        adj[dst - 1, src - 1] = 1
    profile = np.log1p(static[:, [static_names.index(f"poi_{c}") for c in POI_KEYS]].astype(np.float64))
    norms = np.linalg.norm(profile, axis=1, keepdims=True)
    sim = (profile @ profile.T) / np.maximum(norms * norms.T, 1e-9)
    np.fill_diagonal(sim, 0)
    np.savez_compressed(d / "graph_static.npz", adjacency=adj, poi_similarity=sim.astype(np.float32))

    flow, observed = od_tensor(od, days)
    train_slice = slice(0, len(train_days))
    np.savez_compressed(d / "graph_od_train.npz",
        flow=flow[train_slice].sum(0).astype(np.float32),
        obs_days=observed[train_slice].sum(0).astype(np.int32))
    rolling = rolling_od(flow, observed)
    np.savez_compressed(d / "graph_od_rolling.npz", **rolling)

    artifacts = sorted(p.name for p in d.iterdir() if p.name != "manifest.json")
    sources = {"silver/" + p.name: digest(p) for p in sorted(sdir.glob("*.parquet"))}
    sources["gold/model_table.parquet"] = digest(gdir / "model_table.parquet")
    sources["bronze/boundaries/community_areas.json"] = digest(
        out / "bronze/boundaries/community_areas.json")
    manifest = {
        "dataset_version": dataset_version, "created_utc": now(),
        "silver_version": sv, "gold_version": gv, "gold_silver_version": gman.get("silver_version"),
        "window": [str(days[0]), str(days[-1])], "n_days": len(days), "n_areas": N_AREAS,
        "splits": {s: [str(min(d for d in days if split_of[d] == s)),
                       str(max(d for d in days if split_of[d] == s))]
                   for s in ("train", "validation", "test")},
        "dynamic_features": list(DYNAMIC_FEATURES),
        "static_features": static_names,
        "crime_types": {"channels": channels, "n_channels": len(channels),
            "thresholds": {"min_train_events": MIN_TYPE_EVENTS, "min_train_positive_days": MIN_TYPE_DAYS,
                            "vocabulary_split": "train only"},
            "mapping_train_types": mapping,
            "note": "types absent from train (including future unseen types) map to `other`"},
        "warmup": "forecast target day t needs the full window [t-L,t); the first L days of the "
                  "timeline are excluded as targets for every model at the same L",
        "mobility": "rides counts are published aggregates; unobserved (day, area, source, side) "
                    "cells are masked and never claimed as zero demand; taxi has no 2023 source",
        "graphs": {
            "adjacency": "directed shared-boundary rook adjacency, symmetric, no self loops",
            "poi_similarity": "cosine of log1p five-category POI profiles; zero diagonal",
            "od_fixed": "train-period published OD sums per source; taxi is all-zero in 2023",
            "od_rolling": "dense npz (deviation from the parquet sketch): flow_{7,28}d and "
                          "obs_pair_days_{7,28}d per [day, source, origin, destination], plus "
                          "source_obs_days_{7,28}d; all windows strictly before the as-of day"},
        "osm": "current snapshot; historical infrastructure look-ahead; keep no-POI controls",
        "crimes": "retrospective publications, not an operational as-of view",
        "sources": sources,
        "artifacts": {a: digest(d / a) for a in artifacts},
        "code_sha256": {p.name: digest(p) for p in (
             Path(__file__), Path(__file__).parent.parent / "common.py",
             Path(__file__).with_name("windows.py"))} | {
                 name: digest(Path(__file__).resolve().parents[3] / name) for name in (
                     "pipelines/chicago/constants.py", "pipelines/chicago/geography.py")},
    }
    write_json(d / "manifest.json", manifest)
    log.info("dataset %s: %d days, %d channels, artifacts=%d", dataset_version, len(days),
             len(channels), len(artifacts))
    return manifest
