"""Shared helpers for Chicago research experiments (docs/chicago_graph_research.md §6.2).

Immutable inputs only: layers are resolved to pinned version directories and
validated against their manifests; mutable active symlinks are never read
inside one epoch. Metrics mirror the project's territorial PAI convention.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

from pipelines.chicago.constants import N_AREAS, US_HOLIDAYS
from .evaluation import evaluate, paired_delta

ROOT = Path(__file__).resolve().parents[2]
SOURCES = ("rideshare", "taxi")
SIDES = ("pickup", "dropoff")
DYNAMIC_FEATURES = ("crime_total", "rideshare_pickups", "rideshare_dropoffs",
                    "taxi_pickups", "taxi_dropoffs")
CALENDAR_NAMES = ([f"dow_{i}" for i in range(1, 8)] + [f"month_{m}" for m in range(1, 13)]
                  + ["is_weekend", "is_holiday", "doy_sin", "doy_cos"])


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def run_id() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(obj, indent=2, allow_nan=False, default=str) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def resolve_layer(out: Path, layer: str, version: str | None = None) -> tuple[str, Path, dict]:
    """Return (version, data_dir, manifest) of a validated immutable layer version.

    Without an explicit version the active pointer is resolved once to its
    version name, after which only the immutable versions/ path is used.
    """
    from pipelines.chicago.versions import current_version, validate_snapshot

    if version is None:
        version = current_version(out, layer)
    if version in (None, "unversioned"):
        raise ValueError(f"{layer} has no versioned build; build it first "
                         f"(uv run -m pipelines.chicago.etl --stage {layer} --version NAME)")
    directory = out / "versions" / layer / version
    manifest = validate_snapshot(directory)  # raises unless complete and unaltered
    if manifest.get("layer") != layer:
        raise ValueError(f"{directory} is a {manifest.get('layer')} version, not {layer}")
    return version, directory / "data", manifest


def research_dir(out: Path, dataset_version: str) -> Path:
    return out / "research" / dataset_version


def load_dataset(out: Path, dataset_version: str, verify: bool = True) -> dict:
    """Load and (by default) checksum-verify a research dataset built by datasets.build."""
    d = research_dir(out, dataset_version)
    manifest = json.loads((d / "manifest.json").read_text())
    if verify:
        for name, checksum in manifest["artifacts"].items():
            if digest(d / name) != checksum:
                raise ValueError(f"research artifact changed: {name}; rebuild dataset")
    days = pl.read_parquet(d / "days.parquet").sort("day_index")
    areas = pl.read_parquet(d / "area_index.parquet").sort("area_index")
    types = pl.read_parquet(d / "crime_type_index.parquet")
    masks = np.load(d / "observed_masks.npz")
    return {
        "dir": d, "manifest": manifest,
        "days": days, "areas": areas, "crime_types": types,
        "X": np.load(d / "X.npy"),
        "static": np.load(d / "static_features.npy"),
        "Y": np.load(d / "Y_counts.npy"),
        "ride_observed": masks["ride_observed"],
        "source_day_observed": masks["source_day_observed"],
        "adj": np.load(d / "graph_static.npz")["adjacency"],
        "poi_sim": np.load(d / "graph_static.npz")["poi_similarity"],
        "area_km2": areas["area_km2"].to_numpy().astype(np.float64),
    }


def calendar_matrix(days: list[dt.date]) -> np.ndarray:
    """Calendar features of the forecast day t, known in advance (Chicago ETL convention)."""
    holidays = {dt.date.fromisoformat(h) for h in US_HOLIDAYS}
    rows = []
    for day in days:
        doy = day.timetuple().tm_yday
        rows.append([*(day.weekday() + 1 == i for i in range(1, 8)),
                     *(day.month == m for m in range(1, 13)),
                     day.weekday() >= 6, day in holidays,
                     np.sin(doy * 2 * np.pi / 365.25), np.cos(doy * 2 * np.pi / 365.25)])
    return np.array(rows, dtype=np.float64)
