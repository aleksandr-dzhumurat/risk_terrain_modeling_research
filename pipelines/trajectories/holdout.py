"""Publish a prospective chronological train/calibration/test split of pinned trips."""

import argparse
import datetime as dt
import json
import tempfile
from pathlib import Path

import polars as pl

from .etl import DEFAULT_ROOT, REGIONS, _files, _sha256, verify_layer


DAY = 86400
SILVER_VERSION = "v1"
ROAD_VERSION = "v2"


def assign(trips):
    if trips["trajectory_id"].null_count() or trips["trajectory_id"].n_unique() != trips.height:
        raise ValueError("Expected unique, non-null trajectory IDs")
    if trips.filter(pl.col("start").is_null() | pl.col("end").is_null() | (pl.col("end") < pl.col("start"))).height:
        raise ValueError("Invalid trip time interval")
    days = sorted((trips["start"] // DAY).unique().to_list())
    if len(days) < 5:
        raise ValueError("At least five occupied UTC start days are required")
    first, second = (days[len(days) * p // 10] * DAY for p in (6, 8))
    start, end = pl.col("start"), pl.col("end")
    groups = {
        "train": end < first,
        "calibration": (start >= first) & (end < second),
        "test": start >= second,
        "excluded_boundary": ((start < first) & (end >= first)) | ((start < second) & (end >= second)),
    }
    partitions = {name: trips.filter(expr).sort("trajectory_id") for name, expr in groups.items()}
    if any(partitions[name].is_empty() for name in ("train", "calibration", "test")) or sum(
        part.height for part in partitions.values()
    ) != trips.height:
        raise ValueError("Empty or incomplete chronological partition")
    return partitions, [first, second]


def build(root, region, target):
    if region not in REGIONS:
        raise ValueError("Unknown region")
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    base = root / "versions"
    layers = {stage: (SILVER_VERSION, base / SILVER_VERSION / stage / region) for stage in ("silver", "gold")}
    layers["road_gold"] = (ROAD_VERSION, base / ROAD_VERSION / "road_gold" / region)
    docs = {stage: verify_layer(path, stage=stage, region=region, version=version)
            for stage, (version, path) in layers.items()}
    hashes = {stage: _sha256(path / "manifest.json") for stage, (_, path) in layers.items()}
    road = docs["road_gold"]
    if (road.get("input_version") != SILVER_VERSION or docs["gold"]["input"]["manifest_sha256"] != hashes["silver"]
            or any(road["inputs"][f"{k}_manifest_sha256"] != hashes[k] for k in ("silver", "gold"))):
        raise ValueError("Inconsistent Silver/Gold/Road Gold lineage")
    silver = layers["silver"][1]
    trips = pl.concat([pl.read_parquet(path, columns=["trajectory_id", "timestamps"]).select(
        "trajectory_id", pl.col("timestamps").list.first().alias("start"),
        pl.col("timestamps").list.last().alias("end")) for path in sorted(silver.glob("part_*.parquet"))])
    if any(docs[stage]["counts"]["trips"] != trips.height for stage in layers):
        raise ValueError("Trip counts differ between pinned layers")
    partitions, boundaries = assign(trips)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".holdout-", dir=target.parent) as tmp:
        out = Path(tmp) / "output"
        out.mkdir()
        for name, part in partitions.items():
            part.select("trajectory_id").write_parquet(out / f"{name}.parquet")
        manifest = {
            "schema_version": 1, "region": region, "policy": "prospective_chronological_utc_v1",
            "cutoffs_utc": [dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat() for t in boundaries],
            "counts": {name: part.height for name, part in partitions.items()},
            "inputs": {name: {"version": version, "manifest_sha256": hashes[name]}
                       for name, (version, _) in layers.items()},
            "code_sha256": _sha256(Path(__file__)), "files": _files(out),
        }
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        out.rename(target)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--region", choices=REGIONS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.root, args.region, args.out)
    print("HOLDOUT_DONE", args.region, result["counts"], result["cutoffs_utc"], flush=True)


if __name__ == "__main__":
    main()
