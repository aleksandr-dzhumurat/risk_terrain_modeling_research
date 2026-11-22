"""Build versioned Bronze, Silver and Gold datasets for trajectory modeling."""

import argparse
import datetime as dt
import hashlib
import json
import re
import tempfile
from collections import Counter
from collections.abc import Iterable
from itertools import batched
from pathlib import Path
from urllib.parse import urlsplit
from zipfile import BadZipFile

import h3
import polars as pl
import requests

from . import records, sources
from .config import GOLD_CONTRACT

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "trajectories"
REGIONS = ("porto", "beijing")
STAGES = ("bronze", "silver", "gold")
MANIFEST = "manifest.json"
SCHEMA_VERSION = 1


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _files(folder: Path) -> dict[str, str]:
    return {p.name: _sha256(p) for p in sorted(folder.iterdir()) if p.is_file() and p.name != MANIFEST}


def verify_layer(folder: Path, *, stage: str, region: str, version: str) -> dict:
    """Check that a pinned layer exists and has not changed since publication."""
    path = folder / MANIFEST
    manifest = json.loads(path.read_text(encoding="utf-8"))
    expected = {"stage": stage, "region": region, "version": version, "schema_version": SCHEMA_VERSION}
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError(f"incompatible layer manifest: {path}")
    if not manifest.get("files") or _files(folder) != manifest["files"]:
        raise ValueError(f"layer files differ from manifest: {folder}")
    return manifest


def _parquet_parts(rows: Iterable[dict], out: Path, schema: dict, prefix: str, rows_per_part: int) -> int:
    total = 0
    for i, batch in enumerate(batched(rows, rows_per_part)):
        pl.from_dicts(batch, schema=schema).write_parquet(out / f"{prefix}_{i:04d}.parquet")
        total += len(batch)
    if not total:
        raise ValueError("no usable trajectories; no layer was published")
    return total


def _silver(parent: Path, region: str, counts: Counter) -> Iterable[dict]:
    if region == "porto":
        yield from records.porto_trips(parent / "train.csv", counts)
    else:
        for file in sorted(parent.glob("*.txt")):
            yield from records.beijing_trips(file, counts)


def _gold(parent: Path, counts: Counter) -> Iterable[dict]:
    for part in sorted(parent.glob("part_*.parquet"), key=lambda path: int(path.stem.split("_")[-1])):
        for row in pl.read_parquet(part).iter_rows(named=True):
            if row["n_points"] > records.MAX_SEQ_LEN - 2:
                counts["truncated_trips"] += 1
            yield records.tokenize_trip(row)


def build_layer(root: Path, version: str, region: str, stage: str, *, source: Path | None = None,
                url: str | None = None, rows_per_part: int = 2048) -> Path:
    """Build one layer for one region. Publish only after artifacts and manifest are complete."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}", version):
        raise ValueError("invalid version: expected 1–64 letters, digits, dots, underscores or hyphens")
    if region not in REGIONS or stage not in STAGES or rows_per_part < 1:
        raise ValueError("invalid region, stage or rows-per-part")
    if stage == "bronze" and (source is None) == (url is None):
        raise ValueError("Bronze requires exactly one of --source or --url")
    if stage != "bronze" and (source is not None or url is not None):
        raise ValueError("--source and --url are only used by Bronze")

    base = root.resolve() / "versions" / version
    target = base / stage / region
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"layer already exists: {target}; choose a new version or run the next stage")
    manifest = {"schema_version": SCHEMA_VERSION, "stage": stage, "region": region, "version": version,
                "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "code_sha256": {p.name: _sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))}}
    if stage != "bronze":
        previous_stage = STAGES[STAGES.index(stage) - 1]
        parent = base / previous_stage / region
        verify_layer(parent, stage=previous_stage, region=region, version=version)
        manifest["input"] = {"stage": previous_stage, "manifest_sha256": _sha256(parent / MANIFEST)}

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{region}-", dir=target.parent) as work:
        staging = Path(work) / "output"
        staging.mkdir()
        counts = Counter()
        if stage == "bronze":
            if url is not None:
                source = Path(work) / "source.zip"
                sources.download(url, source)
                # Do not persist a query string or credentials from a signed URL.
                manifest["source"] = {"kind": "https", "host": urlsplit(url).hostname}
            else:
                manifest["source"] = {"kind": "local", "name": source.name}
            if source.is_file():
                manifest["source"]["sha256"] = _sha256(source)
            sources.ingest(region, source, staging)
            counts["source_files"] = len(list(staging.iterdir()))
        elif stage == "silver":
            counts["trips"] = _parquet_parts(_silver(parent, region, counts), staging,
                                             records.SILVER_SCHEMA, "part", rows_per_part)
            manifest["settings"] = {"min_trip_points": records.MIN_POINTS, "max_speed_kmh": records.MAX_SPEED_KMH,
                                    "porto_interval_seconds": records.PORTO_INTERVAL,
                                    "beijing_trip_gap_seconds": records.TRIP_GAP_SECONDS,
                                    "beijing_source_timezone": "+08:00", "timestamp_unit": "unix_seconds",
                                    "rows_per_part": rows_per_part}
        else:
            counts["trips"] = _parquet_parts(_gold(parent, counts), staging,
                                             records.GOLD_SCHEMA, "shard", rows_per_part)
            manifest["settings"] = {**GOLD_CONTRACT, "h3_library": h3.__version__,
                                    "rows_per_part": rows_per_part}
        manifest["counts"] = dict(counts)
        manifest["files"] = _files(staging)
        (staging / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        staging.rename(target)
    return target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=(*STAGES, "all"), required=True)
    parser.add_argument("--region", choices=REGIONS, required=True)
    parser.add_argument("--version", required=True, help="immutable dataset version")
    parser.add_argument("--out", type=Path, default=DEFAULT_ROOT, help="root of trajectory data")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source", type=Path, help="local CSV, ZIP or T-Drive directory (Bronze/all)")
    inputs.add_argument("--url", help="public HTTPS ZIP URL (Bronze/all)")
    parser.add_argument("--rows-per-part", type=int, default=2048, help="maximum rows per Parquet file")
    args = parser.parse_args(argv)
    if args.stage in {"silver", "gold"} and (args.source is not None or args.url is not None):
        parser.error("--source and --url are only used by Bronze/all")
    stages = STAGES if args.stage == "all" else (args.stage,)
    try:
        for stage in stages:
            path = build_layer(args.out, args.version, args.region, stage,
                               source=args.source if stage == "bronze" else None,
                               url=args.url if stage == "bronze" else None, rows_per_part=args.rows_per_part)
            print(f"{stage}/{args.region}: {path}", flush=True)
    except (ValueError, OSError, BadZipFile, requests.RequestException) as exc:
        # A RequestException may contain the full download URL, including a signature.
        if isinstance(exc, requests.RequestException):
            parser.exit(1, f"Download failed ({type(exc).__name__}). Check the source URL or use --source.\n")
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
