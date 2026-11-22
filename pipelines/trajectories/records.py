"""Clean GPS trajectories and reproduce the backbone's H3 token encoding."""

import csv
import datetime as dt
import json
import math
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import h3
import polars as pl

from .config import BOS, DT_BUCKETS, EOS, H3_RESOLUTION, HASH_BUCKETS, MASK, MAX_SEQ_LEN, PAD

MIN_POINTS = 10
MAX_SPEED_KMH = 200.0
TRIP_GAP_SECONDS = 1800
PORTO_INTERVAL = 15
BEIJING_TZ = dt.timezone(dt.timedelta(hours=8))

SILVER_SCHEMA = {
    "trajectory_id": pl.String, "taxi_id": pl.String, "region": pl.String,
    "start_ts": pl.Int64, "lats": pl.List(pl.Float64), "lons": pl.List(pl.Float64),
    "timestamps": pl.List(pl.Int64), "n_points": pl.Int32,
}
GOLD_SCHEMA = {
    "trajectory_id": pl.String, "region": pl.String,
    "h3_tokens": pl.List(pl.Int32), "dt_buckets": pl.List(pl.Int8),
    "min_of_day": pl.List(pl.Int16), "day_of_week": pl.List(pl.Int8), "n_tokens": pl.Int16,
}

Point = tuple[int, float, float]  # Unix seconds, latitude, longitude


def _point(ts: int, lat: float, lon: float) -> Point:
    if not (-90 <= lat <= 90 and -180 <= lon <= 180) or (lat == 0 and lon == 0):
        raise ValueError("invalid coordinates")
    return ts, lat, lon


def _fast_jump(prev: Point, point: Point) -> bool:
    t0, y0, x0 = prev
    t1, y1, x1 = point
    a = (math.sin(math.radians(y1 - y0) / 2) ** 2
         + math.cos(math.radians(y0)) * math.cos(math.radians(y1))
         * math.sin(math.radians(x1 - x0) / 2) ** 2)
    km = 2 * 6371.0 * math.asin(math.sqrt(min(1.0, max(0.0, a))))
    return km * 3600 > MAX_SPEED_KMH * (t1 - t0)


def _trip(region: str, taxi: str, trip_id: str, points: list[Point]) -> dict:
    timestamps, lats, lons = zip(*points)
    return {"trajectory_id": trip_id, "taxi_id": taxi, "region": region, "start_ts": timestamps[0],
            "lats": list(lats), "lons": list(lons), "timestamps": list(timestamps), "n_points": len(points)}


def porto_trips(path: Path, counts: Counter) -> Iterator[dict]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"TRIP_ID", "TAXI_ID", "TIMESTAMP", "MISSING_DATA", "POLYLINE"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("Porto CSV requires TRIP_ID, TAXI_ID, TIMESTAMP, MISSING_DATA and POLYLINE")
        for row_number, row in enumerate(reader, 1):
            counts["source_trips"] += 1
            missing = (row["MISSING_DATA"] or "").strip().lower()
            if missing in {"true", "1", "t"}:
                counts["missing_data_trips"] += 1
                continue
            try:
                trip_id, taxi = row["TRIP_ID"], row["TAXI_ID"]
                if missing not in {"false", "0", "f"} or not trip_id or not taxi:
                    raise ValueError("invalid trip metadata")
                start = int(row["TIMESTAMP"])
                polyline = json.loads(row["POLYLINE"])
                if not isinstance(polyline, list):
                    raise ValueError("invalid polyline")
                points = [_point(start + i * PORTO_INTERVAL, float(lat), float(lon))
                          for i, (lon, lat) in enumerate(polyline)]
                if points:
                    dt.datetime.fromtimestamp(points[-1][0], tz=dt.timezone.utc)
                    dt.datetime.fromtimestamp(start, tz=dt.timezone.utc)
            except (ValueError, TypeError, OverflowError, OSError):
                counts["invalid_trips"] += 1
                continue
            if len(points) < MIN_POINTS:
                counts["short_trips"] += 1
            elif any(_fast_jump(a, b) for a, b in zip(points, points[1:])):
                counts["speed_rejected_trips"] += 1
            else:
                # Include the source row to distinguish repeated external IDs.
                yield _trip("porto", taxi, f"{trip_id}:{row_number}", points)


def beijing_trips(path: Path, counts: Counter) -> Iterator[dict]:
    taxi = path.stem
    with path.open(encoding="utf-8-sig", newline="") as stream:
        points: list[Point] = []
        for row in csv.reader(stream):
            counts["source_pings"] += 1
            try:
                taxi_id, timestamp, lon, lat = row
                if taxi_id.strip() != taxi:
                    raise ValueError("taxi ID differs from filename")
                local = dt.datetime.strptime(timestamp.strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=BEIJING_TZ)
                points.append(_point(int(local.timestamp()), float(lat), float(lon)))
            except (ValueError, OverflowError, OSError):
                counts["invalid_pings"] += 1

    points.sort(key=lambda point: point[0])
    segment: list[Point] = []
    trip_idx = 0
    for point in points:
        if segment and point[0] - segment[-1][0] > TRIP_GAP_SECONDS:
            if len(segment) >= MIN_POINTS:
                yield _trip("beijing", taxi, f"tdrive_{taxi}_{trip_idx}", segment)
                trip_idx += 1
            else:
                counts["short_trips"] += 1
            segment = []
        if segment and point[0] == segment[-1][0]:
            counts["duplicate_pings"] += 1
        elif segment and _fast_jump(segment[-1], point):
            counts["speed_rejected_pings"] += 1
        else:
            segment.append(point)
    if len(segment) >= MIN_POINTS:
        yield _trip("beijing", taxi, f"tdrive_{taxi}_{trip_idx}", segment)
    elif segment:
        counts["short_trips"] += 1


def h3_to_token(cell: str) -> int:
    cell_int = int(cell, 16)
    return 4 + (cell_int ^ (cell_int >> 17)) % HASH_BUCKETS


def tokenize_trip(row: dict) -> dict:
    cap = MAX_SEQ_LEN - 2
    n = row["n_points"]
    if n < MIN_POINTS or any(len(row[key]) != n for key in ("lats", "lons", "timestamps")):
        raise ValueError(f"misaligned or short Silver trip: {row['trajectory_id']}")
    tokens, buckets, minutes, weekdays = [BOS], [0], [0], [0]
    previous = row["timestamps"][0]
    for lat, lon, timestamp in zip(row["lats"][:cap], row["lons"][:cap], row["timestamps"][:cap]):
        tokens.append(h3_to_token(h3.latlng_to_cell(lat, lon, H3_RESOLUTION)))
        delta = timestamp - previous
        buckets.append(0 if delta <= 1 else min(DT_BUCKETS - 1, delta.bit_length()))
        utc = dt.datetime.fromtimestamp(timestamp, tz=dt.timezone.utc)
        minutes.append(utc.hour * 60 + utc.minute)
        weekdays.append(utc.weekday())
        previous = timestamp
    return {"trajectory_id": row["trajectory_id"], "region": row["region"],
            "h3_tokens": tokens + [EOS], "dt_buckets": buckets + [0],
            "min_of_day": minutes + [0], "day_of_week": weekdays + [0], "n_tokens": len(tokens) + 1}
