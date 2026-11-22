"""
Chicago open-data dataset: registered crimes x taxi/rideshare mobility x OSM POI
by community area and day. Implements docs/chicago_dataset_plan.md.

Sources (Chicago Data Portal, Socrata; OSM via Overpass):
  crimes      ijzp-q8t2                 registered crime events, monthly chunks
  rideshare   n26f-ihde (2023-2024), 6dvr-xwnh (2025+)  daily OD aggregates, server-side SoQL
  taxi        wrvz-psew (2023), ajtu-isnz (2024+)  daily OD aggregates
  boundaries  igwz-8jzy                77 community areas (GeoJSON)
  OSM         Overpass                 POI with amenity/shop/tourism/leisure/office tags (Chicago bbox)

Layers (data/chicago/, plan §4):
  bronze  crimes/YYYY-MM.json, trips/<source>-<year>.json, boundaries/community_areas.json,
          osm/poi.geojson
  silver  areas.parquet, crime_events.parquet, od_area_day.parquet, rides_area_day.parquet,
          poi_objects.parquet, poi_area.parquet
  gold    area_daily_panel.parquet (observed overview), model_table.parquet (strictly-past features)
  results metrics, per-model test predictions, reports/ (data_audit, etl_quality, poi_coverage,
          model_comparison)

Models (plan §7): B0 EWM-30 baseline; B1 +calendar; B2 +rideshare; B3 +taxi; B4 +OD flows;
B5 +POI. Boosting uses LightGBM (the project's library; the plan's "CatBoost" is a placeholder),
poisson objective, early stopping on validation PAI@5%. Community areas differ in size, so
top-k% is selected by cumulative area budget, not by area count (plan §7).

Usage:
    uv run -m pipelines.chicago.etl
    uv run -m pipelines.chicago.etl --stage bronze|silver|gold|model
    uv run -m pipelines.chicago.etl --start 2024-01-01 --end 2024-02-01 --skip-osm
    uv run -m pipelines.chicago.etl --refresh

Optional Socrata app token (higher throttling limits): SOCRATA_APP_TOKEN in .env.
Collect data locally; train on the cloud VM (deploys only the Chicago subtree, see README):
    uv run -m ops.setup_cloud --run --run-module pipelines.chicago.etl \
        --run-args "--stage model --out data/chicago" --data-path data/chicago \
        --pull --pull-results --results-path data/chicago
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import os
import re
import time
from pathlib import Path

import numpy as np
import polars as pl
import requests
from pyproj import Geod
from shapely.geometry import shape
from shapely.strtree import STRtree
from .constants import FEATURE_SUFFIXES, N_AREAS, POI_KEYS, US_HOLIDAYS
from .io import load_manifest, save_manifest, write_json as _write_json
from .socrata import AREAS_ID, CRIMES_ID, PAGE, SOCRATA, TAXI_ARCHIVE_ID, TAXI_ID
from .socrata import SocrataTimeout, rideshare_dsid, session, socrata_get
from .versions import build_version
from research.chicago.evaluation import budget_select, day_hits

log = logging.getLogger("chicago")

ROOT = Path(__file__).resolve().parents[2]
CRIME_FIELDS = "id,date,primary_type,description,domestic,arrest,community_area"
OVERPASS_ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)
CHICAGO_BBOX = (41.6439, -87.9401, 42.0231, -87.5231)   # south, west, north, east
TRIP_FIELDS = {
    "ts": ("trip_start_timestamp", "trip_start_time", "start_timestamp"),
    "pu": ("pickup_community_area", "pickup_area"),
    "do": ("dropoff_community_area", "dropoff_area"),
}


# ── bronze ───────────────────────────────────────────────────

def month_windows(start: dt.date, end: dt.date):
    cur = start.replace(day=1)
    while cur < end:
        nxt = (cur + dt.timedelta(days=32)).replace(day=1)
        yield cur, min(nxt, end)
        cur = nxt


def fetch_crimes(s: requests.Session, out: Path, start: dt.date, end: dt.date,
                 refresh: bool, token: str | None) -> dict:
    bdir = out / "bronze" / "crimes"
    info = {"dataset": CRIMES_ID, "months": {}}
    for cur, nxt in month_windows(start, end):
        f = bdir / f"{cur:%Y-%m}.json"
        if f.exists() and not refresh:
            rows = json.loads(f.read_text())
            info["months"][f"{cur:%Y-%m}"] = {"rows": len(rows), "reused": True}
            continue
        rows, offset = [], 0
        while True:
            batch = socrata_get(s, CRIMES_ID, {
                "$select": CRIME_FIELDS,
                "$where": f"date >= '{cur.isoformat()}T00:00:00' AND date < '{nxt.isoformat()}T00:00:00'",
                "$order": "id", "$limit": PAGE, "$offset": offset, "_token": token,
            })
            rows.extend(batch)
            if len(batch) < PAGE:
                break
            offset += PAGE
            time.sleep(0.2)
        _write_json(f, rows)
        info["months"][f"{cur:%Y-%m}"] = {"rows": len(rows), "reused": False}
        log.info(f"bronze crimes {cur:%Y-%m}: {len(rows)} rows")
    return info


def resolve_trip_fields(s: requests.Session, dsid: str) -> dict[str, str]:
    r = s.get(f"{SOCRATA}/api/views/{dsid}.json", timeout=60)
    cols = [c["fieldName"] for c in r.json()["columns"]]
    res = {}
    for key, cands in TRIP_FIELDS.items():
        res[key] = next((c for c in cands if c in cols), None)
        if res[key] is None:
            raise RuntimeError(f"{dsid}: no {key} field among {cands} (columns: {cols})")
    return res


def fetch_trip_chunk(s: requests.Session, dsid: str, fields: dict, cur: dt.date, nxt: dt.date,
                     token: str | None) -> list:
    """One month window with day-cursor paging: each full page advances the window
    start, so the server never re-aggregates the prefix (OFFSET re-scans and times
    out). The cursor moves to the START of the last returned day; that day's overlap
    is deduped by key (counts are identical across re-scans)."""
    lo_ts = cur.isoformat() + "T00:00:00"
    hi_ts = nxt.isoformat() + "T00:00:00"
    chunk_map: dict[tuple, object] = {}
    while True:
        q = (f"SELECT date_trunc_ymd({fields['ts']}) AS day, {fields['pu']} AS o, "
             f"{fields['do']} AS d, count(*) AS trips "
             f"WHERE {fields['ts']} >= '{lo_ts}' AND {fields['ts']} < '{hi_ts}' "
             f"GROUP BY day, o, d ORDER BY day, o, d "
             f"LIMIT {PAGE}")
        batch = socrata_get(s, dsid, {"$query": q, "_token": token})
        for r in batch:
            chunk_map[(r["day"][:10], r.get("o"), r.get("d"))] = r["trips"]
        if len(batch) < PAGE:
            break
        last_day = max(r["day"][:10] for r in batch)
        if last_day <= lo_ts[:10]:
            raise RuntimeError(f"{dsid}: day cursor did not advance at {lo_ts}")
        lo_ts = last_day + "T00:00:00"
        time.sleep(0.2)
    return [{"day": k[0], "o": k[1], "d": k[2], "trips": v} for k, v in chunk_map.items()]


def fetch_trip_window(s: requests.Session, dsid: str, fields: dict, lo: dt.date, hi: dt.date,
                      token: str | None, min_days: int = 3) -> list:
    """Fetch [lo, hi) with bisection: a window that times out (Socrata 408 or
    transport failure) is split in half instead of retried wholesale, so each query
    scans fewer raw rows. Windows below min_days are retried a few times, then fail."""
    try:
        return fetch_trip_chunk(s, dsid, fields, lo, hi, token)
    except (requests.RequestException, SocrataTimeout) as e:
        days = (hi - lo).days
        if days < min_days * 2:
            for attempt in range(1, 4):
                time.sleep(60 * attempt)
                try:
                    return fetch_trip_chunk(s, dsid, fields, lo, hi, token)
                except (requests.RequestException, SocrataTimeout) as e2:
                    if attempt == 3:
                        raise
                    e = e2
            raise e
        mid = lo + dt.timedelta(days=days // 2)
        log.warning(f"{dsid}: window {lo}..{hi} failed ({str(e)[:120]}); "
                    f"bisecting into {lo}..{mid} and {mid}..{hi}")
        return (fetch_trip_window(s, dsid, fields, lo, mid, token, min_days)
                + fetch_trip_window(s, dsid, fields, mid, hi, token, min_days))


def fetch_trips(s: requests.Session, out: Path, start: dt.date, end: dt.date,
                refresh: bool, token: str | None) -> dict:
    bdir = out / "bronze" / "trips"
    parts = bdir / ".parts"
    info = {"sources": {}}
    last_year = (end - dt.timedelta(days=1)).year
    for year in range(start.year, last_year + 1):
        sources = [("rideshare", rideshare_dsid(year))]
        if year >= 2023:
            sources.append(("taxi", TAXI_ARCHIVE_ID if year == 2023 else TAXI_ID))
        for source, dsid in sources:
            w0 = max(start, dt.date(year, 1, 1))
            w1 = min(end, dt.date(year + 1, 1, 1))
            if w0 >= w1:
                continue
            f = bdir / f"{source}-{year}.json"
            if f.exists() and not refresh:
                rows = json.loads(f.read_text())
                info["sources"][f"{source}-{year}"] = {"rows": len(rows), "reused": True, "dataset": dsid}
                continue
            fields = resolve_trip_fields(s, dsid)
            rows = []
            for cur, nxt in month_windows(w0, w1):
                part = parts / f"{source}-{year}-{cur:%m}.json"
                chunk = None
                if part.exists() and not refresh:
                    chunk = json.loads(part.read_text())
                else:
                    chunk = None
                    for attempt in range(1, 4):
                        try:
                            chunk = fetch_trip_window(s, dsid, fields, cur, nxt, token)
                            break
                        except (requests.RequestException, SocrataTimeout) as e:
                            if attempt == 3:
                                raise
                            wait = 120 * attempt
                            log.warning(f"{source}-{year}-{cur:%m} attempt {attempt} failed "
                                        f"({e}); retrying in {wait}s")
                            time.sleep(wait)
                    _write_json(part, chunk)
                rows.extend(chunk)
                log.info(f"bronze trips {source}-{year}-{cur:%m}: {len(chunk)} OD rows")
                time.sleep(0.2)
            _write_json(f, rows)
            info["sources"][f"{source}-{year}"] = {
                "rows": len(rows), "reused": False, "dataset": dsid, "fields": fields,
            }
            log.info(f"bronze trips {source}-{year}: {len(rows)} OD rows total ({dsid})")
    return info


def fetch_areas(s: requests.Session, out: Path, refresh: bool, token: str | None) -> dict:
    f = out / "bronze" / "boundaries" / "community_areas.json"
    if f.exists() and not refresh:
        return {"dataset": AREAS_ID, "reused": True}
    r = s.get(f"{SOCRATA}/resource/{AREAS_ID}.geojson", params={"$limit": 100},
              headers={"X-App-Token": token} if token else {}, timeout=120)
    if r.status_code != 200:
        raise RuntimeError(f"areas error {r.status_code}: {r.text[:300]}")
    gj = r.json()
    _write_json(f, gj)
    n = len(gj.get("features", []))
    if n != N_AREAS:
        raise RuntimeError(f"expected {N_AREAS} community areas, got {n}")
    log.info(f"bronze areas: {n} features")
    return {"dataset": AREAS_ID, "reused": False, "features": n}


def fetch_osm(s: requests.Session, out: Path, refresh: bool) -> dict:
    f = out / "bronze" / "osm" / "poi.geojson"
    if f.exists() and not refresh:
        n = len(json.loads(f.read_text())["features"])
        return {"reused": True, "features": n}
    south, west, north, east = CHICAGO_BBOX
    parts = out / "bronze" / "osm" / ".parts"
    elements: dict[str, list] = {}
    for key in POI_KEYS:
        part = parts / f"osm-{key}.json"
        if part.exists() and not refresh:
            elements[key] = json.loads(part.read_text())
            log.info(f"bronze osm {key}: cached ({len(elements[key])} elements)")
            continue
        q = f'[out:json][timeout:300];nwr["{key}"]({south},{west},{north},{east});out center;'
        data = None
        for attempt in range(1, 7):
            for endpoint in OVERPASS_ENDPOINTS:
                try:
                    r = s.post(endpoint, data={"data": q}, timeout=600)
                    r.raise_for_status()
                    data = r.json()
                    break
                except requests.RequestException as e:
                    log.warning(f"overpass {endpoint} failed for {key} "
                                f"(attempt {attempt}): {e}")
                    time.sleep(15)
            if data is not None:
                break
            time.sleep(60 * attempt)
        if data is None:
            raise RuntimeError(f"all Overpass endpoints failed for key {key}")
        elements[key] = data.get("elements", [])
        _write_json(part, elements[key])
        log.info(f"bronze osm {key}: {len(elements[key])} elements")
    by_id: dict[tuple, dict] = {}
    for key in POI_KEYS:
        kept = 0
        for el in elements[key]:
            tags = el.get("tags") or {}
            if key not in tags:
                continue
            if el["type"] == "node":
                lon, lat = el["lon"], el["lat"]
            elif "center" in el:
                lon, lat = el["center"]["lon"], el["center"]["lat"]
            else:
                continue
            # objects matching several key queries are kept once, with all their POI tags
            oid = (el["type"], el["id"])
            props = by_id.setdefault(oid, {"osm_type": el["type"], "osm_id": el["id"]})
            props.update({k: tags[k] for k in POI_KEYS if k in tags})
            props["_pt"] = [lon, lat]
            kept += 1
        log.info(f"bronze osm {key}: {kept} objects")
    features = [{"type": "Feature",
                 "properties": {k: v for k, v in p.items() if k != "_pt"},
                 "geometry": {"type": "Point", "coordinates": p["_pt"]}}
                for p in by_id.values()]
    _write_json(f, {"type": "FeatureCollection", "features": features})
    return {"reused": False, "features": len(features)}


def trips_coverage(out: Path) -> dict:
    res = {}
    for f in sorted((out / "bronze" / "trips").glob("*.json")):
        source, year = f.stem.rsplit("-", 1)
        rows = json.loads(f.read_text())
        days = {r["day"][:10] for r in rows if r.get("day")}
        res[f"{source}-{year}"] = {
            "days_with_rows": len(days),
            "first_day": min(days) if days else None,
            "last_day": max(days) if days else None,
        }
    return res


def write_data_audit(out: Path, entry: dict) -> None:
    months = entry.get("crimes", {}).get("months", {})
    lines = [
        "# Data audit (plan §8, G0/G1)", "",
        f"Source audit {dt.datetime.now().isoformat(timespec='seconds')}", "",
        f"- crimes: dataset `{CRIMES_ID}`, fields `{CRIME_FIELDS}`, {len(months)} monthly "
        f"snapshots, {sum(m['rows'] for m in months.values())} rows",
        f"- areas: dataset `{AREAS_ID}` ({entry.get('areas', {}).get('features', 'reused')} features)",
        f"- trips: {json.dumps(entry.get('trips', {}).get('sources', {}), indent=2)}",
        f"- osm: {json.dumps(entry.get('osm', 'skipped'))}",
        f"- trips coverage: {json.dumps(entry.get('trips_coverage', {}), indent=2)}", "",
        "Coverage notes:",
        "- taxi switches sources after 2023 (`wrvz-psew` -> `ajtu-isnz`); see days with rows above",
        "- rideshare switches dataset in 2025 (`n26f-ihde` -> `6dvr-xwnh`); fields resolved via view metadata",
        "- OSM POI is a current snapshot: potential look-ahead for 2023-2025 (plan §6)",
        "- crimes are retrospectively published; not an operational as-of view (plan §6)",
    ]
    d = out / "reports"
    d.mkdir(parents=True, exist_ok=True)
    (d / "data_audit.md").write_text("\n".join(lines) + "\n")


def run_bronze(args) -> None:
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    s = session()
    token = args.token or None
    entry = {"stage": "bronze", "started": dt.datetime.now().isoformat(timespec="seconds"),
             "window": [str(args.start), str(args.end)], "skip_osm": args.skip_osm}
    entry["crimes"] = fetch_crimes(s, out, args.start, args.end, args.refresh, token)
    entry["areas"] = fetch_areas(s, out, args.refresh, token)
    entry["trips"] = fetch_trips(s, out, args.start, args.end, args.refresh, token)
    if not args.skip_osm:
        entry["osm"] = fetch_osm(s, out, args.refresh)
    entry["trips_coverage"] = trips_coverage(out)
    _write_json(out / "metadata" / "trips_coverage.json", entry["trips_coverage"])
    write_data_audit(out, entry)
    entry["finished"] = dt.datetime.now().isoformat(timespec="seconds")
    save_manifest(out, entry)


# ── silver ───────────────────────────────────────────────────

def read_areas(out: Path) -> pl.DataFrame:
    gj = json.loads((out / "bronze" / "boundaries" / "community_areas.json").read_text())
    geod = Geod(ellps="WGS84")
    rows = []
    for feat in gj["features"]:
        p = feat["properties"]
        num = p.get("area_num_1") or p.get("area_numbe") or p.get("area_num")
        geom = shape(feat["geometry"])
        rows.append({"area": int(float(num)), "name": p.get("community"),
                     "area_km2": abs(geod.geometry_area_perimeter(geom)[0]) / 1e6})
    df = pl.DataFrame(rows).sort("area")
    if df.height != N_AREAS or df["area"].to_list() != list(range(1, N_AREAS + 1)):
        raise RuntimeError(f"expected areas 1..{N_AREAS}, got {df['area'].to_list()}")
    return df


def as_area(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.Float64, strict=False).cast(pl.Int64, strict=False)


def as_bool(col: str) -> pl.Expr:
    return pl.col(col).cast(pl.String, strict=False).str.strip_chars().str.to_lowercase() == "true"


def prepare_crime_events(raw: pl.DataFrame) -> pl.DataFrame:
    """Keep street-model inputs while retaining the existing area/day contract.

    Event datetimes are naive local Chicago source times, not UTC conversions.
    Older Bronze snapshots lacking spatial fields remain readable (typed nulls).
    """
    strings = ("case_number", "block", "iucr", "location_description", "beat", "district",
               "ward", "fbi_code", "updated_on")
    numbers = ("latitude", "longitude", "x_coordinate", "y_coordinate")
    for name in (*strings, *numbers):
        if name not in raw.columns:
            raw = raw.with_columns(pl.lit(None, dtype=pl.String).alias(name))
    raw = raw.unique(subset=["id"], keep="last").with_columns(
        crime_id=pl.col("id").cast(pl.Int64, strict=False),
        event_date=pl.col("date").str.slice(0, 10).str.to_date(),
        event_datetime=pl.col("date").str.to_datetime(strict=False),
        source_date=pl.col("date"), area=as_area("community_area"),
        domestic=as_bool("domestic"), arrest=as_bool("arrest"),
    ).with_columns(
        *[pl.col(c).cast(pl.String, strict=False) for c in strings],
        *[pl.col(c).cast(pl.Float64, strict=False) for c in numbers],
    ).with_columns(
        coordinates_available=(pl.col("latitude").is_finite() & pl.col("longitude").is_finite() &
            pl.col("latitude").is_between(-90, 90) & pl.col("longitude").is_between(-180, 180)).fill_null(False),
    )
    return (raw.filter(pl.col("area").is_between(1, N_AREAS))
            .select("crime_id", "event_date", "primary_type", "description", "domestic", "arrest", "area",
                    "event_datetime", "source_date", *strings, *numbers, "coordinates_available")
            .sort("event_date", "crime_id"))


def _run_silver(args) -> None:
    out = Path(args.out).resolve()
    sdir = out / "silver"
    sdir.mkdir(parents=True, exist_ok=True)
    areas = read_areas(out)
    areas.write_parquet(sdir / "areas.parquet")

    crime_files = sorted((out / "bronze" / "crimes").glob("*.json"))
    raw = pl.concat([pl.read_json(f, infer_schema_length=None) for f in crime_files], how="diagonal_relaxed")
    n_raw = raw.height
    raw = raw.with_columns(area=as_area("community_area"))
    n_null = raw.filter(pl.col("area").is_null()).height
    n_range = raw.filter(pl.col("area").is_not_null() &
                         ~pl.col("area").is_between(1, N_AREAS)).height
    events = prepare_crime_events(raw)
    events.write_parquet(sdir / "crime_events.parquet")

    trip_frames = []
    for f in sorted((out / "bronze" / "trips").glob("*.json")):
        source, _year = f.stem.rsplit("-", 1)
        trip_frames.append(pl.read_json(f).with_columns(source=pl.lit(source)))
    trips = pl.concat(trip_frames, how="diagonal").with_columns(
        day=pl.col("day").str.slice(0, 10).str.to_date(),
        o=as_area("o"), d=as_area("d"),
        trips=pl.col("trips").cast(pl.Int64, strict=False),
    )
    n_trips_null = int(trips.filter(pl.col("o").is_null() | pl.col("d").is_null())["trips"].sum())
    od = (trips.filter(pl.col("o").is_between(1, N_AREAS) & pl.col("d").is_between(1, N_AREAS))
          .rename({"o": "origin", "d": "destination"})
          .group_by("day", "source", "origin", "destination")
          .agg(trips=pl.col("trips").sum())
          .sort("day", "source", "origin", "destination"))
    od.write_parquet(sdir / "od_area_day.parquet")
    pu = (trips.rename({"o": "area"}).filter(pl.col("area").is_between(1, N_AREAS))
          .group_by("day", "source", "area").agg(trips=pl.col("trips").sum())
          .with_columns(side=pl.lit("pickup")))
    do = (trips.rename({"d": "area"}).filter(pl.col("area").is_between(1, N_AREAS))
          .group_by("day", "source", "area").agg(trips=pl.col("trips").sum())
          .with_columns(side=pl.lit("dropoff")))
    rides = pl.concat([pu, do]).sort("day", "source", "side", "area")
    assert rides.unique(subset=["day", "source", "side", "area"]).height == rides.height, \
        "duplicate (day, source, side, area) in rides_area_day"
    rides.write_parquet(sdir / "rides_area_day.parquet")

    poi_info = _run_poi(args)

    q = [
        "# ETL quality (plan §8, G1/G2)", "",
        f"- crimes: {n_raw} bronze rows -> {events.height} events "
        f"({n_null} null area, {n_range} out of 1..{N_AREAS} dropped)",
        f"- crime date range: {events['event_date'].min()} .. {events['event_date'].max()}",
        f"- crime coordinates available: {events['coordinates_available'].sum()}/{events.height}; event_datetime is local source time",
        f"- trips: {trips.height} bronze OD rows, {n_trips_null} trips with null origin or "
        f"destination dropped from OD (kept per-side in rides_area_day)",
        f"- rides_area_day: {rides.height} rows, unique on (day, source, side, area): OK",
        f"- areas: {areas.height} areas 1..{N_AREAS}, total {areas['area_km2'].sum():.1f} km²",
        f"- poi: {json.dumps(poi_info) if poi_info else 'skipped'}",
    ]
    d = out / "reports"
    d.mkdir(parents=True, exist_ok=True)
    (d / "etl_quality.md").write_text("\n".join(q) + "\n")
    save_manifest(out, {"stage": "silver",
                        "finished": dt.datetime.now().isoformat(timespec="seconds"),
                        "crime_events": events.height, "rides_rows": rides.height,
                        "od_rows": od.height, "poi": bool(poi_info)})


def assign_pois(boundaries: dict, collection: dict) -> pl.DataFrame:
    """Assign each unique OSM object to an actual polygon ID, never a row index."""
    from shapely import make_valid

    features = sorted(boundaries["features"], key=lambda f: int(float(
        f["properties"].get("area_num_1") or f["properties"].get("area_numbe") or
        f["properties"].get("area_num"))))
    ids = [int(float(f["properties"].get("area_num_1") or
                     f["properties"].get("area_numbe") or
                     f["properties"].get("area_num"))) for f in features]
    polygons = [make_valid(shape(f["geometry"])) for f in features]
    tree = STRtree(polygons)
    rows, seen = [], set()
    for feat in collection["features"]:
        p = feat["properties"]
        category = next((k for k in POI_KEYS if k in p), None)
        key = (p.get("osm_type"), p.get("osm_id"))
        if category is None or key in seen:
            continue
        seen.add(key)
        geom = shape(feat["geometry"])
        if geom.is_empty:
            continue
        pt = geom if geom.geom_type == "Point" else make_valid(geom).representative_point()
        matches = sorted(int(i) for i in tree.query(pt) if polygons[i].covers(pt))
        if matches:
            rows.append({"osm_type": key[0], "osm_id": key[1], "category": category,
                         "subcategory": p.get(category), "area": ids[matches[0]]})
    return pl.DataFrame(rows, schema={"osm_type": pl.String, "osm_id": pl.Int64,
        "category": pl.String, "subcategory": pl.String, "area": pl.Int64})


def _run_poi(args) -> dict | None:
    """Rebuild POI tables independently, without reloading crimes or trips."""
    out = Path(args.out).resolve()
    sdir = out / "silver"
    sdir.mkdir(parents=True, exist_ok=True)
    areas = read_areas(out)
    poi_f = out / "bronze" / "osm" / "poi.geojson"
    poi_info = None
    if poi_f.exists():
        gj = json.loads(poi_f.read_text())
        boundaries = json.loads((out / "bronze" / "boundaries" / "community_areas.json").read_text())
        poi_objects = assign_pois(boundaries, gj)
        poi_objects.write_parquet(sdir / "poi_objects.parquet")
        poi_info = write_poi_tables(out, sdir, poi_objects, areas)
        quality = out / "reports" / "etl_quality.md"
        if quality.exists():
            quality.write_text(re.sub(r"^- poi: .*", "- poi: " + json.dumps(poi_info),
                                      quality.read_text(), flags=re.MULTILINE))
    else:
        log.warning("no bronze/osm/poi.geojson (--skip-osm): POI tables not built, B5 unavailable")

    return poi_info


def write_poi_tables(out: Path, sdir: Path, poi_objects: pl.DataFrame,
                     areas: pl.DataFrame) -> dict:
    poi = areas.select("area")
    for cat in POI_KEYS:
        cnt = (poi_objects.filter(pl.col("category") == cat).group_by("area").agg(n=pl.len())
               .rename({"n": f"poi_{cat}"}))
        poi = poi.join(cnt, on="area", how="left").fill_null(0)
    top = (poi_objects.group_by("category", "subcategory").agg(n=pl.len())
           .sort("n", descending=True).head(40))
    for row in top.iter_rows(named=True):
        name = f"poi_{row['category']}_{re.sub(r'[^a-z0-9]+', '_', str(row['subcategory']).lower())}"
        cnt = (poi_objects.filter((pl.col("category") == row["category"]) &
                                  (pl.col("subcategory") == row["subcategory"]))
               .group_by("area").agg(n=pl.len()).rename({"n": name}))
        poi = poi.join(cnt, on="area", how="left").fill_null(0)
    poi = (poi.with_columns(poi_total=pl.sum_horizontal([f"poi_{c}" for c in POI_KEYS]),
                            poi_available=pl.lit(True))
           .join(areas.select("area", "area_km2"), on="area")
           .with_columns(poi_total_per_km2=pl.col("poi_total") / pl.col("area_km2"))
           .sort("area"))
    poi.write_parquet(sdir / "poi_area.parquet")

    lines = ["# POI coverage (plan §8)", "",
             f"{poi_objects.height} objects assigned to areas (single representative point each)",
             "", "| category | objects |", "|---|---:|"]
    for cat in POI_KEYS:
        lines.append(f"| {cat} | {poi_objects.filter(pl.col('category') == cat).height} |")
    dens = poi["poi_total_per_km2"]
    lines += ["", f"- total POI: {poi['poi_total'].sum()}, median per area "
              f"{poi['poi_total'].median():.0f}, median density {dens.median():.0f}/km²",
              "- current OSM snapshot: infrastructure look-ahead vs 2023-2025 (plan §6)"]
    (out / "reports").mkdir(parents=True, exist_ok=True)
    (out / "reports" / "poi_coverage.md").write_text("\n".join(lines) + "\n")
    return {"objects": poi_objects.height,
            "areas_with_poi": poi.filter(pl.col("poi_total") > 0).height}


# ── gold ─────────────────────────────────────────────────────

def causal_feats(x: np.ndarray) -> dict[str, np.ndarray]:
    """x: [D, A] with NaN where the source does not cover the day.
    Every output at day t uses only values from days < t (strictly past)."""
    D, A = x.shape
    valid = ~np.isnan(x)
    xf = np.where(valid, x, 0.0)
    cs = np.vstack([np.zeros((1, A)), np.cumsum(xf, axis=0)])
    cc = np.vstack([np.zeros((1, A)), np.cumsum(valid, axis=0)])
    t_idx = np.arange(D)
    out = {}
    lag = np.full((D, A), np.nan)
    lag[1:] = x[:-1]
    out["lag1"] = lag
    for w in (7, 28):
        lo = np.maximum(0, t_idx - w)
        s = cs[t_idx] - cs[lo]
        c = cc[t_idx] - cc[lo]
        out[f"sum{w}_past"] = np.where(c > 0, s, np.nan)
        out[f"mean{w}_past"] = np.where(c > 0, s / np.maximum(c, 1), np.nan)
    for h in (7, 30):
        a = 0.5 ** (1.0 / h)
        e = np.full((D, A), np.nan)
        for t in range(1, D):
            upd = np.where(np.isnan(e[t - 1]), x[t - 1], a * e[t - 1] + (1 - a) * x[t - 1])
            e[t] = np.where(valid[t - 1], upd, e[t - 1])
        out[f"ewm{h}_past"] = e
    return out


def write_geo_events(out: Path, gdir: Path, events: pl.DataFrame) -> dict:
    """Point-level crime events with coordinate->area validation and street labels.

    Purely additive to Gold: panel and model_table are unchanged. Blocks keep the
    source's redacted street addresses; the street label strips the leading house
    number. Reported `area` comes from the source field; `area_from_point` locates
    the event in a community-area polygon, so mismatches expose source noise."""
    from shapely import make_valid, points as shapely_points

    gj = json.loads((out / "bronze" / "boundaries" / "community_areas.json").read_text())
    feats = gj["features"]
    area_ids = [int(float(f["properties"].get("area_num_1") or
                    f["properties"].get("area_numbe") or f["properties"].get("area_num")))
                for f in feats]
    tree = STRtree([make_valid(shape(f["geometry"])) for f in feats])

    geo = events.select("crime_id", "event_datetime", "event_date", "primary_type", "area",
                        "block", "latitude", "longitude", "x_coordinate", "y_coordinate",
                        "coordinates_available").with_columns(
        hour=pl.col("event_datetime").dt.hour(),
        street=pl.col("block").str.strip_chars().str.replace(r"^\d{1,5}X{0,2}\s+", ""),
    )
    has = geo["coordinates_available"].fill_null(False).to_numpy()
    n_pts = int(has.sum())
    matched = outside = mism = 0
    afp = np.full(geo.height, -1, dtype=np.int64)
    if n_pts:
        rows = np.flatnonzero(has)
        lon = geo["longitude"].to_numpy()[rows]
        lat = geo["latitude"].to_numpy()[rows]
        idx_in, idx_poly = tree.query(shapely_points(lon, lat), predicate="within")
        afp[rows[idx_in]] = np.array(area_ids, dtype=np.int64)[idx_poly]
        outside = int((afp[rows] == -1).sum())
        matched = n_pts - outside
        mism = int(((afp >= 1) & (afp != geo["area"].to_numpy())).sum())
    geo = geo.with_columns(
        area_from_point=pl.Series("area_from_point",
                                 [None if v == -1 else int(v) for v in afp], dtype=pl.Int64),
    ).with_columns(area_matches_reported=(pl.col("area_from_point") == pl.col("area")))
    geo = geo.select("crime_id", "event_datetime", "event_date", "hour", "primary_type",
                     "block", "street", "area", "area_from_point", "area_matches_reported",
                     "latitude", "longitude", "x_coordinate", "y_coordinate",
                     "coordinates_available")
    geo.write_parquet(gdir / "crime_events_geo.parquet")
    return {"events": events.height, "with_coordinates": n_pts, "inside_city": matched,
            "outside_city": outside, "area_mismatch_vs_reported": mism}


def _run_gold(args) -> None:
    out = Path(args.out).resolve()
    gdir = out / "gold"
    gdir.mkdir(parents=True, exist_ok=True)
    sdir = out / "silver"
    areas = pl.read_parquet(sdir / "areas.parquet")
    events = pl.read_parquet(sdir / "crime_events.parquet")
    rides = pl.read_parquet(sdir / "rides_area_day.parquet").filter(
        (pl.col("day") >= args.start) & (pl.col("day") < args.end))
    od = pl.read_parquet(sdir / "od_area_day.parquet").filter(
        (pl.col("day") >= args.start) & (pl.col("day") < args.end))

    days_df = pl.DataFrame({"day": pl.date_range(args.start, args.end - dt.timedelta(days=1),
                                                 "1d", eager=True)})
    days = days_df["day"].to_list()
    D = len(days)
    panel = days_df.join(areas.select("area", "area_km2"), how="cross")

    crime_cnt = (events.group_by(pl.col("event_date").alias("day"), "area").agg(n=pl.len())
                 .rename({"n": "crime_count"}))
    panel = panel.join(crime_cnt, on=["day", "area"], how="left").with_columns(
        crime_count=pl.col("crime_count").fill_null(0))

    cov_days = {}
    for source in ("rideshare", "taxi"):
        cov_days[source] = sorted(set(rides.filter(pl.col("source") == source)["day"].to_list()))
    for source in ("rideshare", "taxi"):
        for side in ("pickup", "dropoff"):
            col = f"{source}_{'pickups' if side == 'pickup' else 'dropoffs'}"
            sub = (rides.filter((pl.col("source") == source) & (pl.col("side") == side))
                   .group_by("day", "area").agg(trips=pl.col("trips").sum())
                   .rename({"trips": col}))
            panel = panel.join(sub, on=["day", "area"], how="left")
        flag = pl.DataFrame({"day": cov_days[source],
                             f"{source}_covered": [True] * len(cov_days[source])},
                            schema={"day": pl.Date, f"{source}_covered": pl.Boolean})
        panel = panel.join(flag, on="day", how="left")

    poi_f = sdir / "poi_area.parquet"
    if poi_f.exists():
        poi = pl.read_parquet(poi_f)
        panel = panel.join(poi.drop("area_km2"), on="area", how="left")
    else:
        panel = panel.with_columns(poi_available=pl.lit(False))
        log.warning("no silver/poi_area.parquet: POI columns missing, B5 unavailable")

    hol = [dt.date.fromisoformat(h) for h in US_HOLIDAYS]
    panel = panel.with_columns(
        dow=pl.col("day").dt.weekday(),
        month=pl.col("day").dt.month(),
        is_weekend=pl.col("day").dt.weekday() >= 6,
        is_holiday=pl.col("day").is_in(hol),
        doy=pl.col("day").dt.ordinal_day().cast(pl.Float64),
    ).with_columns(
        doy_sin=(pl.col("doy") * 2 * np.pi / 365.25).sin(),
        doy_cos=(pl.col("doy") * 2 * np.pi / 365.25).cos(),
    ).drop("doy")
    panel = panel.sort("day", "area")
    assert panel.height == D * N_AREAS, f"panel grid broken: {panel.height} != {D}x{N_AREAS}"
    assert panel.unique(subset=["day", "area"]).height == panel.height, "(area, day) not unique"
    panel.write_parquet(gdir / "area_daily_panel.parquet")

    series = {"crime_count": panel["crime_count"].to_numpy().astype(np.float64).reshape(D, N_AREAS)}
    for col in ("rideshare_pickups", "rideshare_dropoffs", "taxi_pickups", "taxi_dropoffs"):
        series[col] = panel[col].cast(pl.Float64).to_numpy().astype(np.float64).reshape(D, N_AREAS)

    feats: dict[str, np.ndarray] = {}
    for name, x in series.items():
        for sfx, arr in causal_feats(x).items():
            feats[f"{name}_{sfx}"] = arr

    od_total = np.zeros((D, N_AREAS, N_AREAS))
    d_idx = {d: i for i, d in enumerate(days)}
    od_rows = od.group_by("day", "origin", "destination").agg(trips=pl.col("trips").sum())
    for day, origin, destination, trips in od_rows.iter_rows():
        od_total[d_idx[day], origin - 1, destination - 1] = trips
    prev = od_total[np.maximum(np.arange(D) - 1, 0)].copy()
    prev[0] = 0.0
    for h in ("ewm7", "ewm30"):
        ewm = np.nan_to_num(feats[f"crime_count_{h}_past"], nan=0.0)
        feats[f"inflow_crime_{h}_past"] = np.einsum("dxa,dx->da", prev, ewm)
        feats[f"outflow_crime_{h}_past"] = np.einsum("dax,dx->da", prev, ewm)

    mt = panel.select("day", "area", "area_km2", "is_weekend", "is_holiday",
                      "doy_sin", "doy_cos", "dow", "month")
    for i in range(1, 8):
        mt = mt.with_columns((pl.col("dow") == i).alias(f"dow_{i}"))
    for m in range(1, 13):
        mt = mt.with_columns((pl.col("month") == m).alias(f"month_{m}"))
    mt = (mt.with_columns(pl.when(pl.col("day").dt.year() == 2023).then(pl.lit("train"))
                          .when(pl.col("day").dt.year() == 2024).then(pl.lit("validation"))
                          .when(pl.col("day").dt.year() == 2025).then(pl.lit("test"))
                          .otherwise(pl.lit("excluded")).alias("split"))
          .drop("dow", "month"))
    mt = mt.with_columns(pl.Series("target_crime_count", series["crime_count"].reshape(-1)))
    for name, arr in feats.items():
        mt = mt.with_columns(pl.Series(name, arr.reshape(-1)))
    poi_cols = [c for c in panel.columns if c.startswith("poi_")]
    if poi_cols:
        mt = mt.join(panel.select(["day", "area", *poi_cols]), on=["day", "area"], how="left")
    mt = mt.sort("day", "area")
    mt.write_parquet(gdir / "model_table.parquet")

    geo_stats = write_geo_events(out, gdir, events)

    lag_ok = int((np.nan_to_num(feats["crime_count_lag1"][1:], nan=-1) ==
                  np.nan_to_num(series["crime_count"][:-1], nan=-1)).sum())
    quality = out / "reports" / "etl_quality.md"
    quality.parent.mkdir(parents=True, exist_ok=True)
    q = quality.read_text() if quality.exists() else "# ETL quality\n"
    q += f"""
## Gold (plan §8, G3)

- grid: {D} days x {N_AREAS} areas = {panel.height} rows, unique (area, day): OK
- crime_count lag1 matches previous day on {lag_ok}/{(D - 1) * N_AREAS} cells (NaN-aware)
- model_table mobility features are lag1/sum/mean/ewm strictly past; no current-day trips included
- covered days: rideshare {len(cov_days['rideshare'])}, taxi {len(cov_days['taxi'])}
- split: train 2023 / validation 2024 / test 2025 (plan §6)
- geo: {geo_stats['events']} events, {geo_stats['with_coordinates']} with coordinates
  ({100 * geo_stats['with_coordinates'] / max(geo_stats['events'], 1):.1f}%),
  {geo_stats['inside_city']} inside city polygons, {geo_stats['outside_city']} outside;
  reported-area mismatches: {geo_stats['area_mismatch_vs_reported']}
  ({100 * geo_stats['area_mismatch_vs_reported'] / max(geo_stats['inside_city'], 1):.2f}% of located)
"""
    (out / "reports" / "etl_quality.md").write_text(q)
    save_manifest(out, {"stage": "gold",
                        "finished": dt.datetime.now().isoformat(timespec="seconds"),
                        "days": D, "rows": panel.height, "geo": geo_stats})


# ── versioned stages ─────────────────────────────────────────

def run_silver(args):
    return build_version(args, "silver", _run_silver)


def run_gold(args):
    return build_version(args, "gold", _run_gold)


def run_poi(args):
    return build_version(args, "silver", _run_poi, copy_current=True)

def run_model(args) -> None:
    """Dispatch the legacy model stage without importing it for ETL runs."""
    from research.chicago.legacy_model import run_model as train

    train(args)


# ── CLI ──────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Chicago crimes x mobility x POI dataset (plan: docs/chicago_dataset_plan.md)")
    p.add_argument("--start", type=dt.date.fromisoformat, default=dt.date(2023, 1, 1))
    p.add_argument("--end", type=dt.date.fromisoformat, default=dt.date(2026, 1, 1),
                   help="exclusive (plan §1)")
    p.add_argument("--out", default="data/chicago")
    p.add_argument("--version", help="new immutable Silver/Gold version name (default: UTC timestamp)")
    p.add_argument("--silver-version", help="pin Gold inputs to a saved Silver version; default: active Silver")
    p.add_argument("--stage", default="all", choices=["all", "bronze", "silver", "poi", "gold", "model", "graph", "graph-model"])
    p.add_argument("--skip-osm", action="store_true", help="skip the Overpass POI download (bronze)")
    p.add_argument("--refresh", action="store_true", help="re-download existing bronze snapshots")
    p.add_argument("--token", default=os.environ.get("SOCRATA_APP_TOKEN") or None)
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args()
    stages = ["bronze", "silver", "gold", "model"] if args.stage == "all" else [args.stage]
    for stage in stages:
        log.info(f"── stage {stage} ({args.start} .. {args.end}, out={args.out})")
        if stage == "bronze":
            run_bronze(args)
        elif stage == "silver":
            run_silver(args)
        elif stage == "gold":
            run_gold(args)
        elif stage == "model":
            run_model(args)
        elif stage == "poi":
            run_poi(args)
        elif stage in ("graph", "graph-model"):
            import subprocess
            import sys
            subprocess.run([sys.executable, "-m", "research.chicago.graph", "--out", args.out,
                            "--stage", "build" if stage == "graph" else "model"], check=True)


if __name__ == "__main__":
    main()
