"""
OpenStreetMap context for the crime points. Plan: osm_implementation.md.

  bronze  data/lima/bronze/osm/snapshot=YYYY-MM-DD/{peru-latest,lima}.osm.pbf
          Geofabrik Peru dump as-is + Lima bbox cut (osmium). snapshot = Geofabrik Last-Modified date.

  silver  data/lima/silver/osm_pois/snapshot=YYYY-MM-DD/part-0.parquet
          One row per POI with a project category. Ways/relations → centroid, plus area_m2 and
          the polygon as WKB (used by gold for distance to the edge). No roads (decision in the plan),
          except highway=bus_stop, which is a transport point.

  gold    data/lima/gold/delitos_contexto/anio=YYYY/mes=MM/part-0.parquet
          Every silver/delitos row + per category: dist_<cat>_m (to the nearest object, to its edge for
          polygons, computed exactly with shapely in UTM 18S) and n_<cat>_50m (objects within POI_RADIUS_M).
          Null when the crime has no usable location.

Data © OpenStreetMap contributors, ODbL.
"""
from __future__ import annotations

import datetime as dt
import email.utils
import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import requests

log = logging.getLogger("pipeline.osm")

ROOT = Path(__file__).resolve().parents[2]
BRONZE = ROOT / "data" / "lima" / "bronze" / "osm"
SILVER = ROOT / "data" / "lima" / "silver" / "osm_pois"
GOLD = ROOT / "data" / "lima" / "gold" / "delitos_contexto"
SILVER_DELITOS = ROOT / "data" / "lima" / "silver" / "delitos"

GEOFABRIK_URL = "https://download.geofabrik.de/south-america/peru-latest.osm.pbf"
REFRESH_DAYS = 30                      # POI change slowly; a monthly snapshot is enough
POI_RADIUS_M = 50                      # decision in osm_implementation.md, section 4
DEDUP_RADIUS_M = 30                    # same category + same name within 30 m → one object
PARK_MIN_AREA_M2 = 200                 # verges and planters are not parks (same as ubika)
UTM_18S = 32718                        # metric CRS for Lima: areas and centroids
EARTH_R = 6_371_008.8                  # mean Earth radius, m (haversine in dedup)

# (tag key, tag value, category), in priority order: the first match wins
RULES = [
    ("amenity", "police", "policia"),
    ("public_transport", "station", "transporte"),
    ("railway", "station", "transporte"),
    ("amenity", "bus_station", "transporte"),
    ("highway", "bus_stop", "transporte"),
    ("amenity", "marketplace", "mercado"),
    ("shop", "supermarket", "mercado"),
    ("shop", "mall", "mercado"),
    ("amenity", "bank", "banco"),
    ("amenity", "atm", "banco"),
    ("amenity", "bar", "ocio_nocturno"),
    ("amenity", "pub", "ocio_nocturno"),
    ("amenity", "nightclub", "ocio_nocturno"),
    ("amenity", "restaurant", "restaurante"),
    ("amenity", "cafe", "restaurante"),
    ("amenity", "fast_food", "restaurante"),
    ("amenity", "school", "educacion"),
    ("amenity", "university", "educacion"),
    ("amenity", "college", "educacion"),
    ("amenity", "hospital", "salud"),
    ("amenity", "clinic", "salud"),
    ("amenity", "pharmacy", "salud"),
    ("shop", "chemist", "salud"),
    ("leisure", "park", "parque"),
    ("leisure", "fitness_centre", "gimnasio"),
]
CATEGORIES = list(dict.fromkeys(c for _, _, c in RULES))
PYROSM_FILTER: dict[str, list[str]] = {}
for _k, _v, _ in RULES:
    PYROSM_FILTER.setdefault(_k, []).append(_v)


# ── Bronze ───────────────────────────────────────────────────

def _snapshots(base: Path, marker: str) -> list[Path]:
    return sorted(p.parent for p in base.glob(f"snapshot=*/{marker}"))


def latest_snapshot(base: Path, marker: str) -> Path | None:
    snaps = _snapshots(base, marker)
    return snaps[-1] if snaps else None


def _snapshot_date(path: Path) -> dt.date:
    return dt.date.fromisoformat(path.name.split("=", 1)[1])


def run_bronze(bbox: dict, refresh: bool) -> Path:
    if shutil.which("osmium") is None:
        raise SystemExit("osmium not found: install it with `brew install osmium-tool` (or apt install osmium-tool)")
    last = latest_snapshot(BRONZE, "lima.osm.pbf")
    if last and not refresh and (dt.date.today() - _snapshot_date(last)).days <= REFRESH_DAYS:
        log.info("OSM bronze: snapshot %s is ≤ %d days old, skipping download", last.name, REFRESH_DAYS)
        return last

    s = requests.Session()
    s.headers["User-Agent"] = "crime-data-order/0.1"
    head = s.head(GEOFABRIK_URL, allow_redirects=True, timeout=60)
    head.raise_for_status()
    modified = email.utils.parsedate_to_datetime(head.headers["Last-Modified"]).date()
    snap = BRONZE / f"snapshot={modified.isoformat()}"
    peru, lima = snap / "peru-latest.osm.pbf", snap / "lima.osm.pbf"
    snap.mkdir(parents=True, exist_ok=True)

    if not peru.exists():
        log.info("OSM bronze: downloading %s (%.0f MB)", GEOFABRIK_URL, int(head.headers["Content-Length"]) / 1e6)
        tmp = peru.with_suffix(".pbf.tmp")
        with s.get(GEOFABRIK_URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        tmp.replace(peru)

    tmp = snap / "lima.tmp.osm.pbf"
    subprocess.run(["osmium", "extract", "-b",
                    f"{bbox['lon_min']},{bbox['lat_min']},{bbox['lon_max']},{bbox['lat_max']}",
                    str(peru), "-o", str(tmp), "--overwrite"], check=True, capture_output=True)
    tmp.replace(lima)
    log.info("OSM bronze: %s ready (lima.osm.pbf %.0f MB)", snap.name, lima.stat().st_size / 1e6)
    return snap


# ── Silver ───────────────────────────────────────────────────

def _categorize(gdf) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cat = np.full(len(gdf), None, dtype=object)
    key = np.full(len(gdf), None, dtype=object)
    val = np.full(len(gdf), None, dtype=object)
    for k, v, c in reversed(RULES):                 # reversed: higher-priority rules overwrite
        if k not in gdf.columns:
            continue
        hit = (gdf[k] == v).to_numpy()
        cat[hit], key[hit], val[hit] = c, k, v
    return cat, key, val


def _haversine_m(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(a))


def dedup(df: pl.DataFrame) -> pl.DataFrame:
    """Same category + same name within DEDUP_RADIUS_M → keep one (the polygon if there is one: it has the area)."""
    df = df.with_row_index("_i").sort(pl.col("area_m2").is_null(), "osm_id")
    drop: set[int] = set()
    named = df.filter(pl.col("nombre").is_not_null())
    for _, g in named.group_by("categoria", pl.col("nombre").str.to_lowercase()):
        if g.height < 2:
            continue
        idx, lat, lon = g["_i"].to_numpy(), g["latitud"].to_numpy(), g["longitud"].to_numpy()
        kept: list[int] = []
        for j in range(g.height):
            if kept and (_haversine_m(lat[j], lon[j], lat[kept], lon[kept]) <= DEDUP_RADIUS_M).any():
                drop.add(int(idx[j]))
            else:
                kept.append(j)
    return df.filter(~pl.col("_i").is_in(list(drop))).drop("_i")


def run_silver(bbox: dict) -> Path:
    from pyrosm import OSM                          # heavy import (geopandas); only when this stage runs

    snap = latest_snapshot(BRONZE, "lima.osm.pbf")
    if snap is None:
        raise SystemExit("No OSM bronze snapshot: run `uv run -m pipelines.lima.sidpol --stage osm` first")
    gdf = OSM(str(snap / "lima.osm.pbf")).get_pois(custom_filter=PYROSM_FILTER)
    read = len(gdf)
    gdf["categoria"], gdf["tag_key"], gdf["tag_value"] = _categorize(gdf)
    gdf = gdf[gdf["categoria"].notna()].copy()
    no_category = read - len(gdf)

    utm = gdf.to_crs(UTM_18S)
    is_poly = utm.geom_type.isin(["Polygon", "MultiPolygon"]).to_numpy()
    area = np.where(is_poly, utm.geometry.area.to_numpy(), np.nan)
    centroids = utm.geometry.centroid.to_crs(4326)
    wkb = [g.wkb if p else None for g, p in zip(gdf.geometry, is_poly)]

    df = pl.DataFrame({
        "osm_id": [f"{t}/{i}" for t, i in zip(gdf["osm_type"], gdf["id"])],
        "categoria": gdf["categoria"].astype(str).tolist(),
        "tag_key": gdf["tag_key"].astype(str).tolist(),
        "tag_value": gdf["tag_value"].astype(str).tolist(),
        "nombre": [n if isinstance(n, str) and n.strip() else None for n in gdf["name"]],
        "latitud": centroids.y.to_numpy(),
        "longitud": centroids.x.to_numpy(),
        "area_m2": area,
        "geometry_wkb": wkb,
    }, schema_overrides={"geometry_wkb": pl.Binary}).with_columns(
        pl.col("nombre").str.strip_chars(),
        pl.col("area_m2").fill_nan(None).round(1),
    )

    in_bbox = (pl.col("latitud").is_between(bbox["lat_min"], bbox["lat_max"])
               & pl.col("longitud").is_between(bbox["lon_min"], bbox["lon_max"]))
    small_park = (pl.col("categoria") == "parque") & (pl.col("area_m2").is_null()
                                                      | (pl.col("area_m2") < PARK_MIN_AREA_M2))
    before = df.height
    df = df.filter(in_bbox & ~small_park)
    out_or_small = before - df.height
    before = df.height
    df = dedup(df)
    dups = before - df.height
    df = df.with_columns(
        pl.lit(_snapshot_date(snap)).alias("snapshot_date"),
    ).select("osm_id", "categoria", "tag_key", "tag_value", "nombre", "latitud", "longitud",
             "area_m2", "geometry_wkb", "snapshot_date").sort("categoria", "osm_id")

    out = SILVER / snap.name / "part-0.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".parquet.tmp")
    df.write_parquet(tmp)
    tmp.replace(out)
    log.info("OSM silver: %s POIs from %s pyrosm objects (dropped: %s without category, "
             "%s outside bbox or small parks, %s duplicates)",
             f"{df.height:,}", f"{read:,}", f"{no_category:,}", f"{out_or_small:,}", f"{dups:,}")
    log.info("  by category: %s", ", ".join(f"{c} {n:,}" for c, n in
                                            df["categoria"].value_counts(sort=True).iter_rows()))
    return out


# ── Gold ─────────────────────────────────────────────────────

def _to_utm(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    import pyproj
    return pyproj.Transformer.from_crs(4326, UTM_18S, always_xy=True).transform(lon, lat)


def poi_geometries_utm(pois: pl.DataFrame):
    """Polygons from WKB, everything else as its point; all in UTM 18S metres."""
    import shapely

    x, y = _to_utm(pois["longitud"].to_numpy(), pois["latitud"].to_numpy())
    geoms = shapely.points(x, y)
    wkb = pois["geometry_wkb"].to_list()
    poly_idx = [i for i, w in enumerate(wkb) if w is not None]
    if poly_idx:
        polys = shapely.from_wkb([wkb[i] for i in poly_idx])
        polys = shapely.transform(polys, lambda c: np.column_stack(_to_utm(c[:, 0], c[:, 1])))
        geoms[poly_idx] = polys
    return geoms


def poi_features(lat: np.ndarray, lon: np.ndarray, pois: pl.DataFrame) -> dict[str, np.ndarray]:
    """dist_<cat>_m (to the nearest object; to the polygon edge, 0 inside it) and n_<cat>_50m
    (objects within POI_RADIUS_M) for each (lat, lon). Exact planar distances in UTM 18S."""
    import shapely

    x, y = _to_utm(lon, lat)
    pts = shapely.points(x, y)
    out: dict[str, np.ndarray] = {}
    for cat in CATEGORIES:
        p = pois.filter(pl.col("categoria") == cat)
        dist = np.full(len(pts), np.nan)
        count = np.zeros(len(pts), dtype=np.int32)
        if not p.is_empty():
            tree = shapely.STRtree(poi_geometries_utm(p))
            (src, _), d = tree.query_nearest(pts, return_distance=True, all_matches=False)
            dist[src] = d
            near = tree.query(pts, predicate="dwithin", distance=POI_RADIUS_M)
            count = np.bincount(near[0], minlength=len(pts)).astype(np.int32)
        out[f"dist_{cat}_m"] = np.round(dist, 1)
        out[f"n_{cat}_{POI_RADIUS_M}m"] = count
    return out


def run_gold() -> None:
    poi_file = latest_snapshot(SILVER, "part-0.parquet")
    files = sorted(SILVER_DELITOS.glob("anio=*/mes=*/part-0.parquet"))
    if poi_file is None or not files:
        raise SystemExit("Gold needs silver/delitos and silver/osm_pois: run the earlier stages first")
    pois = pl.read_parquet(poi_file / "part-0.parquet")
    delitos = pl.read_parquet(files)

    # Features once per distinct located coordinate, then joined back to every row
    coords = delitos.filter("tiene_ubicacion").select("latitud", "longitud").unique()
    feats = poi_features(coords["latitud"].to_numpy(), coords["longitud"].to_numpy(), pois)
    coords = coords.with_columns(pl.lit(True).alias("_located"), *[pl.Series(k, v) for k, v in feats.items()])
    snapshot = pois["snapshot_date"][0]
    gold = (delitos.join(coords, on=["latitud", "longitud"], how="left")
            # a coordinate shared by a located and a non-located row must not leak features to the latter
            .with_columns([pl.when(pl.col("tiene_ubicacion")).then(pl.col(k)).otherwise(None).alias(k) for k in feats])
            .drop("_located")
            .with_columns(pl.lit(snapshot).alias("osm_snapshot")))
    assert gold.height == delitos.height, "gold must keep every silver row"

    for (year, month), part in gold.partition_by(["anio", "mes"], as_dict=True).items():
        path = GOLD / f"anio={year}" / f"mes={month:02d}" / "part-0.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        part.sort("fecha_hora_registro", "id_dgc").write_parquet(tmp)
        tmp.replace(path)

    located = gold.filter("tiene_ubicacion")
    log.info("Gold: %s rows (%s located) × %d POI categories, radius %d m, OSM snapshot %s",
             f"{gold.height:,}", f"{located.height:,}", len(CATEGORIES), POI_RADIUS_M, snapshot)
    n = f"_{POI_RADIUS_M}m"
    log.info("  share of located rows with ≥1 object within %d m: %s", POI_RADIUS_M, ", ".join(
        f"{c} {100 * (located[f'n_{c}{n}'] > 0).mean():.1f}%" for c in CATEGORIES))

    # Check from the plan: are the stacked placeholder points police-station coordinates?
    stacked = delitos.filter(pl.col("en_lima") & pl.col("coord_apilada")).select("latitud", "longitud").unique()
    if stacked.height:
        d = poi_features(stacked["latitud"].to_numpy(), stacked["longitud"].to_numpy(),
                         pois.filter(pl.col("categoria") == "policia"))["dist_policia_m"]
        log.info("  coord_apilada check: %d stacked points, %.0f%% within %d m of an OSM police station "
                 "(median %.0f m)", stacked.height, 100 * (d <= POI_RADIUS_M).mean(), POI_RADIUS_M, np.median(d))


def summary_line() -> str | None:
    snap = latest_snapshot(SILVER, "part-0.parquet")
    if snap is None:
        return None
    n = pl.scan_parquet(snap / "part-0.parquet").select(pl.len()).collect().item()
    return f"OSM POIs: {n:,} ({snap.name})"
