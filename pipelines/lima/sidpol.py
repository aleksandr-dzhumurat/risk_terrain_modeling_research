"""
Crime data pipeline: SIDPOL (MININTER) police reports for Lima Metropolitana and Callao.

Source: public ArcGIS layer SIDPOL_DELITOS_TOTAL (the same source as ubika/src/ubika/referencias/sidpol.py,
but the layer has since moved from id 1 to 25 and its schema changed).

Layers (local Parquet, medallion style):

  bronze  data/lima/bronze/sidpol/anio=YYYY/mes=MM/part-0.parquet
          Records as the API returns them: original column names and types, plus
          ingestion metadata (_ingested_at, _run_id, _source_layer). One file per month, overwritten
          on each download, so re-running a month is idempotent.

  silver  data/lima/silver/delitos/anio=YYYY/mes=MM/part-0.parquet
          Lima province only (SILVER_PROVINCIAS). Cleaned and conformed: ASCII snake_case names, typed columns, timestamps as Lima local time,
          deduplicated on the grain below (keeps the latest fecha_actualizacion), trimmed text, INEI ubigeo as a
          6-character string, ubika crime category, and location-quality flags.
          Grain: one row per report x offence (id_dgc, id_tipo_hecho, id_subtipo_hecho, id_modalidad_hecho);
          a single report can list several offences. turno_hecho is when the crime happened,
          fecha_hora_registro when it was reported.

Police station names and addresses (comisaria_*) are never downloaded, following ubika's rule of
not storing comisarías or addresses.

Usage:
    uv run -m pipelines.lima.sidpol                  # download missing months + refresh the last 2, then silver
    uv run -m pipelines.lima.sidpol --desde 2026-06
    uv run -m pipelines.lima.sidpol --stage bronze
    uv run -m pipelines.lima.sidpol --refresh
    uv run -m pipelines.lima.sidpol --stage osm
    uv run -m pipelines.lima.sidpol --stage osm-silver
    uv run -m pipelines.lima.sidpol --stage gold

OSM stages and gold are in pipelines.lima.osm (plan: osm_implementation.md).
"""
from __future__ import annotations

import argparse
import datetime as dt
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import polars as pl
import requests

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import osm

log = logging.getLogger("pipeline")

ROOT = Path(__file__).resolve().parents[2]
BRONZE = ROOT / "data" / "lima" / "bronze" / "sidpol"
SILVER = ROOT / "data" / "lima" / "silver" / "delitos"

LAYER_ID = 25
SERVICE = "https://services6.arcgis.com/lMIZrqiJkpM748BR/arcgis/rest/services/SIDPOL_DELITOS_TOTAL/FeatureServer"
QUERY_URL = f"{SERVICE}/{LAYER_ID}/query"
PAGE_SIZE = 2000                       # maxRecordCount of the service
PROVINCIAS = ("LIMA", "CALLAO")
REFRESH_LAST_MONTHS = 2                # SIDPOL revises recent months; always re-download these

# Everything except comisaria_registro / ubic_comisaria_registro (station name and street address)
FIELDS = [
    "OBJECTID", "id_dgc", "ubigeo_cia_registro", "id_comisaria_registro", "fecha_hora_registro_hecho",
    "turno_hecho", "año_hecho", "mes_hecho", "dia_hecho", "ubigeo_hecho_delito", "lat_hecho", "long_hecho",
    "departamento_hecho", "provincia_hecho", "id_dist_hecho", "distrito_hecho", "id_materia_hecho",
    "materia_hecho", "id_tipo_hecho", "tipo_hecho", "id_subtipo_hecho", "subtipo_hecho",
    "id_modalidad_hecho", "modalidad_hecho", "fecha_actualizacion", "estado",
]

# Bounding box of Lima Metropolitana + Callao (same as ubika config.yaml → geocoding.caja)
BBOX = {"lat_min": -12.55, "lat_max": -11.55, "lon_min": -77.25, "lon_max": -76.60}
# Silver keeps only Lima province (Lima Metropolitana, 43 districts). Bronze still holds Callao too.
SILVER_PROVINCIAS = ("LIMA",)
SILVER_KEY = ["id_dgc", "id_tipo_hecho", "id_subtipo_hecho", "id_modalidad_hecho"]
# An exact coordinate shared by this many distinct reports this many times is a placeholder (e.g. district centroid), not a real place
STACKED_COORD_MIN = 10

# tipo_hecho → ubika category (from ubika/src/ubika/referencias/sidpol.py)
CATEGORIAS = {
    "PATRIMONIO (DELITO)": "patrimonio",
    "MODALIDAD POLICIAL DELITO CONTRA EL PATRIMONIO": "patrimonio",
    "VIDA, EL CUERPO Y LA SALUD (DELITO)": "violencia",
    "MODALIDAD POLICIAL DELITO CONTRA LA VIDA EL CUERPO Y LA SALUD": "violencia",
    "LIBERTAD (DELITO)": "violencia",
    "LEY DE VIOLENCIA CONTRA LA MUJER Y GRUPOS VULNERABLES": "violencia_familiar",
    "SEGURIDAD PUBLICA (DELITO)": "seguridad_publica",
    "TRAFICO ILICITO DE DROGAS": "seguridad_publica",
    "TRANQUILIDAD PUBLICA (DELITO)": "seguridad_publica",
    "FALTAS": "faltas",
}


# ── HTTP ─────────────────────────────────────────────────────

def session() -> requests.Session:
    s = requests.Session()
    retries = Retry(total=6, backoff_factor=2, status_forcelist=(429, 500, 502, 503, 504),
                    allowed_methods=("GET",))
    s.mount("https://", HTTPAdapter(max_retries=retries))
    s.headers["User-Agent"] = "crime-data-order/0.1 (open data MININTER)"
    return s


def query(s: requests.Session, **params) -> dict:
    r = s.get(QUERY_URL, params={**params, "f": "json"}, timeout=120)
    r.raise_for_status()
    j = r.json()
    if "error" in j:
        raise RuntimeError(f"ArcGIS error: {j['error']}")
    return j


def _sql_list(values: tuple[str, ...]) -> str:
    return ", ".join("'" + v.replace("'", "''") + "'" for v in values)


def base_where() -> str:
    return f"provincia_hecho IN ({_sql_list(PROVINCIAS)})"


def available_months(s: requests.Session) -> list[tuple[int, int, int]]:
    """(year, month, n_records) for every month the source has, oldest first."""
    stat = '[{"statisticType":"count","onStatisticField":"OBJECTID","outStatisticFieldName":"n"}]'
    j = query(s, where=base_where(), groupByFieldsForStatistics="año_hecho,mes_hecho", outStatistics=stat)
    rows = [(f["attributes"]["año_hecho"], f["attributes"]["mes_hecho"], f["attributes"]["n"])
            for f in j.get("features", [])]
    return sorted(r for r in rows if r[0] is not None and r[1] is not None)


# ── Bronze ───────────────────────────────────────────────────

def bronze_path(year: int, month: int) -> Path:
    return BRONZE / f"anio={year}" / f"mes={month:02d}" / "part-0.parquet"


def download_month(s: requests.Session, year: int, month: int, run_id: str) -> int:
    """Download one month with keyset pagination on OBJECTID and write it as a bronze file."""
    where = f"{base_where()} AND año_hecho = {year} AND mes_hecho = {month}"
    last_oid, records = 0, []
    while True:
        j = query(s, where=f"{where} AND OBJECTID > {last_oid}", outFields=",".join(FIELDS),
                  orderByFields="OBJECTID ASC", resultRecordCount=PAGE_SIZE, returnGeometry="false")
        page = [f["attributes"] for f in j.get("features", [])]
        if not page:
            break
        records.extend(page)
        last_oid = max(a["OBJECTID"] for a in page)
        time.sleep(0.2)

    # Explicit schema: raw values, nothing parsed yet (timestamps stay as the API's strings)
    schema = {f: pl.String for f in FIELDS}
    schema.update({f: pl.Int64 for f in FIELDS if f == "OBJECTID" or f.startswith(("id_", "ubigeo_"))
                   or f in ("año_hecho", "mes_hecho", "dia_hecho", "estado")})
    schema.update({"id_dist_hecho": pl.String, "lat_hecho": pl.Float64, "long_hecho": pl.Float64})
    df = pl.DataFrame(records, schema=schema, orient="row") if records else pl.DataFrame(schema=schema)
    df = df.with_columns(
        pl.lit(dt.datetime.now(dt.timezone.utc)).alias("_ingested_at"),
        pl.lit(run_id).alias("_run_id"),
        pl.lit(f"SIDPOL_DELITOS_TOTAL/{LAYER_ID}").alias("_source_layer"),
    )

    path = bronze_path(year, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.write_parquet(tmp)
    tmp.replace(path)                  # atomic: a failed run never leaves a half-written month
    return df.height


def run_bronze(desde: tuple[int, int] | None, refresh: bool, workers: int) -> None:
    s, run_id = session(), uuid.uuid4().hex[:12]
    months = [m for m in available_months(s) if desde is None or (m[0], m[1]) >= desde]
    if not months:
        log.warning("Source returned no months for %s", PROVINCIAS)
        return
    recent = {(y, m) for y, m, _ in months[-REFRESH_LAST_MONTHS:]}
    todo = [(y, m, n) for y, m, n in months
            if refresh or (y, m) in recent or not bronze_path(y, m).exists()]
    log.info("Bronze: %d months available, %d to download (run %s)", len(months), len(todo), run_id)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download_month, session(), y, m, run_id): (y, m, n) for y, m, n in todo}
        for fut in as_completed(futures):
            y, m, expected = futures[fut]
            got = fut.result()
            flag = "" if got == expected else f"  (source count said {expected:,})"
            log.info("  bronze %d-%02d: %s rows%s", y, m, f"{got:,}", flag)


# ── Silver ───────────────────────────────────────────────────

def _clean_text(col: str) -> pl.Expr:
    """Trim, collapse inner whitespace, empty → null."""
    e = pl.col(col).str.strip_chars().str.replace_all(r"\s+", " ")
    return pl.when(e == "").then(None).otherwise(e).alias(col)


def _local_ts(col: str) -> pl.Expr:
    # The API labels timestamps +00:00, but the wall clock is Lima local time: registrations bottom out
    # around 03h and peak at 20–22h as-is. Keep the wall clock and drop the bogus offset.
    return pl.col(col).str.slice(0, 19).str.to_datetime("%Y-%m-%dT%H:%M:%S", strict=False)


def to_silver(bronze: pl.LazyFrame) -> pl.LazyFrame:
    in_bbox = (pl.col("latitud").is_between(BBOX["lat_min"], BBOX["lat_max"])
               & pl.col("longitud").is_between(BBOX["lon_min"], BBOX["lon_max"]))
    return (
        bronze
        .rename({"año_hecho": "anio", "mes_hecho": "mes", "dia_hecho": "dia",
                 "lat_hecho": "latitud", "long_hecho": "longitud", "OBJECTID": "source_objectid"})
        .with_columns(
            _local_ts("fecha_hora_registro_hecho").alias("fecha_hora_registro"),
            _local_ts("fecha_actualizacion").alias("actualizado_fuente"),
            *[_clean_text(c) for c in ("turno_hecho", "departamento_hecho", "provincia_hecho", "distrito_hecho",
                                       "materia_hecho", "tipo_hecho", "subtipo_hecho", "modalidad_hecho")],
            pl.coalesce(pl.col("id_dist_hecho").str.strip_chars(),
                        pl.col("ubigeo_hecho_delito").cast(pl.String))
              .str.zfill(6).alias("ubigeo"),
        )
        # Grain: one row per report x offence. A report (id_dgc) lists several modalities, e.g. physical and
        # psychological violence, as separate source rows, so id_dgc alone is NOT unique.
        .filter(pl.col("id_dgc").is_not_null() & pl.col("fecha_hora_registro").is_not_null()
                & pl.col("provincia_hecho").is_in(SILVER_PROVINCIAS))
        .sort("actualizado_fuente", nulls_last=False)
        .unique(subset=SILVER_KEY, keep="last", maintain_order=False)
        .with_columns(
            pl.col("tipo_hecho").str.to_uppercase().replace_strict(CATEGORIAS, default="otros").alias("categoria"),
            pl.col("turno_hecho").str.to_lowercase(),
            in_bbox.fill_null(False).alias("en_lima"),
            (pl.col("id_dgc").n_unique().over("latitud", "longitud") >= STACKED_COORD_MIN).fill_null(False).alias("coord_apilada"),
        )
        .with_columns(
            (pl.col("en_lima") & ~pl.col("coord_apilada")).alias("tiene_ubicacion"),
            pl.col("anio").cast(pl.Int16), pl.col("mes").cast(pl.Int8), pl.col("dia").cast(pl.Int8),
            pl.lit(dt.datetime.now(dt.timezone.utc)).alias("_processed_at"),
        )
        .select(
            "id_dgc", "fecha_hora_registro", "anio", "mes", "dia", "turno_hecho",
            "departamento_hecho", "provincia_hecho", "ubigeo", "distrito_hecho",
            "id_materia_hecho", "materia_hecho", "id_tipo_hecho", "tipo_hecho",
            "id_subtipo_hecho", "subtipo_hecho", "id_modalidad_hecho", "modalidad_hecho", "categoria",
            "latitud", "longitud", "en_lima", "coord_apilada", "tiene_ubicacion",
            "id_comisaria_registro", "ubigeo_cia_registro", "estado", "actualizado_fuente",
            "source_objectid", "_ingested_at", "_run_id", "_processed_at",
        )
    )


def run_silver(desde: tuple[int, int] | None) -> None:
    files = sorted(BRONZE.glob("anio=*/mes=*/part-0.parquet"))
    if not files:
        log.warning("Silver: no bronze files under %s; run the bronze stage first", BRONZE)
        return
    # Silver is rebuilt from all of bronze: dedup and stacked-coordinate detection need the full picture
    df = to_silver(pl.scan_parquet(files, hive_partitioning=False)).collect()
    if desde:
        df = df.filter(pl.col("anio").cast(pl.Int32) * 100 + pl.col("mes") >= desde[0] * 100 + desde[1])

    for (year, month), part in df.partition_by(["anio", "mes"], as_dict=True).items():
        path = SILVER / f"anio={year}" / f"mes={month:02d}" / "part-0.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".parquet.tmp")
        part.sort("fecha_hora_registro", "id_dgc").write_parquet(tmp)
        tmp.replace(path)

    bronze_rows = pl.scan_parquet(files).select(pl.len()).collect().item()
    log.info("Silver: %s rows from %s bronze rows (%s rows dropped: other provinces, duplicates, invalid)",
             f"{df.height:,}", f"{bronze_rows:,}", f"{bronze_rows - df.height:,}" if not desde else "n/a")
    log.info("  with usable location: %.1f%%  |  outside Lima bbox: %s  |  stacked coords: %s",
             100 * df["tiene_ubicacion"].mean(), f"{(~df['en_lima']).sum():,}", f"{df['coord_apilada'].sum():,}")
    other = df.filter(pl.col("categoria") == "otros")["tipo_hecho"].value_counts(sort=True).head(5)
    if other.height:
        log.info("  top tipo_hecho mapped to 'otros':\n%s", other)


# ── Entry point ──────────────────────────────────────────────

def _year_month(value: str) -> tuple[int, int]:
    d = dt.date.fromisoformat(value + "-01" if len(value) == 7 else value)
    return d.year, d.month


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="SIDPOL crime data → bronze → silver (local Parquet).")
    p.add_argument("--stage", choices=("bronze", "silver", "osm", "osm-silver", "gold", "all"), default="all")
    p.add_argument("--desde", type=_year_month, help="first month to process, YYYY-MM")
    p.add_argument("--refresh", action="store_true", help="re-download every month, not only missing/recent")
    p.add_argument("--workers", type=int, default=4, help="parallel month downloads (default 4)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")

    start = time.perf_counter()
    if args.stage in ("bronze", "all"):
        run_bronze(args.desde, args.refresh, args.workers)
    if args.stage in ("silver", "all"):
        run_silver(args.desde)
    if args.stage in ("osm", "all"):
        osm.run_bronze(BBOX, args.refresh)
    if args.stage in ("osm-silver", "all"):
        osm.run_silver(BBOX)
    if args.stage in ("gold", "all"):
        osm.run_gold()
    log.info("Done in %.1fs", time.perf_counter() - start)
    print_summary()


def print_summary() -> None:
    """Final count of collected incidents, read from silver (falls back to bronze if silver is missing)."""
    silver = sorted(SILVER.glob("anio=*/mes=*/part-0.parquet"))
    bronze = sorted(BRONZE.glob("anio=*/mes=*/part-0.parquet"))
    if silver:
        s = (pl.scan_parquet(silver)
             .select(pl.len().alias("rows"), pl.col("id_dgc").n_unique().alias("reports"),
                     pl.col("fecha_hora_registro").min().alias("first"),
                     pl.col("fecha_hora_registro").max().alias("last"))
             .collect().row(0, named=True))
        print(f"\nIncidents collected: {s['reports']:,} police reports ({s['rows']:,} offence records)"
              f"  |  {s['first']:%Y-%m-%d} → {s['last']:%Y-%m-%d}")
    elif bronze:
        n = pl.scan_parquet(bronze).select(pl.len()).collect().item()
        print(f"\nIncidents collected: {n:,} raw records in bronze (silver not built yet)")
    else:
        print("\nIncidents collected: 0 (no data yet)")
    if line := osm.summary_line():
        print(line)


if __name__ == "__main__":
    main()
