"""
Map of Lima crime reports from the silver layer → map.html (interactive, folium) and map.png (screenshot).

One point per police report (id_dgc) with a usable location (tiene_ubicacion), colored by category.
The PNG is rendered by headless Google Chrome, so no Selenium/driver is needed.

Usage:
    uv run -m pipelines.lima.map                    # all of silver
    uv run -m pipelines.lima.map --desde 2026-09     # only from Sept 2026
    uv run python -m pipelines.lima.map --poi policia  # overlay OSM police stations
"""
from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import folium
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
SILVER = ROOT / "data" / "lima" / "silver" / "delitos"
OSM_POIS = ROOT / "data" / "lima" / "silver" / "osm_pois"
POI_STYLE = {"color": "#111111", "fill_color": "#ffffff"}   # hollow-looking black-ringed dots, distinct from crimes
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Category → color (most frequent first, so rarer categories are drawn on top)
COLORS = {
    "patrimonio": "#2a78d6",          # property crime
    "violencia_familiar": "#d6452a",  # domestic violence
    "seguridad_publica": "#e0a000",   # public safety / drugs
    "violencia": "#8e2ad6",           # violence against persons
    "faltas": "#2aa84a",
    "otros": "#666666",
}
LABELS = {
    "patrimonio": "Property", "violencia_familiar": "Domestic violence",
    "seguridad_publica": "Public safety", "violencia": "Violence",
    "faltas": "Misdemeanours", "otros": "Other",
}


def load_points(desde: tuple[int, int] | None) -> pl.DataFrame:
    df = pl.scan_parquet(sorted(SILVER.glob("anio=*/mes=*/part-0.parquet"))).filter("tiene_ubicacion")
    if desde:
        df = df.filter(pl.col("anio").cast(pl.Int32) * 100 + pl.col("mes") >= desde[0] * 100 + desde[1])
    return (
        df.select("id_dgc", "latitud", "longitud", "categoria")
        .unique("id_dgc", keep="first")          # one point per report, not per offence
        .with_columns(pl.col("latitud").round(5), pl.col("longitud").round(5))
        .collect()
    )


def build_map(points: pl.DataFrame, poi_categories: list[str] | None = None) -> folium.Map:
    m = folium.Map(location=[-12.06, -77.03], zoom_start=11, tiles=None, prefer_canvas=True, control_scale=True)
    # OSM tiles need no API key (CartoDB now does). Muted so the points stand out.
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap", opacity=0.55, control=False).add_to(m)
    # Frame the city, ignoring the sparse 0.5% tails (e.g. Pucusana far south)
    q = points.select(*(pl.col(c).quantile(x).alias(f"{c}{x}") for c in ("latitud", "longitud")
                        for x in (0.005, 0.995))).row(0)
    m.fit_bounds([[q[0], q[2]], [q[1], q[3]]])

    order = {c: i for i, c in enumerate(COLORS)}
    for cat, part in sorted(points.partition_by("categoria", as_dict=True).items(),
                            key=lambda kv: order.get(kv[0][0], 99)):
        cat = cat[0]
        # One GeoJSON layer per category keeps the HTML small (no per-marker JS) and adds a layer toggle
        features = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]}, "properties": {}}
                    for lat, lon in part.select("latitud", "longitud").iter_rows()]
        color = COLORS.get(cat, "#666666")
        folium.GeoJson(
            {"type": "FeatureCollection", "features": features},
            name=f"{LABELS.get(cat, cat)} ({part.height:,})",
            marker=folium.CircleMarker(radius=1.2, weight=0, fill=True, fill_color=color, fill_opacity=0.35),
        ).add_to(m)

    if poi_categories:
        add_poi_layers(m, poi_categories)
    folium.LayerControl(collapsed=False).add_to(m)
    counts = points["categoria"].value_counts(sort=True).iter_rows()
    legend = "".join(
        f'<div><span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
        f'background:{COLORS.get(c, "#666")};margin-right:6px"></span>{LABELS.get(c, c)}: {n:,}</div>'
        for c, n in counts)
    m.get_root().html.add_child(folium.Element(
        f'<div style="position:fixed;top:12px;left:60px;z-index:9999;background:white;padding:10px 12px;'
        f'border-radius:6px;box-shadow:0 1px 4px rgba(0,0,0,.3);font:13px sans-serif">'
        f'<b>Lima crime reports (SIDPOL)</b><br>{points.height:,} reports with location<br><br>{legend}</div>'))
    return m


def add_poi_layers(m: folium.Map, categories: list[str]) -> None:
    """OSM POIs from silver/osm_pois (latest snapshot) as black-ringed dots, one toggleable layer per category."""
    snaps = sorted(OSM_POIS.glob("snapshot=*/part-0.parquet"))
    if not snaps:
        raise SystemExit("No silver/osm_pois: run `uv run -m pipelines.lima.sidpol --stage osm-silver` first")
    pois = pl.read_parquet(snaps[-1]).filter(pl.col("categoria").is_in(categories))
    missing = set(categories) - set(pois["categoria"].unique())
    if missing:
        raise SystemExit(f"Unknown or empty POI categories: {', '.join(sorted(missing))}")
    for (cat,), part in pois.partition_by("categoria", as_dict=True).items():
        features = [{"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]},
                     "properties": {"nombre": n or ""}}
                    for lat, lon, n in part.select("latitud", "longitud", "nombre").iter_rows()]
        folium.GeoJson(
            {"type": "FeatureCollection", "features": features},
            name=f"OSM · {cat} ({part.height:,})",
            marker=folium.CircleMarker(radius=4, weight=1.5, color=POI_STYLE["color"], fill=True,
                                       fill_color=POI_STYLE["fill_color"], fill_opacity=0.9),
            tooltip=folium.GeoJsonTooltip(fields=["nombre"], labels=False),
        ).add_to(m)


def screenshot(html: Path, png: Path, size: tuple[int, int]) -> None:
    subprocess.run([
        CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars",
        f"--window-size={size[0]},{size[1]}",
        "--virtual-time-budget=30000",          # give tiles and 100k+ points time to load and draw
        f"--screenshot={png}", html.as_uri(),
    ], check=True, capture_output=True, timeout=180)


def _year_month(value: str) -> tuple[int, int]:
    y, m = value.split("-")[:2]
    return int(y), int(m)


def main() -> None:
    p = argparse.ArgumentParser(description="Plot silver-layer crime points on a folium map.")
    p.add_argument("--desde", type=_year_month, help="first month, YYYY-MM")
    p.add_argument("--out", default="map", help="output name without extension (default: map)")
    p.add_argument("--size", default="1600x1600", help="PNG size WxH (default 1600x1600)")
    p.add_argument("--poi", type=lambda v: [c.strip() for c in v.split(",") if c.strip()],
                   help="OSM POI categories to overlay, comma-separated (e.g. transporte,policia)")
    args = p.parse_args()

    t = time.perf_counter()
    points = load_points(args.desde)
    if points.is_empty():
        raise SystemExit("No points: run `uv run -m pipelines.lima.sidpol` first.")
    html, png = ROOT / f"{args.out}.html", ROOT / f"{args.out}.png"
    build_map(points, args.poi).save(html)
    screenshot(html, png, tuple(int(x) for x in args.size.split("x")))
    print(f"{points.height:,} points → {html.name} ({html.stat().st_size / 1e6:.1f} MB), "
          f"{png.name}  in {time.perf_counter() - t:.1f}s")


if __name__ == "__main__":
    main()
