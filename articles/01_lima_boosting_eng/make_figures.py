#!/usr/bin/env python3
"""Figures F01-F15 (buildable subset) for articles/01_lima_boosting, from local frozen artifacts only.

Rules (ARTICLE_01 plan §4): no synthetic statistics; every test-set number comes from frozen
predictions / metrics pulled from completed Nebius runs; day selections follow pre-registered
deterministic rules; evaluation helpers are copied verbatim from crime_h3/evaluate.py so the
figures match the project evaluator exactly.

Run: uv run python articles/01_lima_boosting_eng/make_figures.py
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import h3
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.patches import Rectangle
from scipy import sparse

sns.set_theme(style="white", context="notebook", font="DejaVu Sans", rc={
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": "#7d7d7d", "axes.linewidth": 0.8,
})
C_MAIN, C_MAIN_L, C_ACCENT, C_GREEN = "#2f6db3", "#7ba7d1", "#c1673b", "#569a6c"

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/lima/h3/res8/stshn"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ---- frozen artifacts ----
X = np.load(D / "X_counts.npy")                                    # [302, 2120, 5] uint16
DAYS = pl.read_parquet(D / "days.parquet")
CELLS = pl.read_parquet(ROOT / "data/lima/h3/res8/cells.parquet")        # cell, lat, lon, parent
STATIC = pl.read_parquet(ROOT / "data/lima/h3/res8/static_features.parquet")
MET = json.loads((D / "metrics_baselines_day.json").read_text())
CH = json.loads((D / "categories.json").read_text())

R = X.shape[1]
TRB, VA, VB, TA, TB = 30, 219, 258, 265, 302                        # warmup|train end|val|test
YCNT = X.sum(2).astype(np.float64)                                  # any-channel counts [302, R]
YANY = (YCNT > 0).astype(np.float64)
Y_TEST = YCNT[TA:TB]
DATES = DAYS["date"].to_list()
CHS = CH["channels"]

PRED = {n: np.load(D / f"pred_test_{n}.npy") for n in
        ["ewm_30", "ewm_7", "fixed_map", "upd_map", "hist_rate", "gbm"]}

LAT, LON = CELLS["lat"].to_numpy(), CELLS["lon"].to_numpy()
ASPECT = 1.0 / np.cos(np.deg2rad(np.nanmean(LAT)))
CMAP = "cividis"

# ---- evaluation helpers: verbatim logic from crime_h3/evaluate.py ----


def top_idx(p: np.ndarray, k: float) -> np.ndarray:
    n_top = max(1, int(round(k * p.shape[1])))
    return np.argsort(-p, axis=1, kind="stable")[:, :n_top]


def day_hits_events(p: np.ndarray, y: np.ndarray, k: float):
    return np.take_along_axis(y, top_idx(p, k), axis=1).sum(1), y.sum(1)


def paired_pai_diff(p_a, p_b, y, k=0.05, n_boot=10000, seed=0):
    ha, ev = day_hits_events(p_a, y, k)
    hb, _ = day_hits_events(p_b, y, k)
    idx = np.random.default_rng(seed).integers(0, len(ha), (n_boot, len(ha)))
    ea = ev[idx].sum(1)
    d = (ha[idx].sum(1) / np.maximum(ea, 1) - hb[idx].sum(1) / np.maximum(ea, 1)) / k
    return {"diff": float((ha.sum() - hb.sum()) / max(ev.sum(), 1) / k),
            "lo": float(np.quantile(d, 0.025)), "hi": float(np.quantile(d, 0.975))}


def pooled_pai(p, y, k):
    h, e = day_hits_events(p, y, k)
    return h.sum() / max(e.sum(), 1) / k


# ---- map helpers ----
HEX = []  # polygons in (lon, lat)
for c in CELLS["cell"]:
    b = h3.cell_to_boundary(c)
    HEX.append([(lo, la) for la, lo in b] + [(b[0][1], b[0][0])])

_BOUND = json.loads((ROOT / "data/lima/h3/res8/boundary.geojson").read_text())["features"][0]
_BOUND = _BOUND["geometry"]["coordinates"]
BOUNDARY = [[(lon, lat) for lon, lat in poly[0]] for poly in _BOUND]


def hexmap(ax, vals, title, *, cmap=CMAP, vmin=None, vmax=None, cbar="", fmt="%.2f",
           fill=None):
    ax.set_facecolor("#eef1f4")
    if fill is not None:
        pc = PolyCollection(HEX, facecolor=fill, edgecolor="#ffffff", lw=0.35, zorder=2)
    else:
        norm = plt.Normalize(vmin, vmax)
        pc = PolyCollection(HEX, array=np.asarray(vals, float), cmap=cmap,
                            norm=norm, edgecolor="#ffffff", lw=0.35, zorder=2)
    ax.add_collection(pc)
    for ring in BOUNDARY:
        ax.plot(*zip(*ring), color="#6b7b8c", lw=0.7, zorder=3)
    ax.set_aspect(ASPECT)
    ax.autoscale_view()
    ax.set_title(title, fontsize=9)
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#9aa7b2")
    if cbar:
        cb = plt.colorbar(pc, ax=ax, shrink=0.82, format=fmt, pad=0.01)
        cb.set_label(cbar, fontsize=7)
        cb.ax.tick_params(labelsize=6)
        cb.outline.set_edgecolor("#9aa7b2")
    return pc


def save(fig, name):
    for ext in ("png", "svg"):
        fig.savefig(FIG / f"fig_{name}.{ext}", dpi=200 if ext == "png" else None,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("ok", name)


MANIFEST: list[dict] = []


def md5(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:10]


def record(fid, slug, title, inputs, **extra):
    m = {"id": fid, "title": title,
         "input_paths": [str(i.relative_to(ROOT)) for i in inputs],
         "data_hash": {str(i.relative_to(ROOT)): md5(i) for i in inputs},
         "generator": "articles/01_lima_boosting_eng/make_figures.py",
         "code_commit": None,  # directory is not a git repo at generation time
         "time_generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "out_paths": [f"figures/fig_{slug}.png", f"figures/fig_{slug}.svg"], **extra}
    MANIFEST.append(m)


IN_CORE = [D / "X_counts.npy", D / "days.parquet", ROOT / "data/lima/h3/res8/cells.parquet"]

# ================= F01 — hero triptych =================
# Day rule (pre-registered): test day with the MEDIAN daily event count, ties -> earliest day.
# Chosen from labels only, before looking at any prediction.


def f01():
    ev = Y_TEST.sum(1)
    med = float(np.median(ev))
    di = int(np.flatnonzero(ev == med)[0])
    d_idx = TA + di
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6))

    hexmap(axes[0], YCNT[d_idx - 28:d_idx].sum(0), "(a) History: incidents in the 28 days before D",
           cbar="Recorded incidents, D−28…D−1", fmt="%.0f")
    hexmap(axes[1], PRED["ewm_30"][di], f"(b) EWM-30 forecast for {DATES[d_idx]}",
           cbar="p(at least one incident), baseline", fmt="%.2f")
    hexmap(axes[2], YCNT[d_idx], f"(c) Observed: recorded incidents, {DATES[d_idx]}",
           cbar="Recorded incidents on D", fmt="%.0f")
    fig.suptitle(f"The same area: history → next-day forecast → observations. "
                 f"D = {DATES[d_idx]} (test day with the median incident count)", fontsize=11)
    fig.tight_layout()
    save(fig, "F01_hero")
    record("F01", "F01_hero", "Hero triptych: 28-day history, EWM-30 forecast, observations on D",
           IN_CORE + [D / "pred_test_ewm_30.npy"],
           subset="full_test", selected_date_rule="test day with median daily event count, ties -> earliest",
           metric_definition="p = calibrated EWM-30 probability of >=1 registered event per cell (any channel)",
           aggregation="history panel: sum of counts over D-28..D-1; fact panel: counts at D")
    return d_idx


# ================= F02 — H3 grid zoom =================


def f02():
    basemaps = iter([FIG / 'basemap_0.png', FIG / 'basemap_1.png'])
    attr = "© OpenStreetMap contributors · © Mapbox"
    provider_note = "Original embedded basemap rasters reused for English localization"

    def add_cached_basemap(ax):
        image = plt.imread(next(basemaps))
        ax.imshow(image[::-1], extent=(*ax.get_xlim(), *ax.get_ylim()), origin="upper", zorder=0)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6))

    # (a) full grid over the vivid basemap: translucent hexes keep the map visible
    ax = axes[0]
    ax.set_facecolor("#eef1f4")
    ax.set_aspect(ASPECT)
    ax.set_xlim(np.nanmin(LON) - .02, np.nanmax(LON) + .02)
    ax.set_ylim(np.nanmin(LAT) - .02, np.nanmax(LAT) + .02)
    add_cached_basemap(ax)
    ax.add_collection(PolyCollection(HEX, facecolor="#ffffff", alpha=0.22,
                                     edgecolor="#0d2f4f", lw=0.4, zorder=3))
    for ring in BOUNDARY:
        ax.plot(*zip(*ring), color="#6b7b8c", lw=0.7, zorder=4)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title("(a) Grid: all 2,120 H3 res-8 cells on the city map", fontsize=9)

    # (b) zoom around the deterministic focus: cell nearest to the Centro de Lima
    ax = axes[1]
    ax.set_facecolor("#eef1f4")
    ax.set_aspect(ASPECT)
    fx, fy = -77.0428, -12.0464                                   # Plaza Mayor de Lima
    c0 = int(np.argmin((LON - fx) ** 2 + (LAT - fy) ** 2))
    half = 0.016                                                  # ~3.4 km across
    ax.set_xlim(LON[c0] - half, LON[c0] + half)
    ax.set_ylim(LAT[c0] - half, LAT[c0] + half)
    add_cached_basemap(ax)
    ax.add_collection(PolyCollection(HEX, facecolor="#ffffff", alpha=0.20,
                                     edgecolor="#0d2f4f", lw=0.55, zorder=3))
    focus = PolyCollection([HEX[c0]], facecolor="#1a6ed8", alpha=0.82,
                           edgecolor="#ffffff", lw=1.6, zorder=5)
    ax.add_collection(focus)
    nbrs = set(h3.grid_disk(CELLS["cell"][c0], 1)) - {CELLS["cell"][c0]}
    nbr_polys = [HEX[i] for i, c in enumerate(CELLS["cell"]) if c in nbrs]
    if nbr_polys:
        ax.add_collection(PolyCollection(nbr_polys, facecolor="#5aa9f0", alpha=0.55,
                                         edgecolor="#ffffff", lw=1.0, zorder=4))
    ax.annotate(f"Model cell\n{CELLS['cell'][c0][:7]}…", (LON[c0], LAT[c0]),
                fontsize=7.5, ha="center", va="center", color="white", zorder=6)
    # 1 km scale bar (CosLat-adjusted)
    km_lat = 1.0 / 110.574
    ax.plot([LON[c0] - half * .8, LON[c0] - half * .8 + km_lat / ASPECT],
            [LAT[c0] - half * .8] * 2, color="#212121", lw=2, zorder=6)
    ax.text(LON[c0] - half * .8 + km_lat / ASPECT / 2, LAT[c0] - half * .76,
            "1 km", fontsize=7, ha="center", zorder=6)
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title("(b) Central Lima: a cell and its 6 neighbors (~0.87 km² each)", fontsize=9)

    # inset connector: zoom footprint on (a) linked to the (b) frame
    from matplotlib.patches import ConnectionPatch
    zoom_rect = Rectangle((LON[c0] - half, LAT[c0] - half), 2 * half, 2 * half,
                          fill=False, ec="#d62728", lw=1.5, zorder=6)
    axes[0].add_patch(zoom_rect)
    for xy_a, xy_b in [((LON[c0] - half, LAT[c0] + half), (0, 1)),
                       ((LON[c0] + half, LAT[c0] - half), (1, 0))]:
        cp = ConnectionPatch(xyA=xy_a, coordsA=axes[0].transData,
                             xyB=xy_b, coordsB=axes[1].transAxes,
                             arrowstyle="-", color="#d62728", lw=1.0, alpha=0.9, zorder=6)
        fig.add_artist(cp)

    fig.suptitle("Lima as 2,120 H3 res-8 hexagons; model grid, not an administrative "
                 f"boundary. Basemap: {attr}", fontsize=10.5)
    fig.tight_layout()
    save(fig, "F02_grid")
    record("F02", "F02_grid", "Task geography: H3 res-8 grid over the city and a cell-level zoom",
           IN_CORE + [ROOT / "data/lima/h3/res8/boundary.geojson"], subset="model grid",
           metric_definition="grid geometry over light basemap (OSM-derived data)",
           aggregation="cell polygons from h3.cell_to_boundary; focus = cell nearest to "
                       "Plaza Mayor (-77.0428, -12.0464), deterministic",
           note=f"{provider_note}; zoom level 11 / 15; tiles are visual background only, "
                "no tile data enters the model; access token never logged")


# ================= F03 — five channels =================


def f03():
    tot = X.sum((0, 1))
    share = tot / tot.sum() * 100
    months = [d.month for d in DATES]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    names = {"hurto": "hurto (theft)", "robo": "robo (robbery)", "vehiculo": "vehiculo (vehicle theft)",
             "estafa_extorsion": "estafa/extorsión", "otros": "otros (other property offenses)"}
    ax = axes[0]
    y = np.arange(5)[::-1]
    ax.barh(y, share, color=C_MAIN, height=0.62)
    ax.set_yticks(y, [names[c] for c in CHS], fontsize=8.5)
    for yi, v, n in zip(y, share, tot):
        ax.text(v + 0.6, yi, f"{v:.1f}%  ({n:,})", va="center", fontsize=7.5)
    ax.set_xlabel("Share of recorded incidents, %")
    ax.set_xlim(0, 58)
    ax.set_title("(a) Target composition: 5 channels (71,715 incidents)", fontsize=9)

    ax = axes[1]
    mm = np.arange(1, 11)
    bottom = np.zeros(10)
    colors = plt.get_cmap("cividis")(np.linspace(0.85, 0.1, 5))
    short = {"hurto": "hurto", "robo": "robo", "vehiculo": "vehiculo",
             "estafa_extorsion": "estafa/ext.", "otros": "otros"}
    for ch, col in zip(CHS, colors):
        v = np.array([X[np.array(months) == m][:, :, CHS.index(ch)].sum() for m in mm])
        ax.bar(mm, v, bottom=bottom, color=col, width=0.7, label=short[ch])
        bottom += v
    ax.set_xticks(mm, [f"{m:02d}.2026" for m in mm], fontsize=7, rotation=45)
    ax.set_ylabel("Recorded incidents per month")
    ax.set_title("(b) Monthly counts by channel", fontsize=9)
    ax.legend(fontsize=7, ncol=5, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.22), columnspacing=1.2, handlelength=1.2)
    fig.tight_layout()
    save(fig, "F03_channels")
    record("F03", "F03_channels", "Target composition: five channel shares and monthly counts",
           IN_CORE + [D / "categories.json"], subset="full period 2026-01-01..2026-10-29",
           metric_definition="registered events per channel (violencia_familiar excluded upstream)",
           aggregation="panel a: total over period; panel b: calendar-month sums")


# ================= F04 — sparsity =================


def f04():
    flat = YCNT.ravel()
    zero = float((flat == 0).mean())
    srt = np.sort(YCNT.sum(0))                          # ascending, standard Gini
    gini = float((2 * np.arange(1, R + 1) - R - 1) @ srt / (R * srt.sum()))
    srt = srt[::-1]
    cum = np.cumsum(srt) / srt.sum()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    vals, cnts = np.unique(flat, return_counts=True)
    keep = vals <= 12
    ax.bar(vals[keep], cnts[keep], color=C_MAIN, width=0.85)
    if (~keep).any():
        ax.bar([13], [cnts[~keep].sum()], color=C_MAIN_L, width=0.85)
        ax.set_xticks(list(vals[keep]) + [13], [str(v) for v in vals[keep]] + ["13+"])
    ax.set_yscale("symlog")
    ax.set_xlabel("Incidents per cell-day (all channels)")
    ax.set_ylabel("Cell-days (symlog)")
    ax.set_title(f"(a) Empty cell-days: {zero * 100:.1f}%", fontsize=9)
    ax.annotate(f"0: {(1 - zero) * 100:.1f}% of pairs\nat least one incident", xy=(0.98, 0.95),
                xycoords="axes fraction", va="top", ha="right", fontsize=7.5)

    ax = axes[1]
    ax.plot(np.arange(1, R + 1) / R * 100, cum * 100, color=C_MAIN, lw=1.8)
    ax.fill_between(np.arange(1, R + 1) / R * 100, cum * 100, alpha=0.15, color=C_MAIN, lw=0)
    ax.plot([0, 100], [0, 100], "--", color="#9e9e9e", lw=1)
    ax.set_xlabel("Share of cells, % (sorted in descending order)")
    ax.set_ylabel("Cumulative share of incidents, %")
    k5 = round(0.05 * R)
    ax.plot([k5 / R * 100], [cum[k5 - 1] * 100], "o", color=C_ACCENT)
    ax.annotate(f"Top 5% of cells = {cum[k5 - 1] * 100:.0f}% of incidents",
                (k5 / R * 100, cum[k5 - 1] * 100), textcoords="offset points", xytext=(12, -8),
                fontsize=7.5, color=C_ACCENT)
    ax.set_title(f"(b) Concentration: Gini = {gini:.2f}", fontsize=9)
    fig.suptitle("Sparsity and concentration of recorded incidents, 302 days × 2,120 cells", fontsize=11)
    fig.tight_layout()
    save(fig, "F04_sparsity")
    record("F04", "F04_sparsity", "Sparsity: cell-day incident distribution and Lorenz curve",
           IN_CORE, subset="full period", metric_definition="event count per cell-day (any channel)",
           aggregation="panel a: histogram over cell-days; panel b: Lorenz of cell totals, Gini")


# ================= F05 — persistence =================


def f05():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    for (a, b, c, lab) in [(0, 30, "#e0e0e0", "warm-up"), (30, 212, "#8fc1ea", "train"),
                           (VA, VB, "#f0c98a", "val"), (TA, TB, "#dba1a1", "test")]:
        ax.axvspan(DATES[a], DATES[b - 1], color=c, alpha=0.35, lw=0, label=lab, zorder=0.5)
    daily = YCNT.sum(1)
    ax.fill_between(DATES, 0, daily, color=C_MAIN, alpha=0.12, lw=0, zorder=1)
    ax.plot(DATES, daily, color=C_MAIN, lw=1.2, zorder=3)
    ax.set_ylabel("Recorded incidents per day")
    ax.set_title("(a) Daily incident volume, 2026", fontsize=9)
    ax.tick_params(axis="x", labelsize=7, rotation=45)
    ax.legend(fontsize=7, ncol=4, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.24), columnspacing=1.2, handlelength=1.1)

    def jac(p):
        tops = [set(r.tolist()) for r in top_idx(p, .05)]      # sets, as in evaluate.top_stability
        return [len(a & b) / len(a | b) for a, b in zip(tops, tops[1:])]
    obs = jac(YANY)                                    # observed top-5% sets, 302 days
    ewm = jac(PRED["ewm_30"])                          # EWM-30 forecast sets, 37 test days
    ax = axes[1]
    bins = np.linspace(0, 1, 21)
    sns.histplot(np.array(obs), bins=bins, element="step", fill=True, alpha=0.3,
                 color=C_MAIN_L, label=f"Observed, day to day (n={len(obs)})", ax=ax)
    sns.histplot(np.array(ewm), bins=bins, element="step", fill=True, alpha=0.3,
                 color=C_ACCENT, label=f"EWM-30 forecast, test (n={len(ewm)})", ax=ax)
    ax.axvline(np.mean(obs), color=C_MAIN_L, ls="--", lw=1)
    ax.axvline(np.mean(ewm), color=C_ACCENT, ls="--", lw=1)
    ax.set_xlabel("Jaccard index of adjacent days' top-5% sets")
    ax.set_ylabel("Pairs of days")
    ax.set_title(f"(b) Stability: observed {np.mean(obs):.2f} vs EWM-30 {np.mean(ewm):.2f}", fontsize=9)
    ax.legend(fontsize=7.5, frameon=False)
    fig.suptitle("Yesterday's hotspots ≠ tomorrow's: variable observations vs. a smooth forecast", fontsize=11)
    fig.tight_layout()
    save(fig, "F05_persistence")
    record("F05", "F05_persistence", "Hotspot stability: daily volume and top-5% Jaccard index",
           IN_CORE + [D / "pred_test_ewm_30.npy"],
           subset="observed: full period; EWM-30: full_test (supports differ, see caption)",
           metric_definition="Jaccard of top-5% cell sets between consecutive days (evaluate.top_stability logic)",
           aggregation="histogram of day-pair Jaccards; means as dashed lines")


# ================= F06 — timeline =================


def f06():
    fig, ax = plt.subplots(figsize=(11, 4.4))
    segs = [("warm-up 30 d", 0, 30, "#bdbdbd", False),
            ("train 182 d", 30, 212, "#8fc1ea", True),
            ("gap", 212, 219, "#f5f5f5", False),
            ("val 39 d", 219, 258, "#f0c98a", False),
            ("gap", 258, 265, "#f5f5f5", False),
            ("test 37 d", 265, 302, "#dba1a1", True)]
    for lab, a, b, c, _ in segs:
        ax.add_patch(Rectangle((a, 7.4), b - a, 1.9, fc=c, ec="#616161", lw=0.7))
        ax.text((a + b) / 2, 8.35, lab, ha="center", va="center", fontsize=7.5)
    for d in (30, 212, 219, 258, 265):
        ax.plot([d, d], [-1.6, 10.4], ls=(0, (3, 3)), color="#9e9e9e", lw=0.8)
    for d, lab in zip((0, 30, 212, 219, 258, 265), ("Jan 1", "Jan 31", "Aug 1", "Aug 8", "Sep 16", "Sep 23")):
        ax.text(d, 9.55 if d in (219, 265) else 10.25, lab, ha="center", fontsize=7.5)
    ax.text(302, 10.25, "Oct 29", ha="right", fontsize=7.5)
    ax.text(302.5, 8.35, "2026", fontsize=9, ha="left", va="center")

    rows = [("train", 60, C_MAIN), ("val", VA, C_ACCENT), ("test", TA, "#8c3c3c")]
    for lab, D_, col in rows:
        y = {"train": 4.6, "val": 2.4, "test": 0.2}[lab]
        ax.add_patch(Rectangle((D_ - 28, y), 28, 1.0, fc=col, alpha=0.4, ec=col, lw=0.9))
        ax.add_patch(Rectangle((D_, y - 0.18), 2.4, 1.36, fc=col, ec="#212121", lw=0.8))
        ax.text(-2, y + 0.5, lab, ha="right", va="center", fontsize=8)
    ax.text(60 - 14, 5.95, "Input: 28 days of history", ha="center", fontsize=7)
    ax.text(62.5, 4.45, "Target: 1 day", ha="left", va="center", fontsize=7)
    ax.set_xlim(-16, 308)
    ax.set_ylim(-2, 10.8)
    ax.axis("off")
    ax.set_title("2026 split: 28-day input → 1-day forecast; 7-day gaps between splits",
                fontsize=11)
    fig.tight_layout()
    save(fig, "F06_timeline")
    record("F06", "F06_timeline", "Train/validation/test timeline and 28→1 window",
           IN_CORE, subset="full period", metric_definition="split boundaries",
           aggregation="window bars: D-28..D-1 input, day D target; example days: train D=60, val D=219, test D=265")


# ================= F07 — legacy baselines =================


def f07():
    order = sorted(MET["test"], key=lambda n: -MET["test"][n]["PAI@5%"])
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
    ax = axes[0]
    y = np.arange(len(order))[::-1]
    for i, n in enumerate(order):
        ci = MET["pai_bootstrap"][n]["PAI5_ci"]
        ax.errorbar(ci["PAI"], y[i], xerr=[[ci["PAI"] - ci["lo"]], [ci["hi"] - ci["PAI"]]],
                    fmt="o", color=C_MAIN, ms=5.5, capsize=2.5, lw=1.4, elinewidth=1.4)
    ax.set_yticks(y, order, fontsize=8)
    ax.set_xlabel("PAI@5% (95% CI, day-block bootstrap)")
    ax.set_title("(a) Ranking performance", fontsize=9)
    ax = axes[1]
    for i, n in enumerate(order):
        ax.plot(MET["test"][n]["hit@5%"], y[i], "o", color=C_MAIN, ms=6)
    ax.set_yticks(y, order, fontsize=8)
    ax.set_xlabel("hit@5%")
    ax.set_title("(b) Share of incidents in top 5%", fontsize=9)
    ax = axes[2]
    for i, n in enumerate(order):
        ax.plot(MET["test"][n]["PR-AUC"], y[i], "o", color=C_MAIN, ms=6)
    ax.set_yticks(y, order, fontsize=8)
    ax.set_xlabel("PR-AUC")
    ax.set_title("(c) Probability performance", fontsize=9)
    fig.suptitle("Simple baselines and legacy models on the fixed test set (Sep 23–Oct 29, 2026), "
                 "excluding new v2 experiments", fontsize=10.5)
    fig.tight_layout()
    save(fig, "F07_baselines")
    record("F07", "F07_baselines", "Legacy baselines: PAI@5% with CIs, hit@5%, PR-AUC",
           IN_CORE + [D / "metrics_baselines_day.json"],
           subset="full_test, legacy models only", metric_definition="PAI@5%/hit@5%/PR-AUC from metrics_baselines_day.json",
           aggregation="point estimates; PAI CI from pai_bootstrap (10k day-block resamples)")


# ================= F08 — urban feature atlas =================


def f08():
    prior = YANY[:TA].mean(0)
    poi_cols = [c for c in STATIC.columns if c.startswith("poi_")]
    poi = STATIC[poi_cols].to_numpy().sum(1)
    bld = STATIC["bld_coverage"].to_numpy()
    road = STATIC["road_len"].to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9))
    hexmap(axes[0, 0], prior, "(a) Prior: incident-day frequency before test",
           cbar="Share of days, Jan 1–Sep 22, 2026")
    hexmap(axes[0, 1], np.log10(1 + poi), "(b) POIs: object density (log₁₀)",
           cbar="log₁₀(1 + POIs per cell)")
    hexmap(axes[1, 0], bld, "(c) Buildings: share of cell area",
           cbar="bld_coverage, fraction", fmt="%.2f")
    hexmap(axes[1, 1], np.log10(1 + road), "(d) Roads: network length (log₁₀)",
           cbar="log₁₀(1 + street-network length)")
    fig.suptitle("Urban environment and static prior: features for the spatial model "
                 "(OSM snapshot 2026-11-11; mapping completeness varies)", fontsize=10.5)
    fig.tight_layout()
    save(fig, "F08_atlas")
    record("F08", "F08_atlas", "Urban feature atlas: prior, POIs, buildings, roads",
           IN_CORE + [ROOT / "data/lima/h3/res8/static_features.parquet"],
           subset="model grid", metric_definition="prior: mean of y_any over days 0..264; "
           "poi: sum of poi_* columns; bld_coverage, road_len from static_features.parquet",
           aggregation="per-cell values, log10 scale for skewed counts",
           note="OSM completeness varies across the city; features describe mapped infrastructure, not ground truth")


# ================= F11 — capture curve =================


def f11():
    ks = np.arange(1, 21) / 100
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.plot(ks * 100, ks * 100, "--", color="#9e9e9e", lw=1, label="Random cell selection")
    colors = {"ewm_30": C_ACCENT, "gbm": "#7b1fa2", "fixed_map": C_MAIN, "hist_rate": C_GREEN}
    for n, col in colors.items():
        cap = [pooled_pai(PRED[n], Y_TEST, k) * k for k in ks]
        ax.plot(ks * 100, np.array(cap) * 100, color=col, lw=1.6, label=n)
    per_day = {k: day_hits_events(PRED["ewm_30"], Y_TEST, k)[0]
               / np.maximum(day_hits_events(PRED["ewm_30"], Y_TEST, k)[1], 1) for k in ks}
    lo = [np.min(per_day[k]) * 100 for k in ks]
    hi = [np.max(per_day[k]) * 100 for k in ks]
    ax.fill_between(ks * 100, lo, hi, color=C_ACCENT, alpha=0.12, lw=0,
                    label="EWM-30: range across test days")
    for k in (0.01, 0.05, 0.10):
        v = pooled_pai(PRED["ewm_30"], Y_TEST, k) * k * 100
        ax.annotate(f"PAI@{int(k * 100)}% = {v / k / 100:.2f}", (k * 100, v),
                    textcoords="offset points", xytext=(6, -2), fontsize=7.5, color=C_ACCENT)
    ax.set_xlabel("Share of territory, % (top-k ranked cells)")
    ax.set_ylabel("Captured incidents, %")
    ax.set_title("Test capture curve (Sep 23–Oct 29, 2026), pooled across days; PAI = capture / k",
                 fontsize=9.5)
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout()
    save(fig, "F11_capture")
    record("F11", "F11_capture", "Territory capture curve and PAI@1/5/10%",
           IN_CORE + [D / f"pred_test_{n}.npy" for n in colors],
           subset="full_test", metric_definition="capture = sum(hits)/sum(events) over test days at top-k%; "
           "PAI = capture / k (pooled, crime_h3/evaluate.py rules)",
           aggregation="pooled over 37 test days; EWM-30 band = per-day min/max")


# ================= F12 — paired forest =================


def f12():
    rows = []
    for n in ["upd_map", "ewm_7", "fixed_map", "hist_rate", "gbm"]:
        r = paired_pai_diff(PRED[n], PRED["ewm_30"], Y_TEST)
        rows.append((n + " (baseline)", r["diff"], r["lo"], r["hi"]))
    rows = rows[::-1]
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, (name, d_, lo, hi) in enumerate(rows):
        sig = lo > 0 or hi < 0
        ax.errorbar(d_, i, xerr=[[d_ - lo], [hi - d_]], fmt="o", ms=5.5, capsize=2.5,
                    color=C_MAIN if sig else "#9e9e9e", lw=1.4, elinewidth=1.4)
    ax.axvline(0, color="#212121", lw=1)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    ax.set_xlabel("Δ PAI@5% vs. EWM-30, paired day-block bootstrap (10,000, 95% CI)")
    ax.set_title("All comparisons vs. EWM-30 on the same test days; "
                 "all CIs below zero: significant differences", fontsize=9.5)
    fig.tight_layout()
    save(fig, "F12_forest")
    record("F12", "F12_forest", "Paired PAI@5% differences vs. EWM-30 with 95% CIs",
           IN_CORE + [D / f"pred_test_{n}.npy" for n in PRED],
           subset="full_test",
           metric_definition="paired Δ PAI@5% = (hits_a - hits_b)/events/0.05, day-block bootstrap 10k, seed 0",
           aggregation="computed here with evaluate.py logic over frozen baseline predictions")


# ================= F13 — v2 boosting results matrix =================
def f13():
    from localize_f13 import localize, SOURCE

    localize()
    record("F13", "F13_v2_matrix", "Original boosting results, English labels", [SOURCE],
           subset="original frozen figure; 3 variants and 3 seeds",
           metric_definition="Original PAI, paired CIs, PR-AUC, training times and tree counts",
           aggregation="Plotted marks preserved directly from the source SVG",
           note="Current v2 metric files differ from those used for the source figure; "
                "only SVG labels are translated, without recomputing results.")
    print("ok F13_v2_matrix (frozen SVG localization)")


# ================= F14 — error atlas (EWM-30, legacy) =================
# Day rule (pre-registered): max / min per-day PAI@5% of EWM-30 on test, ties -> earliest.


def f14():
    h, e = day_hits_events(PRED["ewm_30"], Y_TEST, 0.05)
    pai = h / np.maximum(e, 1) / 0.05
    di_b, di_w = int(np.argmax(pai)), int(np.argmin(pai))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, di, lab in [(axes[0], di_b, "best"), (axes[1], di_w, "worst")]:
        hexmap(ax, None, "", fill="#eef0f2")
        tops = top_idx(PRED["ewm_30"][di:di + 1], 0.05)[0]
        ax.add_collection(PolyCollection([HEX[i] for i in tops], facecolor="#8ab4d8",
                                          edgecolor="#33608c", lw=0.4, zorder=3))
        ev = Y_TEST[di]
        m = ev > 0
        ax.scatter(LON[m], LAT[m], s=8 + ev[m] * 5, c="#5a5a5a", alpha=0.75, zorder=4, lw=0)
        ax.set_title(f"{lab} test day: {DATES[TA + di]} — PAI@5% = {pai[di]:.1f}, "
                     f"{int(e[di])} incidents", fontsize=9)
    fig.suptitle("EWM-30 errors (legacy): blue = predicted top 5%, "
                 "circles = observed incidents (size = count)", fontsize=10.5)
    fig.tight_layout()
    save(fig, "F14_error_atlas")
    record("F14", "F14_error_atlas", "EWM-30 error atlas (legacy): best and worst test days",
           IN_CORE + [D / "pred_test_ewm_30.npy"], subset="full_test, EWM-30 baseline only (v2 pending)",
           selected_date_rule="max / min per-day PAI@5% of EWM-30 on test, ties -> earliest",
           metric_definition="daily PAI@5%; map overlays top-5% cells vs observed cell counts",
           aggregation="single days; rule fixed before inspecting maps")


# ================= F15 — teaser for article 2 =================


def f15():
    cfg = {"seed": 0, "stshn_holdout_frac": 0.2}
    cells = CELLS
    parents = cells["parent"].unique().sort().to_numpy()
    held = np.random.default_rng(cfg["seed"]).choice(
        parents, int(round(cfg["stshn_holdout_frac"] * len(parents))), replace=False)
    hidden = cells["parent"].is_in(held).to_numpy()

    A = sparse.load_npz(ROOT / "data/lima/h3/res8/A_adj.npz").tocoo()
    keep = A.row < A.col
    seg = np.stack([np.c_[LON[A.row[keep]], LAT[A.row[keep]]],
                    np.c_[LON[A.col[keep]], LAT[A.col[keep]]]], axis=1)
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.add_collection(LineCollection(seg, color="#c9c9c9", lw=0.3, zorder=1))
    ax.scatter(LON[~hidden], LAT[~hidden], s=3, c=C_MAIN, lw=0, zorder=2, label="History available")
    ax.scatter(LON[hidden], LAT[hidden], s=6, c=C_ACCENT, lw=0, zorder=3,
               label="Hidden history (511 cells)")
    ax.set_aspect(ASPECT)
    ax.autoscale_view()
    ax.set_xticks([]), ax.set_yticks([])
    ax.set_title("Article 2 setup: H3 adjacency and cells with hidden history; "
                 "illustration, not results", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper center", ncol=2,
              bbox_to_anchor=(0.5, -0.04), columnspacing=1.4, handlelength=1.2)
    fig.tight_layout()
    save(fig, "F15_teaser")
    record("F15", "F15_teaser", "Article 2 preview: adjacency graph and hidden cells",
           IN_CORE + [ROOT / "data/lima/h3/res8/A_adj.npz"],
           subset="model grid", metric_definition="A_adj adjacency (H3 neighbours); hidden = "
           "res-6 parents held out, seed 0, frac 0.2 (crime_h3/stshn/dataset.py logic)",
           aggregation="schematic illustration of the setup")


if __name__ == "__main__":
    f01()
    f02()
    f03()
    f04()
    f05()
    f06()
    f07()
    f08()
    f11()
    f12()
    f13()
    f14()
    f15()
    for fid, slug, why in [("F09", "F09_shap", "BLOCKED: no saved LightGBM boosters in v2 artifacts — SHAP needs model files"),
                           ("F10", "F10_diff_maps", "BLOCKED: deferred — b3 residual is unstable (degenerate seed), "
                            "its diff map would mislead; b2−b1 possible later")]:
        MANIFEST.append({"id": fid, "title": why.split(": ", 1)[1], "status": "pending",
                         "reason": why.split(": ", 1)[0]})
    mpath = Path(__file__).resolve().parent / "figure_manifest.json"
    merged: dict[str, dict] = {}
    if mpath.exists():                                   # keep entries from sibling scripts (F16 etc.)
        merged.update({e["id"]: e for e in json.loads(mpath.read_text())})
    merged.update({m["id"]: m for m in MANIFEST})
    mpath.write_text(json.dumps(list(merged.values()), ensure_ascii=False, indent=1))
    print(f"manifest: {len(merged)} entries")
