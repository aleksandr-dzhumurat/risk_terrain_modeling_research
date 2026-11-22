#!/usr/bin/env python3
"""F16 — animated history heatmaps for article 1 (extra asset, not in the original F01-F15 plan).

Two synced panels per frame: (a) registrations on day D, (b) the 28-day rolling window the
model actually sees. Fixed color scales for honest day-to-day comparison; split boundaries
and the current part (train/val/test) are marked. Exports GIF (Pillow) + MP4 (ffmpeg) +
a static poster frame. Values come only from the frozen tensor X_counts.npy.

Run: uv run python articles/01_lima_boosting_eng/make_animation.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h3
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import seaborn as sns
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data/lima/h3/res8/stshn"
FIG = Path(__file__).resolve().parent / "figures"
FIG.mkdir(exist_ok=True)

X = np.load(D / "X_counts.npy")                          # [302, 2120, 5]
DAYS = pl.read_parquet(D / "days.parquet")
CELLS = pl.read_parquet(ROOT / "data/lima/h3/res8/cells.parquet")
LAT, LON = CELLS["lat"].to_numpy(), CELLS["lon"].to_numpy()
DATES = DAYS["date"].to_list()
R = X.shape[1]
YCNT = X.sum(2).astype(np.float64)

TRB, VA, VB, TA, TB = 30, 219, 258, 265, 302
W = 28                                                   # model window, must match stshn_window_days
FIRST = W - 1                                           # first day with a complete window (idx 27)
ROLL = np.stack([YCNT[i - W + 1:i + 1].sum(0) for i in range(FIRST, len(DATES))])
DAILY = YCNT[FIRST:]
T = len(DAILY)

BOUNDARY = [[(lon, lat) for lon, lat in poly[0]] for poly in
            json.loads((ROOT / "data/lima/h3/res8/boundary.geojson").read_text())
            ["features"][0]["geometry"]["coordinates"]]
HEX = []
for c in CELLS["cell"]:
    b = h3.cell_to_boundary(c)
    HEX.append([(lo, la) for la, lo in b] + [(b[0][1], b[0][0])])
ASPECT = 1.0 / np.cos(np.deg2rad(np.nanmean(LAT)))

sns.set_theme(style="white", context="notebook", font="DejaVu Sans", rc={
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5})

VMAX_A = float(np.quantile(DAILY, 0.999))                # fixed scales (no per-frame re-norm)
VMAX_B = float(np.quantile(ROLL, 0.999))

PARTS = [("train", TRB, VA, "#8fc1ea"), ("val", VA, VB, "#f0c98a"), ("test", TA, TB, "#dba1a1")]


def part_of(i: int):
    for name, a, b, c in PARTS:
        if a <= i < b:
            return name, c
    return "warm-up", "#d9d9d9"


def build_panels():
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6))
    pcs = []
    for ax, vmax, lab in [(axes[0], VMAX_A, "Recorded incidents on day D"),
                          (axes[1], VMAX_B, "28-day window total (model input)")]:
        ax.set_facecolor("#eef1f4")
        pc = PolyCollection(HEX, array=DAILY[0], cmap="cividis", norm=plt.Normalize(0, vmax),
                            edgecolor="#ffffff", lw=0.25, zorder=2)
        ax.add_collection(pc)
        for ring in BOUNDARY:
            ax.plot(*zip(*ring), color="#6b7b8c", lw=0.7, zorder=3)
        ax.set_aspect(ASPECT)
        ax.autoscale_view()
        ax.set_xticks([]), ax.set_yticks([])
        cb = plt.colorbar(pc, ax=ax, shrink=0.82, pad=0.01)
        cb.set_label(lab, fontsize=7)
        cb.ax.tick_params(labelsize=6)
        cb.outline.set_edgecolor("#9aa7b2")
        pcs.append(pc)
    ttl = fig.suptitle("", fontsize=11)
    badge = fig.text(0.5, 0.905, "", ha="center", fontsize=8.5, color="#37474f")
    bar_ax = fig.add_axes([0.125, 0.055, 0.775, 0.03])
    bar_ax.set_xlim(0, len(DATES)), bar_ax.set_ylim(0, 1)
    bar_ax.axis("off")
    for name, a, b, c in PARTS:
        bar_ax.add_patch(Rectangle((a, 0.2), b - a, 0.6, fc=c, ec="#616161", lw=0.5))
        bar_ax.text((a + b) / 2, 0.5, name, ha="center", va="center", fontsize=7)
    cursor = bar_ax.add_patch(Rectangle((0, 0.1), 1, 0.8, fc="none", ec="#212121", lw=1.2))
    return fig, axes, pcs, ttl, badge, cursor


def draw(i: int, pcs=(), ttl=None, badge=None, cursor=None):
    di = FIRST + i
    pcs[0].set_array(DAILY[i])
    pcs[1].set_array(ROLL[i])
    name, c = part_of(di)
    ttl.set_text(f"Lima day by day: {DATES[di]}")
    badge.set_text(f"{name} · day {di + 1} of {len(DATES)} · {int(DAILY[i].sum())} recorded incidents")
    badge.set_color({"train": "#1a4d7c", "val": "#8c5a00", "test": "#7c1a1a",
                     "warm-up": "#37474f"}[name])
    cursor.set_x(di)
    return pcs


def main() -> None:
    fig, _, pcs, ttl, badge, cursor = build_panels()
    anim = FuncAnimation(fig, lambda i: draw(i, pcs, ttl, badge, cursor),
                         frames=T, interval=125, blit=False)
    for p, fps, name in [(PillowWriter(fps=8), 8, "gif"),
                         (FFMpegWriter(fps=12, bitrate=-1, codec="libx264",
                                       extra_args=["-pix_fmt", "yuv420p", "-crf", "23"]), 12, "mp4")]:
        out = FIG / f"fig_F16_history_anim.{name}"
        print(f"writing {out} ({T} frames)…")
        anim.save(out, writer=p)
        print(" ", out, f"{out.stat().st_size / 1e6:.1f} MB")
    draw(T // 2, pcs, ttl, badge, cursor)               # poster: middle of the animation
    fig.savefig(FIG / "fig_F16_history_poster.png", dpi=200, bbox_inches="tight",
                facecolor="white")
    print("  poster ok")

    mpath = Path(__file__).resolve().parent / "figure_manifest.json"
    man = json.loads(mpath.read_text())
    man = [e for e in man if e["id"] != "F16"]
    man.append({"id": "F16", "title": "Animated history: daily incidents and the model window (extra asset, "
                  "outside the original F01–F15 list)",
                "input_paths": ["data/lima/h3/res8/stshn/X_counts.npy", "data/lima/h3/res8/stshn/days.parquet",
                                 "data/lima/h3/res8/cells.parquet", "data/lima/h3/res8/boundary.geojson"],
                "generator": "articles/01_lima_boosting_eng/make_animation.py",
                "code_commit": None,
                "time_generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "out_paths": ["figures/fig_F16_history_anim.gif", "figures/fig_F16_history_anim.mp4",
                              "figures/fig_F16_history_poster.png"],
                "subset": f"full period from day {FIRST} (complete 28-day windows), 2026",
                "metric_definition": "per-cell registered event counts (any channel); "
                                      "fixed color scales at 99.9th percentile",
                "aggregation": "panel a: daily counts; panel b: trailing 28-day sum (model input)",
                "note": "animation: no per-frame renormalisation; mp4 has audio-less h264; "
                        "poster = middle frame static fallback"})
    mpath.write_text(json.dumps(man, ensure_ascii=False, indent=1))
    print(f"manifest: {len(man)} entries")


if __name__ == "__main__":
    main()
