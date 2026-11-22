#!/usr/bin/env python3
"""Диаграммы для docs/archive/st_shn_implementation_plan.md: разбиение данных (§3.4) и архитектура (§5.1).

Запуск: uv run python docs/gen_stshn_diagrams.py
Выход: docs/img/stshn_split.png, docs/img/stshn_architecture.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parent / "img"
OUT.mkdir(exist_ok=True)

BLUE, BLUE_D = "#e3f2fd", "#1565c0"
GREEN, GREEN_D = "#e8f5e9", "#2e7d32"
GREY, GREY_D = "#f5f5f5", "#616161"
PURP, PURP_D = "#f3e5f5", "#7b1fa2"


def split_figure() -> None:
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(-34, 308)
    ax.set_ylim(-2.4, 11.6)
    ax.axis("off")

    bar_y, bar_h = 7.8, 1.9
    segs = [
        ("прогрев\n30 дн.", 0, 30, "#bdbdbd"),
        ("train\n182 дн.", 30, 212, "#64b5f6"),
        ("", 212, 219, "#f0f0f0"),
        ("val\n39 дн.", 219, 258, "#ffb74d"),
        ("", 258, 265, "#f0f0f0"),
        ("test\n37 дн.", 265, 302, "#e57373"),
    ]
    for name, s, e, c in segs:
        ax.add_patch(Rectangle((s, bar_y), e - s, bar_h, fc=c, ec=GREY_D, lw=0.7))
        if name:
            ax.text((s + e) / 2, bar_y + bar_h / 2, name, ha="center", va="center", fontsize=9)
        else:
            ax.text((s + e) / 2, bar_y + bar_h / 2, "зазор", ha="center", va="center",
                    fontsize=6, color=GREY_D, rotation=90)

    marks = [(0, "01.01", 0), (30, "31.01", 0), (212, "01.08", 0), (219, "08.08", 1),
              (258, "16.09", 0), (265, "23.09", 1)]
    for d, lab, lvl in marks:
        ax.text(d, bar_y + bar_h + 0.45 + 0.8 * lvl, lab, ha="center", fontsize=8, color="#37474f")
    ax.text(303, bar_y + bar_h + 0.45, "30.10", ha="right", fontsize=8, color="#37474f")

    for x in (30, 212, 219, 258, 265):
        ax.plot([x, x], [-1.9, 10.9], ls=(0, (3, 3)), color="#9e9e9e", lw=0.8, zorder=1)

    rows = [
        ("train, D = 10.02", 40, "#42a5f5", 5.6, "окно частично в прогреве — допустимо (только вход)"),
        ("val, D = 08.08", 219, "#fb8c00", 3.1, "вход заходит в train через зазор"),
        ("test, D = 23.09", 265, "#e53935", 0.6, "вход заходит в val через зазор"),
    ]
    h = 1.0
    first = True
    for label, D, color, y, note in rows:
        ax.add_patch(Rectangle((D - 28, y), 28, h, fc=color, alpha=0.45, ec=color, lw=0.9))
        ax.add_patch(Rectangle((D, y - 0.18), 2.2, h + 0.36, fc=color, ec="#212121", lw=0.8))
        ax.text(-35, y + h / 2, label, ha="left", va="center", fontsize=9)
        if first:
            ax.text(D - 14, y + h + 0.4, "вход: D−28 … D−1 (28 дней)", ha="center", fontsize=7.5, color="#37474f")
            ax.text(D + 4.5, y + h / 2, "цель: D", ha="left", va="center", fontsize=7.5, color="#37474f")
            first = False
        ax.text(150, y - 0.55, note, ha="center", fontsize=7, color="#616161")

    ax.set_title("ST-SHN: разбиение 302 дней (§3.4) и входные окна для дня D", fontsize=12, pad=14)
    fig.savefig(OUT / "stshn_split.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def arch_figure() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 11))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 104)
    ax.axis("off")

    def mbox(y, title, shape, fc=BLUE, ec=BLUE_D, x=30, w=40):
        h = 6.0
        ax.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=1.3, zorder=3))
        ax.text(x + w / 2, y + h - 1.7, title, ha="center", va="center", fontsize=9, zorder=4)
        ax.text(x + w / 2, y + 1.5, shape, ha="center", va="center", fontsize=7.5, color="#37474f", zorder=4)
        return y + h, y  # top, bottom

    def arrow(x1, y1, x2, y2, color=BLUE_D, ls="-", lw=1.3):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw, linestyle=ls,
                                    shrinkA=2, shrinkB=2))

    ys = [90, 81.2, 72.4, 63.6, 54.8, 46, 37.2, 28.4, 19.6]
    tops_bottoms = [
        mbox(ys[0], "X — счётчики заявлений по категориям", "[1, 28, R, 5] · z-норм по train"),
        mbox(ys[1], "$E=\\bar{x}\\cdot e_c$  (эмбеддинг типа)", "[1, 28, R, 5, 16]"),
        mbox(ys[2], "×2 пространственный слой (TypeRouting, §5.2)", "[1, 28, R, 5, 16]"),
        mbox(ys[3], "сумма слоёв $E^{(0)}+E^{(1)}+E^{(2)}$", "[1, 28, R, 5, 16]"),
        mbox(ys[4], "гиперграф: $E+\\Psi^{T}\\sigma(\\Psi E)$", "$\\Psi$: [128, R]"),
        mbox(ys[5], "×7 временной сдвиг (t → t+1, Γ с петлями)", "[1, 28, R, 5, 16]"),
        mbox(ys[6], "сумма по времени → Λ", "[1, R, 5, 16]"),
        mbox(ys[7], "головы: $w_c\\Lambda+b_c$ (каналы) · Linear → «хотя бы одно»", "→ [1, R, 5] и [1, R, 1]"),
        mbox(ys[8], "$+\\,\\beta_c\\cdot$ offset  →  логиты", "[1, R, 6]"),
    ]
    for (_, bot), (_, top) in zip(tops_bottoms, tops_bottoms[1:]):
        arrow(50, bot, 50, top)

    def poi_tag(y, lines):
        ax.add_patch(Rectangle((72.5, y), 26.5, 6.0, fc=GREEN, ec=GREEN_D, lw=1.2, zorder=3))
        ax.text(85.75, y + 3, "\n".join(lines), ha="center", va="center", fontsize=7.3,
                color=GREEN_D, zorder=4)
        arrow(72.5, y + 3, 70, y + 3, color=GREEN_D, lw=1.4)

    poi_tag(ys[1], ["poi_node: $+\\,p_r\\odot g_c$,",
                     "$p_r=$ MLP(77→64→16) от OSM,",
                     "$g_c=0$ на старте"])
    poi_tag(ys[2], ["poi_sim: ветка по A_sim",
                     "(kNN-10 по OSM-профилю),",
                     "гейт $\\tanh(\\gamma)$, $\\gamma=0$"])
    poi_tag(ys[4], ["poi_hyper: Ψ из мягких k-means",
                     "по OSM-профилю",
                     "(init / frozen)"])

    def lbox(y, lines, fc=GREY, ec=GREY_D):
        ax.add_patch(Rectangle((1, y), 26, 6.0, fc=fc, ec=ec, lw=1.2, zorder=3))
        ax.text(14, y + 3, "\n".join(lines), ha="center", va="center", fontsize=7.5, zorder=4)

    lbox(ys[1], ["static_features [R, 77]", "OSM, стандартизация"])
    arrow(27, ys[1] + 3, 30, ys[1] + 3, color=GREY_D, ls=(0, (4, 2)))
    arrow(27, ys[1], 30, ys[4] + 3, color=GREEN_D, ls=(0, (4, 2)), lw=1.0)
    ax.text(27.6, 69, "k-means (poi_hyper)", fontsize=6.5, color=GREEN_D, rotation=90, va="center")

    lbox(73.5, ["A_adj.npz — 6 соседей H3 + петли", "$D^{-1/2}AD^{-1/2}$"])
    arrow(27, 78.0, 30, ys[2] + 3, color=GREY_D, ls=(0, (4, 2)))
    arrow(27, 74.5, 30, ys[5] + 3, color=GREY_D, ls=(0, (4, 2)))

    lbox(ys[8], ["offset [1, R, 6] = log(rate)", "(§5.3, по прошлому)"], fc=PURP, ec=PURP_D)
    arrow(27, ys[8] + 3, 30, ys[8] + 3, color=PURP_D, ls=(0, (4, 2)))

    ax.text(50, 100.8, "ST-SHN: архитектура и три точки входа POI (§4–§5)", ha="center", fontsize=13)
    ax.text(50, 98, "R = 2 211 ячеек (res 8) · C = 5 · d = 16 · H = 4 · T = 28 · E = 128 · B = 1 (снимок графа)",
            ha="center", fontsize=8, color="#37474f")
    ax.text(50, 14.6, "Нулевой старт: $g_c=0$ (poi_node) и $\\gamma=0$ (poi_sim) — при выключенных флагах",
            ha="center", fontsize=8.5)
    ax.text(50, 12.4, "выход совпадает с вариантом статьи (A0). poi_hyper меняет старт Ψ.",
            ha="center", fontsize=8.5)

    legend = [(BLUE, BLUE_D, "основной поток (статья)"), (GREEN, GREEN_D, "точки входа POI (§4)"),
              (PURP, PURP_D, "offset (§5.3)"), (GREY, GREY_D, "внешние данные")]
    for i, (fc, ec, lab) in enumerate(legend):
        x = 8 + i * 22
        ax.add_patch(Rectangle((x, 6.2), 2.2, 1.5, fc=fc, ec=ec, lw=1.0))
        ax.text(x + 3.2, 6.95, lab, fontsize=7.2, va="center")

    fig.savefig(OUT / "stshn_architecture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    split_figure()
    arch_figure()
    print(f"written: {OUT / 'stshn_split.png'}, {OUT / 'stshn_architecture.png'}")
