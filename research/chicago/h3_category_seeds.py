"""Confirm the matched no-graph category-history contrast on seeds 1 and 2."""
from __future__ import annotations

import argparse
from functools import partial
import json
import logging
import os
from pathlib import Path
import re

import numpy as np
import torch

from .common import digest, evaluate, run_id, write_json
from .h3_categories import (ARMS as PILOT_ARMS, DATA_SHA, SPLITS, THRESHOLDS,
                            category_views, macro_delta, macro_pai, prepare, verify_run)
from .h3_spatial import gru_fit
from .models.stage_c import MultiCatGRU

PILOT = os.environ.get("CHICAGO_CATEGORY_SEED0", "results/geo_h3_categories/20261118T073601642667Z")
if not re.fullmatch(r"results/geo_h3_categories/[0-9]{8}T[0-9]+Z", PILOT):
    raise ValueError("invalid relative seed-0 run path")
SEEDS = (1, 2)
HISTORIES = ("total_history", "category_history")
ARMS = tuple(f"chi_h3_mc_gru_{history}_seed{seed}" for seed in SEEDS for history in HISTORIES)
BUDGET = dict(hidden=32, epochs=100, patience=15, batch_days=16)


def pilot_summary(out, labels):
    p = out / PILOT
    m, results = (json.loads((p / f).read_text()) for f in ("manifest.json", "metrics.json"))
    if (m["dataset_manifest_sha256"], m["labels"], tuple(m["thresholds"]), m["seed"], m["window"], m["config"]) != (
            DATA_SHA, labels, THRESHOLDS, 0, 28, BUDGET):
        raise ValueError("seed-0 pilot does not match the repeat protocol")
    arms = results["arms"]
    return {s: {**{h: arms[a][s] for h, a in zip(HISTORIES, PILOT_ARMS[1:3])},
                "delta": results["macro_contrasts"][PILOT_ARMS[1]][s],
                "ewm_macro_pai@5%": arms[PILOT_ARMS[0]][s]["macro_pai@5%"]} for s in SPLITS}


def run(out):
    if not torch.cuda.is_available():
        raise RuntimeError("category seed repeat requires CUDA")
    torch.set_num_threads(4)
    wd, cells, y, labels = prepare(out)
    summary = {0: pilot_summary(out, labels)}
    views = category_views(wd, y)
    folder = out / "results/geo_h3_category_seeds" / run_id()
    folder.mkdir(parents=True)
    print(f"run directory: {folder}", flush=True)
    root = Path(__file__).parent
    sources = (Path(__file__), root / "h3_categories.py", root / "h3_spatial.py", root / "models/stage_c.py")
    write_json(folder / "manifest.json", {"dataset_manifest_sha256": DATA_SHA, "thresholds": THRESHOLDS,
        "labels": labels, "seeds_trained": SEEDS, "window": wd.L, "config": BUDGET,
        "pilot": PILOT, "pilot_metrics_sha256": digest(out / PILOT / "metrics.json"),
        "pilot_manifest_sha256": digest(out / PILOT / "manifest.json"),
        "code_sha256": {p.name: digest(p) for p in sources}, "device": torch.cuda.get_device_name(),
        "primary": "macro PAI@5% over 15 named categories", "graph": None, "poi": None, "od": None})
    idx = {s: wd.target_days(s) for s in SPLITS}
    targets = {s: y[idx[s]] for s in SPLITS}
    builder = partial(MultiCatGRU, n_categories=len(labels))
    args, device = argparse.Namespace(**BUDGET), torch.device("cuda")
    for i, seed in enumerate(SEEDS):
        preds, summary[seed] = {}, {s: {} for s in SPLITS}
        for arm, history, view in zip(ARMS[2*i:2*i+2], HISTORIES, views):
            d = folder / arm
            d.mkdir()
            pred = gru_fit(view, device, args, arm, None, d, builder=builder, score=macro_pai, seed=seed)
            preds[history] = dict(zip(SPLITS, pred))
            for s, p in preds[history].items():
                target = targets[s]
                if p.shape != target.shape or not np.isfinite(p).all() or (p < 0).any():
                    raise ValueError(f"invalid predictions: {arm}/{s}")
                np.savez_compressed(d / f"{s}.npz", day_index=idx[s], h3_cell=cells, labels=np.array(labels), y=target, pred=p)
                summary[seed][s][history] = {"macro_pai@5%": macro_pai(p, target, wd.area_km2),
                    "total": evaluate(p.sum(-1), wd.y[idx[s]], wd.area_km2),
                    "categories": {lab: evaluate(p[..., c], target[..., c], wd.area_km2) for c, lab in enumerate(labels)}}
            write_json(d / "metrics.json", {s: summary[seed][s][history] for s in SPLITS})
            print(f"ARM_DONE {arm}", flush=True)
        for s in SPLITS:
            summary[seed][s]["delta"] = macro_delta(preds[HISTORIES[1]][s], preds[HISTORIES[0]][s], targets[s], wd.area_km2)
            summary[seed][s]["ewm_macro_pai@5%"] = summary[0][s]["ewm_macro_pai@5%"]
    write_json(folder / "metrics.json", summary)
    lines = ["# Chicago H3 — category-history seed repeat", "", f"Run `{folder.name}`, L28. Seed 0 and EWM reused from `{PILOT}`.",
             "Paired 95% intervals resample days within each seed; they do not estimate between-seed uncertainty.", "",
             "| Split | Seed | EWM macro PAI@5% | Total-history GRU | Category-history GRU | Paired Δ [95% CI] |",
             "|---|---:|---:|---:|---:|---:|"]
    for s in SPLITS:
        for seed, parts in summary.items():
            m = parts[s]
            lo, hi = m["delta"]["ci95"]
            lines.append(f"| {s} | {seed} | {m['ewm_macro_pai@5%']:.3f} | {m[HISTORIES[0]]['macro_pai@5%']:.3f} | "
                         f"{m[HISTORIES[1]]['macro_pai@5%']:.3f} | {m['delta']['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    vals = [m["validation"]["delta"]["delta"] for m in summary.values()]
    lines.extend(["", f"Validation mean Δ across seeds: {np.mean(vals):+.3f}; range [{min(vals):+.3f}, {max(vals):+.3f}].",
                  "Test-2025 is exploratory. No graph or OD runs were launched."])
    (folder / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/chicago"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify", type=Path)
    mode.add_argument("--check-inputs", action="store_true")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = a.out.resolve()
    if a.verify:
        verify_run(out, a.verify, arms=ARMS)
        m = json.loads((a.verify / "manifest.json").read_text())
        pilot_summary(out, m["labels"])
        if (m["seeds_trained"], m["pilot_manifest_sha256"], m["pilot_metrics_sha256"]) != (
            list(SEEDS), digest(out / PILOT / "manifest.json"), digest(out / PILOT / "metrics.json")):
            raise ValueError("repeat did not use the pinned pilot or seeds")
    elif a.check_inputs:
        *_, labels = prepare(out)
        pilot_summary(out, labels)
        print("Verified pinned mapping, budget and seed-0 pilot.")
    else:
        run(out)
