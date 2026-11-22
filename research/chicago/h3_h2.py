"""Matched GRU L28 ablation of local POI on the pinned Chicago H3 grid."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import copy
import json
import logging
from pathlib import Path

import numpy as np
import torch

from pipelines.chicago.constants import POI_KEYS
from .evaluation import budget_select
from .prediction_io import save_hex_predictions
from .common import digest, evaluate, paired_delta, run_id, write_json
from .h3_h1 import inputs, verify_run
from .h3_spatial import gru_fit
from .models.gru import SeqGRU

MODES = ("no_poi", "poi")
BUILDERS = {"gru": SeqGRU}


def poi_views(wd, counts):
    """Identical heads and spatial universe; normalize over the fixed train-supported cells."""
    if (counts.shape != (len(wd.static), len(POI_KEYS)) or not np.issubdtype(counts.dtype, np.integer)
            or np.any(counts < 0)):
        raise ValueError("invalid local POI counts")
    p = np.log1p(counts.astype(np.float64))
    p = ((p - p.mean(0)) / p.std(0).clip(min=1e-6)).astype(np.float32)
    result = {}
    for mode in MODES:
        w = copy(wd)
        w.static = np.column_stack((wd.static, p if mode == "poi" else np.zeros_like(p)))
        w.n_static = w.static.shape[1]
        result[mode] = w
    return result


def run(out):
    if not torch.cuda.is_available():
        raise RuntimeError("H2 screening requires CUDA")
    torch.set_num_threads(4)
    path, wd, days, hexes, _, _ = inputs(out)
    meta = json.loads((path / "manifest.json").read_text())
    if tuple(meta["poi"]["groups"]) != POI_KEYS or not meta["poi"]["source_available"]:
        raise ValueError("missing or mismatched pinned POI groups")
    counts = np.load(path / "poi_counts.npy", allow_pickle=False)
    views = poi_views(wd, counts)
    folder = out / "results/geo_h3_h2" / run_id()
    folder.mkdir(parents=True)
    print(f"run directory: {folder}", flush=True)
    args = argparse.Namespace(hidden=32, epochs=100, patience=15, batch_days=16)
    write_json(folder / "manifest.json", {"dataset_manifest_sha256": digest(path / "manifest.json"),
              "code_sha256": {p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name("h3_spatial.py"))},
              "seed": 0, "window": 28, "device": torch.cuda.get_device_name(), "config": vars(args),
              "groups": POI_KEYS, "poi_hexes": int(counts.any(1).sum()), "poi_objects": int(counts.sum()),
              "poi": "retrospective OSM; log1p and standardized over fixed train-supported hexes; zero columns in control",
              "graph": None, "od": None, "validation_gate": "paired PAI delta 95% CI lower bound >0"})
    metrics, predictions = {}, {}
    splits = ("validation", "test")
    indices = {s: wd.target_days(s) for s in splits}
    for mode, v in views.items():
        arm = f"chi_h3_gru_{mode}"
        d = folder / arm
        d.mkdir()
        predictions[mode] = dict(zip(splits, gru_fit(v, torch.device("cuda"), args, arm, None, d, builder=SeqGRU)))
        metrics[mode] = {}
        for s, x in predictions[mode].items():
            idx = indices[s]
            y = wd.targets(idx)
            if not np.isfinite(x).all():
                raise ValueError(f"nonfinite predictions: {arm}/{s}")
            save_hex_predictions(d / f"{s}.parquet", days, hexes, idx, y, x)
            sets = Counter(budget_select(row, wd.area_km2, .05).tobytes() for row in x)
            metrics[mode][s] = {**evaluate(x, y, wd.area_km2), "unique_sets": len(sets),
                                "days_with_modal_set": max(sets.values())}
        write_json(d / "metrics.json", metrics[mode])
        print(f"ARM_DONE {arm}", flush=True)
    delta = {s: paired_delta(predictions["poi"][s], predictions["no_poi"][s], wd.targets(indices[s]), wd.area_km2)
             for s in splits}
    gate = delta["validation"]["ci95"][0] > 0
    write_json(folder / "metrics.json", {"arms": metrics, "poi_minus_control": delta, "validation_gate": gate})
    lines = ["# Chicago H3 H2 — local POI ablation", "", f"Run `{folder.name}`, `h3_res9_v1`, seed 0, exploratory test.",
             "Identical GRU L28 (including five static slots); only local retrospective POI varies. No OD or graph.", "",
             "| Split | Arm | PAI@5% | MAE | Poisson deviance | Unique sets | Modal-set days |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for s in splits:
        for mode in MODES:
            m = metrics[mode][s]
            lines.append(f"| {s} | {mode} | {m['pai@5%']:.3f} | {m['mae']:.3f} | {m['poisson_deviance']:.3f} | "
                         f"{m['unique_sets']} | {m['days_with_modal_set']}/{len(indices[s])} |")
    lines.append("")
    for s, d in delta.items():
        lo, hi = d["ci95"]
        lines.append(f"- {s}: POI minus control ΔPAI@5% {d['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}], paired day bootstrap.")
    lines.append(f"- Validation gate for a multi-seed repeat (95% CI lower bound >0): **{gate}**. No additional arms launched.")
    (folder / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/chicago"))
    p.add_argument("--verify", type=Path)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if args.verify:
        verify_run(args.out.resolve(), args.verify, builders=BUILDERS, modes=MODES)
    else:
        run(args.out.resolve())
