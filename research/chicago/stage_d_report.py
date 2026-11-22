"""Summarize one complete, prespecified Stage D queue from its run log."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import polars as pl

from .common import digest, load_dataset, paired_delta
from .models.stage_d import MODES


def summarize(log: Path, out: Path, version: str, reference: Path):
    root = out.resolve()
    expected = {f"chi_{f}_{m}": (f, m) for f, modes in MODES.items() for m in modes}
    lines = log.read_text().splitlines()
    if not lines or lines[-1] != "STAGE_D_AGGREGATE_DONE":
        raise ValueError("Stage D queue is incomplete")
    runs = {}
    for line in lines:
        if line.startswith("run directory: "):
            suffix = line.split("/results/chicago_research/", 1)[1]
            run = root / "results/chicago_research" / suffix
            if run.parent.name in runs:
                raise ValueError(f"duplicate run: {run.parent.name}")
            runs[run.parent.name] = run
    if runs.keys() != expected.keys():
        raise ValueError("Stage D queue does not match prespecified arms")
    ds = load_dataset(root, version)
    area = ds["area_km2"]
    ref_key = None
    from .evaluation import budget_select

    def predictions(run):
        nonlocal ref_key
        d = pl.read_parquet(run / "predictions_test.parquet").sort("day_index", "area_index")
        key = d.select("day_index", "area_index", "y")
        if ref_key is None:
            ref_key = key
        elif not ref_key.equals(key):
            raise ValueError(f"different evaluation support: {run}")
        return (d[c].to_numpy().reshape(-1, len(area)) for c in ("y", "pred"))

    y, gru = predictions(reference)
    preds, metrics, devices = {}, {}, set()
    for name, (family, mode) in expected.items():
        run = runs[name]
        manifest = json.loads((run / "manifest.json").read_text())
        cfg = manifest["config"]
        if manifest["dataset_manifest"] != ds["manifest"]:
            raise ValueError(f"different dataset manifest: {run}")
        if (cfg["dataset_version"], cfg["model"], cfg["model_kwargs"], cfg["protocol"],
                cfg["window"], cfg["epochs"], cfg["seeds"], cfg["target"]) != (
                version, family, {"representation_mode": mode}, "full", 28, 100, [0], "total"):
            raise ValueError(f"unexpected config: {run}")
        if family != "region_context_control" and manifest["region_pretrain_sha256"] != digest(run / "region_pretrain.pt"):
            raise ValueError(f"invalid pretraining artifact: {run}")
        devices.add(manifest["device"])
        _, preds[name] = predictions(run)
        metrics[name] = json.loads((run / "metrics.json").read_text())["full/all"]

    def interval(d):
        lo, hi = d["ci95"]
        return f"{d['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    zero = preds["chi_region_context_control_none"]
    result = ["# Stage D: Chicago aggregate representations", "",
              f"Pinned `{version}`, {', '.join(sorted(devices))}, GRU L28, seed 0; test is exploratory.",
              "All arms have the same crime-history downstream architecture; the matched control has 32 zero context slots.",
              "The existing full-input GRU is an external reference, not a feature-matched ablation.",
              "Intervals are paired 10k day-bootstrap CIs, not across seeds or adjusted for multiple comparisons.", "",
              "| Arm | Val PAI@5% | Test PAI@5% | Test MAE | ΔPAI vs zero | ΔPAI vs full-input GRU | ΔPAI vs EWM-30 |",
              "|---|---:|---:|---:|---|---|---|"]
    for name, m in metrics.items():
        p = preds[name]
        val, test = m["validation_ensemble"], m["ensemble"]
        result.append(f"| {name.removeprefix('chi_')} | {val['pai@5%']:.3f} | {test['pai@5%']:.3f} | "
                      f"{test['mae']:.3f} | {interval(paired_delta(p, zero, y, area))} | "
                      f"{interval(paired_delta(p, gru, y, area))} | {interval(m['ensemble_vs_ewm30'])} |")
    result += ["", "## Prespecified mechanism contrasts", "", "| Contrast (left − right) | Δ val PAI | Δ test PAI [95% CI] |",
               "|---|---:|---|"]
    for f, first, controls in (("autost_day", "learned", ("fixed", "no_contrast", "random")),
                               ("graphst_day", "full", ("no_adv", "no_cross", "random")),
                               ("cookie_pm", "shared_unique", ("shared", "unique", "concat", "random"))):
        a = f"chi_{f}_{first}"
        for ctl in controls:
            b = f"chi_{f}_{ctl}"
            dv = metrics[a]["validation_ensemble"]["pai@5%"] - metrics[b]["validation_ensemble"]["pai@5%"]
            result.append(f"| {f}: {first} − {ctl} | {dv:+.3f} | {interval(paired_delta(preds[a], preds[b], y, area))} |")
    result += ["", "## Territorial selection diagnostic", "",
               "| Arm | Distinct top-budget test sets | Days with modal set |", "|---|---:|---:|"]
    for name, p in {**preds, "full-input GRU": gru}.items():
        counts = Counter(budget_select(row, area, 0.05).tobytes() for row in p)
        result.append(f"| {name.removeprefix('chi_')} | {len(counts)} | {max(counts.values())}/{len(p)} |")
    result += ["", f"Queue log: `{log}`. External reference: `{reference}`.", "",
               "| Arm | Run ID |", "|---|---|"]
    result.extend(f"| {name} | `{path.name}` |" for name, path in runs.items())
    result.append("")
    return "\n".join(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("log", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--out", type=Path, default=Path("data/chicago"))
    p.add_argument("--version", default="v1")
    args = p.parse_args()
    print(summarize(args.log, args.out, args.version, args.reference), end="")
