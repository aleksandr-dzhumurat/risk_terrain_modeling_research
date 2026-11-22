"""H2b: matched GRUs with zero, aligned, or permuted frozen community context."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import copy
import json
import logging
from pathlib import Path

import numpy as np
import polars as pl
import torch

from pipelines.chicago.constants import POI_KEYS
from .evaluation import budget_select
from .prediction_io import save_hex_predictions
from .common import digest, evaluate, paired_delta, run_id, write_json
from .h3_h1 import inputs, verify_run
from .h3_h2 import BUILDERS, poi_views
from .h3_spatial import gru_fit
from .models.hafusion import WIDTH, frozen_embedding

MODES = ("zero_context", "hafusion", "shuffled_context")
SHUFFLE_SEED = 0
AREA_SHA = "72f3478449dade65012d4ff172df71d5eb88ab7f1379b6f8d3986b7e01dbbf90"
EMBED_SHA = "e9c6150a0ff349110a4fb9bc35ba0755d72fae29fb3b02906a30207ec5d8e521"
SOURCE = "results/chicago_research/chi_hafusion_mp_attention/20261118T061032724532Z/hafusion_pretrain.pt"


def load_context(out):
    directory = out / "research/v1"
    manifest = directory / "manifest.json"
    meta = json.loads(manifest.read_text())
    if digest(manifest) != AREA_SHA or meta["splits"]["train"] != ["2023-01-01", "2023-12-31"]:
        raise ValueError("wrong regional v1 provenance")
    for name in ("area_index.parquet", "static_features.npy", "graph_od_train.npz"):
        if digest(directory / name) != meta["artifacts"][name]:
            raise ValueError(f"regional artifact changed: {name}")
    artifact = out / SOURCE
    if digest(artifact) != EMBED_SHA:
        raise ValueError("wrong pinned frozen HAFusion checkpoint")
    z = frozen_embedding({"dir": directory}, "attention", torch.device("cpu"), artifact)
    areas = pl.read_parquet(directory / "area_index.parquet").sort("area_index")
    np.testing.assert_array_equal(areas["area_index"].to_numpy(), np.arange(77))
    if z.shape != (77, WIDTH) or z.dtype != np.float32 or not np.isfinite(z).all():
        raise ValueError("invalid frozen district embedding")
    return areas["area_id"].to_numpy(), z


def context_views(wd, hex_areas, area_ids, z):
    row_of = {area: i for i, area in enumerate(area_ids)}
    active = np.unique(hex_areas)
    if len(hex_areas) != len(wd.static) or len(active) < 2 or len(row_of) != len(z) or not set(active) <= row_of.keys():
        raise ValueError("invalid train-only hex-to-area mapping")
    rng = np.random.default_rng(SHUFFLE_SEED)
    shuffled = rng.permutation(active)
    while (shuffled == active).any():
        shuffled = rng.permutation(active)
    perm = dict(zip(active.tolist(), shuffled.tolist()))
    aligned = z[[row_of[a] for a in hex_areas]]
    features = (np.zeros_like(aligned), aligned, z[[row_of[perm[a]] for a in hex_areas]])
    views = {}
    for mode, extra in zip(MODES, features):
        w = copy(wd)
        w.static = np.column_stack((wd.static, extra))
        w.n_static = w.static.shape[1]
        views[mode] = w
    return views, perm


def prepare(out):
    area_ids, z = load_context(out)
    path, wd, days, hexes, _, _ = inputs(out)
    meta = json.loads((path / "manifest.json").read_text())
    if tuple(meta["poi"]["groups"]) != POI_KEYS or not meta["poi"]["source_available"]:
        raise ValueError("missing or mismatched pinned POI groups")
    base = poi_views(wd, np.load(path / "poi_counts.npy", allow_pickle=False))["poi"]
    views, perm = context_views(base, hexes["area"].to_numpy(), area_ids, z)
    return path, wd, days, hexes, views, {str(k): v for k, v in perm.items()}


def run(out):
    if not torch.cuda.is_available():
        raise RuntimeError("H2b requires CUDA")
    torch.set_num_threads(4)
    path, wd, days, hexes, views, perm = prepare(out)
    print(f"H2B_PROVENANCE_OK {len(perm)} mapped community areas", flush=True)
    folder = out / "results/geo_h3_h2b" / run_id()
    folder.mkdir(parents=True)
    print(f"run directory: {folder}", flush=True)
    args = argparse.Namespace(hidden=32, epochs=100, patience=15, batch_days=16)
    write_json(folder / "manifest.json", {"dataset_manifest_sha256": digest(path / "manifest.json"),
        "code_sha256": {p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name("h3_spatial.py"),
                                                    Path(__file__).with_name("h3_h2.py"))},
        "regional_manifest_sha256": AREA_SHA, "embedding_sha256": EMBED_SHA, "embedding_source": SOURCE,
        "regional_mobility": "published 2023 rideshare aggregates in frozen context only; no hex OD",
        "poi": "same retrospective local OSM counts in all arms; regional encoder also uses retrospective POI",
        "area_mapping": "train modal community area from pinned hex index", "shuffle_seed": SHUFFLE_SEED,
        "permutation": perm, "seed": 0, "window": 28, "device": torch.cuda.get_device_name(),
        "config": vars(args), "graph": None, "validation_gate": "both aligned-minus-control 95% lower bounds >0"})
    metrics, preds = {}, {}
    splits = ("validation", "test")
    idx = {s: wd.target_days(s) for s in splits}
    targets = {s: wd.targets(idx[s]) for s in splits}
    for mode, v in views.items():
        arm = f"chi_h3_gru_{mode}"
        d = folder / arm
        d.mkdir()
        preds[mode] = dict(zip(splits, gru_fit(v, torch.device("cuda"), args, arm, None, d, builder=BUILDERS["gru"])))
        metrics[mode] = {}
        for s, x in preds[mode].items():
            if not np.isfinite(x).all():
                raise ValueError(f"nonfinite predictions: {arm}/{s}")
            save_hex_predictions(d / f"{s}.parquet", days, hexes, idx[s], targets[s], x)
            sets = Counter(budget_select(row, wd.area_km2, .05).tobytes() for row in x)
            metrics[mode][s] = {**evaluate(x, targets[s], wd.area_km2), "unique_sets": len(sets),
                                "days_with_modal_set": max(sets.values())}
        write_json(d / "metrics.json", metrics[mode])
        print(f"ARM_DONE {arm}", flush=True)
    delta = {mode: {s: paired_delta(preds["hafusion"][s], preds[mode][s], targets[s], wd.area_km2) for s in splits}
             for mode in ("zero_context", "shuffled_context")}
    gate = all(d["validation"]["ci95"][0] > 0 for d in delta.values())
    write_json(folder / "metrics.json", {"arms": metrics, "hafusion_minus_control": delta, "validation_gate": gate})
    lines = ["# Chicago H3 H2b — frozen community context", "", f"Run `{folder.name}`, GRU L28, seed 0, exploratory test.",
             "Same local POI in all arms. HAFusion uses retrospective POI and train-2023 regional rideshare OD. No hex OD or graph.", "",
             "| Split | Arm | PAI@5% | MAE | Poisson deviance | Unique sets | Modal-set days |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for s in splits:
        for mode in MODES:
            m = metrics[mode][s]
            lines.append(f"| {s} | {mode} | {m['pai@5%']:.3f} | {m['mae']:.3f} | {m['poisson_deviance']:.3f} | "
                         f"{m['unique_sets']} | {m['days_with_modal_set']}/{len(idx[s])} |")
    lines.append("")
    for mode, contrast in delta.items():
        for s, d in contrast.items():
            lo, hi = d["ci95"]
            lines.append(f"- {s}: aligned minus {mode} ΔPAI@5% {d['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}], paired day bootstrap.")
    lines.append(f"- Both validation lower bounds >0: **{gate}**. No additional arms launched.")
    (folder / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/chicago"))
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--verify", type=Path)
    mode.add_argument("--check-inputs", action="store_true")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = args.out.resolve()
    if args.verify or args.check_inputs:
        *_, perm = prepare(out)
        print(f"Verified regional provenance and deterministic permutation of {len(perm)} areas.")
        if args.verify:
            m = json.loads((args.verify / "manifest.json").read_text())
            if (m["regional_manifest_sha256"], m["embedding_sha256"], m["permutation"]) != (AREA_SHA, EMBED_SHA, perm):
                raise ValueError("downloaded run used different regional inputs")
            verify_run(out, args.verify, builders=BUILDERS, modes=MODES)
    else:
        run(out)
