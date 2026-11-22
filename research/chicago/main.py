"""CLI for Chicago research experiments (docs/chicago_graph_research.md §6.2).

Usage:
    uv run research/chicago/main.py build --dataset-version v1 \
        [--silver-version chicago_20261117_v1] [--gold-version chicago_20261117_v1]
    uv run research/chicago/main.py train --model gru --dataset-version v1 --window 28 \
        --experiment-id gru_L28 [--seeds 0 1 2] [--epochs 100] [--protocol full]
    uv run research/chicago/main.py train ... --resume results/chicago_research/<exp>/<run>
    uv run research/chicago/main.py check --dataset-version v1
    uv run research/chicago/main.py list
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.chicago.datasets.build import build  # noqa: E402  (needs ROOT on sys.path)


def cmd_build(args):
    manifest = build(Path(args.out).resolve(), args.silver_version, args.gold_version,
                     args.dataset_version)
    print(f"built dataset {args.dataset_version}: {manifest['n_days']} days, "
          f"silver={manifest['silver_version']}, gold={manifest['gold_version']}")


def cmd_train(args):
    import json

    from research.chicago.runner import default_config, train_run
    out = Path(args.out).resolve()
    resume = Path(args.resume).resolve() if args.resume else None
    overrides = {}
    if args.config:
        overrides = json.loads(Path(args.config).read_text())
        if overrides.get("model") != args.model:
            raise ValueError(f"config {args.config} is for model {overrides.get('model')}")
    kwargs = json.loads(args.kwargs) if args.kwargs else {}
    cfg = default_config(model=args.model, dataset_version=args.dataset_version,
                         window=args.window, protocol=args.protocol, seeds=args.seeds,
                         epochs=args.epochs, patience=args.patience, batch_days=args.batch_days,
                         lr=args.lr, hidden=args.hidden, model_kwargs=kwargs,
                         target=args.target,
                         experiment_id=args.experiment_id or f"{args.model}_L{args.window}")
    cfg.update({k: v for k, v in overrides.items()
                if k not in ("model", "dataset_version", "model_kwargs")})
    run_dir = train_run(cfg, out, resume)
    print(f"run directory: {run_dir}")


def cmd_check(args):
    """Gate A self-checks on a built dataset (see also tests/test_chicago_research.py)."""
    import json

    import numpy as np
    import polars as pl

    from research.chicago.common import load_dataset, resolve_layer
    from research.chicago.datasets.windows import CRIME_COL, ewm_past

    out = Path(args.out).resolve()
    ds = load_dataset(out, args.dataset_version)  # verifies artifact hashes
    gv, gdir, _ = resolve_layer(out, "gold", ds["manifest"]["gold_version"])
    mt = pl.read_parquet(gdir / "model_table.parquet").sort("day", "area")
    gold_ewm = mt["crime_count_ewm30_past"].to_numpy().astype(np.float64).reshape(-1, 77)
    ours = ewm_past(ds["X"][..., CRIME_COL].astype(np.float64), 30)
    same = np.array_equal(np.isnan(gold_ewm), np.isnan(ours)) and \
        np.allclose(gold_ewm[1:], ours[1:], equal_nan=True)
    totals = np.array_equal(ds["Y"].sum(axis=2).astype(np.int64),
                            mt["target_crime_count"].to_numpy().reshape(-1, 77).astype(np.int64))
    adj = ds["adj"]
    checks = {
        "artifact_hashes": True,
        "ewm30_matches_gold": bool(same),
        "y_totals_match_gold_targets": bool(totals),
        "adjacency_symmetric_no_selfloops": bool((adj == adj.T).all() and
                                                  (np.diag(adj) == 0).all()),
        "chronological_splits": True,
    }
    splits = ds["days"]["split"].to_list()
    order = [splits.index(s) for s in ("train", "validation", "test")]
    checks["chronological_splits"] = order == sorted(order)
    days = ds["days"]["day"].to_list()
    ok = all(checks.values())
    print(json.dumps({"dataset_version": args.dataset_version, "n_days": len(days),
                      "checks": checks, "status": "PASS" if ok else "FAIL"}, indent=2))
    if not ok:
        sys.exit(1)


def cmd_list(args):
    import json

    out = Path(args.out).resolve()
    rdir = out / "research"
    if rdir.exists():
        for m in sorted((rdir).glob("*/manifest.json")):
            man = json.loads(m.read_text())
            print(f"dataset\t{man['dataset_version']}\t{man['n_days']} days\t"
                  f"silver={man['silver_version']}\tgold={man['gold_version']}")
    root = out / "results" / "chicago_research"
    if root.exists():
        for report in sorted(root.glob("*/*/report.md")):
            run = report.parent
            cfg = json.loads((run / "config.json").read_text())
            print(f"run\t{run.parent.name}/{run.name}\t{cfg['model']}\tL={cfg['window']}\t"
                  f"seeds={cfg['seeds']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/chicago")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build research tensors from pinned Silver/Gold")
    b.add_argument("--dataset-version", required=True)
    b.add_argument("--silver-version")
    b.add_argument("--gold-version")
    b.set_defaults(func=cmd_build)
    t = sub.add_parser("train", help="train one model/experiment (stage A–D)")
    t.add_argument("--model", choices=["gru", "tcn", "dcrnn", "gwnet", "stgcn", "mtgnn",
                                       "crimeforecaster", "mc_gru", "hagen", "static",
                                        "stshn", "sthsl", "mist", "hetero_temporal",
                                        "deepcrime_crime_only", "hafusion_mp", "region_context_control",
                                        "autost_day", "graphst_day", "cookie_pm"],
                   required=True)
    t.add_argument("--dataset-version", required=True)
    t.add_argument("--window", type=int, default=28, choices=[7, 28, 56])
    t.add_argument("--protocol", default="full", choices=["full", "spatial_holdout"])
    t.add_argument("--target", default="total", choices=["total", "categories"],
                   help="total: one output per area; categories: per-channel over the "
                        "26-crime-type vocabulary (multi-channel models only)")
    t.add_argument("--experiment-id")
    t.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    t.add_argument("--epochs", type=int, default=100)
    t.add_argument("--patience", type=int, default=15)
    t.add_argument("--batch-days", type=int, default=32)
    t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--hidden", type=int, default=32)
    t.add_argument("--kwargs", help='model kwargs JSON, e.g. \'{"supports": ["adj", "od_rs"]}\'')
    t.add_argument("--config", help="frozen config JSON (research/chicago/configs/); "
                                    "CLI args below override epochs/patience/seeds")
    t.add_argument("--resume", help="run directory to resume")
    t.set_defaults(func=cmd_train)
    c = sub.add_parser("check", help="Gate A self-checks on a built dataset")
    c.add_argument("--dataset-version", required=True)
    c.set_defaults(func=cmd_check)
    l = sub.add_parser("list", help="list datasets and runs")
    l.set_defaults(func=cmd_list)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
