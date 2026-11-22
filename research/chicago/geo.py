"""Geo-layer training on point events (H3 res9) from gold/crime_events_geo.parquet.

Implements the training experiment proposed in data/chicago/reports/geo_events.md:
760k point events -> H3 res9 hexes x days (the aggregation area-level models lose
by construction), matched temporal baselines (EWM-30, GRU) on hex counts,
territorial PAI by actual hex area, and a broadcast control: hex predictions
aggregated to community areas vs area-level models on identical area targets
(mechanical fine-grid gain vs informational gain of coordinates).

Mobility is known only at area level and is never assigned to hexes (geo_events.md,
plan §10.3). No person/ride entities. Results land in results/geo_h3/ and reports/
geo_h3/; a dedicated section is appended to reports/hetero_graph/report.md (the
final Chicago report), between idempotent markers.

CLI: --stage build|model|report|all; --h3-res 9; --min-train-events 30;
train args mirror research/chicago (seeds, epochs, patience, batch-days, lr, hidden).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import re
import time
from pathlib import Path

import numpy as np
import polars as pl

from pipelines.chicago.versions import current_version, validate_snapshot
from pipelines.chicago import constants, geography
from pipelines.chicago.constants import N_AREAS
from pipelines.chicago.geography import digest, hex_area_mapping, hex_assign, load_geo

from research.chicago.common import (calendar_matrix, evaluate, paired_delta,
                                     write_json)
from research.chicago.datasets.windows import WindowData, ewm_past
from research.chicago.models import EWM30Baseline, SeqGRU
from research.chicago.evaluation import day_hits
from research.chicago.prediction_io import save_hex_predictions

_save_hex_preds = save_hex_predictions  # compatibility for older experiment imports

log = logging.getLogger("chicago_geo")

GEO_MIN_TRAIN_EVENTS = 30
SECTION_BEGIN = "<!-- GEO SECTION BEGIN -->"
SECTION_END = "<!-- GEO SECTION END -->"


def resolve_gold(out: Path) -> tuple[str, Path]:
    version = current_version(out, "gold")
    if version in (None, "unversioned"):
        raise ValueError("no versioned active Gold; build it first (see data/chicago/reports/geo_events.md)")
    directory = out / "versions" / "gold" / version
    validate_snapshot(directory)
    if not (directory / "data" / "crime_events_geo.parquet").is_file():
        raise ValueError(f"Gold {version} has no crime_events_geo.parquet; rebuild Gold with the geo layer")
    return version, directory / "data"


def area_mode(rows: pl.DataFrame) -> pl.DataFrame:
    """Dominant area per hex; ties broken by the smaller area id, purity reported."""
    return (rows.group_by("h3_cell", "area_from_point")
            .agg(n=pl.len())
            .with_columns(rank=(pl.struct("n", "area_from_point")
                                .rank(method="ordinal").over("h3_cell")).alias("rank"))
            .filter(pl.col("rank") == 1)
            .sort("h3_cell")
            .drop("rank"))


def build(out: Path, h3_res: int, min_events: int) -> dict:
    import h3

    gdir = out / "graph_geo"
    if (gdir / "manifest.json").exists():
        raise ValueError(f"geo graph exists: {gdir}; remove it or bump the config")
    gdir.mkdir(parents=True)
    version, data = resolve_gold(out)
    events = pl.read_parquet(data / "crime_events_geo.parquet")
    mt = pl.read_parquet(data / "model_table.parquet").sort("day", "area")
    splits = mt.group_by("day", "split").agg(n=pl.len()).sort("day")
    if splits["n"].unique().to_list() != [N_AREAS]:
        raise ValueError("gold grid broken")
    days = splits["day"].to_list()
    if days != [days[0] + dt.timedelta(days=i) for i in range(len(days))]:
        raise ValueError("gold days must be contiguous")
    split_of = dict(zip(splits["day"], splits["split"]))
    day_index = {d: i for i, d in enumerate(days)}
    train_days = [d for d in days if split_of[d] == "train"]

    localized = events.filter(pl.col("coordinates_available") & pl.col("area_from_point").is_not_null())
    cells = hex_assign(localized["latitude"].to_numpy(), localized["longitude"].to_numpy(), h3_res)
    localized = localized.with_columns(pl.Series("h3_cell", cells))
    support = (localized.filter(pl.col("event_date").is_in(train_days))
               .group_by("h3_cell").agg(n_train_events=pl.len()))
    keep = support.filter(pl.col("n_train_events") >= min_events)
    kept_cells = set(keep["h3_cell"].to_list())
    dropped = localized.filter(~pl.col("h3_cell").is_in(kept_cells))
    used = localized.filter(pl.col("h3_cell").is_in(kept_cells))
    hexes = sorted(kept_cells)
    index_of = {c: i for i, c in enumerate(hexes)}
    H = len(hexes)
    log.info("res=%d: %d localized events, %d hexes kept (>= %d train events), "
             "%d events in dropped hexes", h3_res, localized.height, H, min_events, dropped.height)

    # Area mapping: modal localized area per hex from TRAIN events only (a model
    # input must not depend on future events); ties by smaller area id.
    train_used = used.filter(pl.col("event_date").is_in(train_days))
    mapping = hex_area_mapping(train_used)
    purity = (train_used.group_by("h3_cell").agg(total=pl.len())
              .join(mapping, on="h3_cell").with_columns(
                  area_purity=pl.col("n") / pl.col("total")))
    hex_rows = (pl.DataFrame({"h3_cell": hexes}).join(
        support.rename({"h3_cell": "h3_cell"}), on="h3_cell", how="left")
        .join(purity.select("h3_cell", "area_from_point", "area_purity"), on="h3_cell", how="left")
        .with_columns(
            hex_index=pl.int_range(pl.len()),
            area_km2=pl.col("h3_cell").map_elements(
                lambda c: h3.cell_area(c, unit="km^2"), return_dtype=pl.Float64))
        .with_columns(pl.col("n_train_events").fill_null(0))
        .select("hex_index", "h3_cell", "area_from_point", "area_purity",
                "n_train_events", "area_km2")
        .sort("hex_index"))
    hex_rows = hex_rows.rename({"area_from_point": "area"})
    if hex_rows["area"].null_count():
        raise ValueError("unmapped hexes without events; internal error")
    hex_rows.write_parquet(gdir / "hex_index.parquet")

    # X crime counts [D, H, 1]; absence of an event in a published registry is a true zero.
    x = np.zeros((len(days), H), np.int64)
    counts = used.group_by("event_date", "h3_cell").agg(n=pl.len())
    for day, cell, n in counts.iter_rows():
        x[day_index[dt.date.fromisoformat(str(day))], index_of[cell]] = n
    X = x[..., None].astype(np.float32)
    np.save(gdir / "X.npy", X)

    # Area targets for the broadcast control, identical universe to the area models.
    targets = mt["target_crime_count"].to_numpy().reshape(-1, N_AREAS)
    np.save(gdir / "targets_area.npy", targets)

    # Hex adjacency: H3 grid disk ring 1, restricted to kept hexes; symmetric, no self loops.
    adj = np.zeros((H, H), np.float32)
    member = set(hexes)
    for cell, i in index_of.items():
        for nb in h3.grid_disk(cell, 1):
            if nb in member and nb != cell:
                adj[i, index_of[nb]] = 1
    if not (adj == adj.T).all() or (np.diag(adj) != 0).any():
        raise ValueError("hex adjacency must be symmetric without self loops")
    np.savez_compressed(gdir / "graph_static.npz", adjacency=adj)

    pl.DataFrame({"day_index": range(len(days)), "day": days,
                  "split": [split_of[d] for d in days]}).write_parquet(gdir / "days.parquet")

    artifacts = ["hex_index.parquet", "X.npy", "targets_area.npy", "graph_static.npz", "days.parquet"]
    manifest = {
        "h3_res": h3_res, "min_train_events": min_events, "gold_version": version,
        "n_days": len(days), "n_hexes": H,
        "splits": {s: [str(min(d for d in days if split_of[d] == s)),
                       str(max(d for d in days if split_of[d] == s))]
                   for s in ("train", "validation", "test")},
        "events": {"localized": localized.height, "used": used.height,
                   "dropped_low_support_hexes": dropped.height,
                   "note": "dropped hexes (< min train events) are excluded from hex targets; "
                           "area targets are unaffected"},
        "area_mapping": "modal localized area (area_from_point) per hex from TRAIN events "
                        "only; ties by smaller id; purity computed on train events",
        "zeros": "no event in the registry on a hex-day is a true zero, not missing disclosure",
        "mobility": "area-level only; never assigned to hexes (geo_events.md, plan §10.3)",
        "sources": {"gold/crime_events_geo.parquet": digest(data / "crime_events_geo.parquet"),
                    "gold/model_table.parquet": digest(data / "model_table.parquet")},
        "artifacts": {a: digest(gdir / a) for a in artifacts},
        "code_sha256": {"research/chicago/geo.py": digest(Path(__file__)),
                        "pipelines/chicago/constants.py": digest(Path(constants.__file__)),
                        "pipelines/chicago/geography.py": digest(Path(geography.__file__))},
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    write_json(gdir / "manifest.json", manifest)
    log.info("geo graph built: %d hexes, %d adjacency edges", H, int(adj.sum()))
    return manifest


def broadcast(pred_hex: np.ndarray, hexes: pl.DataFrame) -> np.ndarray:
    """Sum hex predictions into their mapped community areas; [D, H] -> [D, 77]."""
    area = hexes["area"].to_numpy() - 1
    out = np.zeros((N_AREAS, pred_hex.shape[0]))
    np.add.at(out, area, pred_hex.T)
    return out.T


def _train_gru(geo, args, device):
    import torch

    days = geo["days"]["day"].to_list()
    cal = calendar_matrix(days)
    static = np.stack([geo["hexes"]["area_km2"].to_numpy(),
                        np.log1p(geo["hexes"]["n_train_events"].to_numpy())], axis=-1)
    wd = WindowData(geo["X"], None, static, cal, geo["X"][..., 0],
                    geo["days"]["split"].to_list(), window=args.window, area_km2=geo["hexes"]["area_km2"].to_numpy())
    model_args = dict(n_dynamic=wd.n_dynamic, n_static=wd.n_static, n_cal=wd.n_cal,
                      hidden=args.hidden)
    val_days = wd.target_days("validation")
    test_days = wd.target_days("test")
    y_val, y_test = wd.targets(val_days), wd.targets(test_days)
    km2 = wd.area_km2
    preds = {}
    for seed in args.seeds:
        torch.manual_seed(seed)
        np_rng = np.random.default_rng(seed)
        model = SeqGRU(**model_args).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
        train_days = wd.target_days("train")
        best, best_epoch, best_state = -np.inf, -1, None
        for epoch in range(args.epochs):
            model.train()
            order = np_rng.permutation(train_days)
            for lo in range(0, len(order), args.batch_days):
                idx = order[lo:lo + args.batch_days]
                batch = wd.batch(idx)
                pred = model(torch.from_numpy(batch["dyn"]).to(device),
                             torch.from_numpy(batch["static"]).to(device),
                             torch.from_numpy(batch["cal"]).to(device))
                target = torch.from_numpy(wd.targets(idx).astype(np.float32)).to(device)
                loss = torch.nn.functional.poisson_nll_loss(pred, target, log_input=False)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                opt.step()
            model.eval()
            with torch.no_grad():
                p_val = model.predict_days(wd, val_days) if device.type == "cpu" else \
                    model(torch.from_numpy(wd.batch(val_days)["dyn"]).to(device),
                          torch.from_numpy(wd.batch(val_days)["static"]).to(device),
                          torch.from_numpy(wd.batch(val_days)["cal"]).to(device)).cpu().numpy()
            val_pai = evaluate(p_val, y_val, km2).get("pai@5%", float("-inf"))
            if val_pai > best:
                best, best_epoch = val_pai, epoch
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if epoch - best_epoch >= args.patience:
                break
        # Both val and test predictions come from the restored best checkpoint:
        # the validation- calibration and aggregation uses exactly the state
        # that produced the test predictions, never the last-epoch weights.
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            def _pass(day_idx):
                b = wd.batch(day_idx)
                return model(torch.from_numpy(b["dyn"]).to(device),
                             torch.from_numpy(b["static"]).to(device),
                             torch.from_numpy(b["cal"]).to(device)).cpu().numpy()
            p_val = _pass(val_days)
            p_test = _pass(test_days)
        preds[seed] = (p_val, p_test)
        log.info("geo GRU seed %d: best epoch %d, val PAI@5%% %.3f", seed, best_epoch + 1, best)
    return wd, preds, val_days, test_days, y_val, y_test, km2


def model_stage(out: Path, args) -> None:
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    geo = load_geo(out)
    manifest = geo["manifest"]
    days = geo["days"]
    wd, preds, val_days, test_days, y_val, y_test, km2 = _train_gru(geo, args, device)
    rdir = out / "results" / "geo_h3"
    rdir.mkdir(parents=True, exist_ok=True)

    raw = geo["X"][..., 0].astype(np.float64)
    ewm_val = EWM30Baseline().predict(raw, val_days)
    ewm_test = EWM30Baseline().predict(raw, test_days)

    ens_test = np.mean([p for _, p in preds.values()], axis=0)
    for seed, (_, p_test) in preds.items():
        save_hex_predictions(rdir / f"pred_test_gru_seed{seed}.parquet", days, geo["hexes"], test_days, y_test, p_test)
    save_hex_predictions(rdir / "predictions_test.parquet", days, geo["hexes"], test_days, y_test, ens_test)

    metrics = {"hex": {
        "gru_ensemble": evaluate(ens_test, y_test, km2),
        **{f"gru_seed{s}": evaluate(p, y_test, km2) for s, (_, p) in preds.items()},
        "ewm30": evaluate(ewm_test, y_test, km2),
        "n_params": SeqGRU(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=args.hidden).n_params,
    }}
    metrics["hex"]["gru_vs_ewm30"] = paired_delta(ens_test, ewm_test, y_test, km2)

    # Broadcast control, coverage-matched (primary): both sides see exactly the
    # same events - those localized into kept hexes - aggregated through the same
    # train-only modal hex->area mapping that sums the predictions. Area-level
    # EWM runs on this identical series, so the comparison isolates grid choice.
    area_km2_area = pl.read_parquet(out / "silver" / "areas.parquet").sort("area")["area_km2"].to_numpy()
    targets_kept = broadcast(geo["X"][..., 0].astype(np.float64), geo["hexes"])  # [D, 77]
    ewm_kept_test = EWM30Baseline().predict(targets_kept, test_days)
    ens_val = np.mean([p for p, _ in preds.values()], axis=0)
    agg_val = broadcast(ens_val, geo["hexes"])
    agg_test = broadcast(ens_test, geo["hexes"])
    # Validation-period mean scaling from the SAME best-state predictions as test;
    # test targets never calibrate the aggregation.
    scale = targets_kept[val_days].sum() / max(agg_val.sum(), 1e-9)
    coverage = float(targets_kept[test_days].sum() / max(geo["targets_area"][test_days].sum(), 1))
    metrics["broadcast"] = {
        "universe": "events localized into kept hexes, aggregated via the train-only "
                    "hex->area modal mapping; identical coverage and attribution on both sides",
        "scaling_factor_val_beststate": float(scale),
        "kept_share_of_test_events": round(coverage, 4),
        "hex_summed": evaluate(agg_test, targets_kept[test_days], area_km2_area),
        "hex_summed_scaled": evaluate(agg_test * scale, targets_kept[test_days], area_km2_area),
        "area_ewm30": evaluate(ewm_kept_test, targets_kept[test_days], area_km2_area),
    }
    metrics["broadcast"]["hex_vs_area_ewm30"] = paired_delta(
        agg_test, ewm_kept_test, targets_kept[test_days], area_km2_area)
    metrics["broadcast"]["hex_scaled_vs_area_ewm30"] = paired_delta(
        agg_test * scale, ewm_kept_test, targets_kept[test_days], area_km2_area)

    # Secondary, explicitly incomparable: full area targets (all events, reported
    # area attribution, different coverage). Kept for continuity only.
    targets = geo["targets_area"]
    ewm_area_test = EWM30Baseline().predict(targets.astype(np.float64), test_days)
    metrics["broadcast"]["full_targets_incomparable"] = {
        "note": "different event coverage (kept hexes only vs all events) and different "
                "attribution (point-localized vs reported area); not an estimate of "
                "geo-detail value",
        "hex_summed_scaled": evaluate(agg_test * scale, targets[test_days], area_km2_area),
        "area_ewm30": evaluate(ewm_area_test, targets[test_days], area_km2_area),
    }

    # Same comparison against the area-level graph models, when their predictions
    # exist, on the coverage-matched universe.
    hetero = out / "results" / "hetero_graph" / "full"
    if hetero.is_dir() and list(hetero.glob("pred_*.parquet")):
        for f in sorted(hetero.glob("pred_*.parquet")):
            name = f.stem.removeprefix("pred_")
            if "_seed" in name:
                continue
            p = pl.read_parquet(f).sort("day", "area_id")["pred"].to_numpy().reshape(-1, N_AREAS)
            metrics["broadcast"][f"hex_scaled_vs_{name}"] = paired_delta(
                agg_test * scale, p, targets_kept[test_days], area_km2_area)

    write_json(rdir / "metrics.json", metrics)
    write_report(out, geo, metrics, args)
    log.info("geo model done: hex PAI@5%% ensemble %.3f, EWM %.3f",
             metrics["hex"]["gru_ensemble"].get("pai@5%"), metrics["hex"]["ewm30"].get("pai@5%"))


def write_report(out: Path, geo, metrics, args) -> None:
    rdir = out / "reports" / "geo_h3"
    rdir.mkdir(parents=True, exist_ok=True)
    m = geo["manifest"]
    hex_m = metrics["hex"]
    b = metrics["broadcast"]
    lines = ["# Geo layer: H3 res9 point-event training", "",
             f"Point events from Gold `{m['gold_version']}` (`crime_events_geo.parquet`, see "
             "data/chicago/reports/geo_events.md) aggregated to H3 res9 hexes x days.",
             f"{m['n_hexes']} hexes (>= {m['min_train_events']} train events), "
             f"{m['events']['used']} events used, {m['events']['dropped_low_support_hexes']} "
             "in dropped low-support hexes. Registry absence on a hex-day is a true zero. "
             "Hex->area mapping is the modal localized area from TRAIN events only. "
             "Mobility stays area-level and is never assigned to hexes (§10.3).", "",
             "## Scope of this run", "",
             "This is a per-hex GRU WITHOUT graph messages: the hex adjacency is built "
             "(`graph_geo/graph_static.npz`) but unused by this model. The run tests whether "
             "learnable temporal dynamics on the H3 grid beat EWM-30 on that grid; it does NOT "
             "test H3-GNN effectiveness. Hex-level and area-level PAI are not directly "
             "comparable (different territorial budgets); cross-level statements use only the "
             "coverage-matched broadcast control below.", "",
             "## Hex-level next-day forecast", "",
             "| model | PAI@5% | hit@5% | PAI@1% | PAI@10% | MAE |", "|---|---:|---:|---:|---:|---:|"]
    for name in ("gru_ensemble", *[f"gru_seed{s}" for s in args.seeds], "ewm30"):
        r = hex_m[name]
        lines.append(f"| {name} | {r.get('pai@5%')} | {r.get('hit@5%')} | "
                     f"{r.get('pai@1%')} | {r.get('pai@10%')} | {r.get('mae'):.3f} |")
    c = hex_m["gru_vs_ewm30"]
    lines += ["", f"GRU vs EWM-30 ΔPAI@5%: {c['delta']:+.3f} "
                  f"(95% CI {c['ci95'][0]:+.3f}..{c['ci95'][1]:+.3f}, day bootstrap 10k)", "",
              f"Current conclusion on this grid: the per-hex GRU "
              f"{'beats' if c['delta'] > 0 else 'does not beat'} EWM-30.", "",
              "## Broadcast control, coverage-matched (hex -> community areas)", "",
              "Both sides see exactly the same events: those localized into kept hexes "
              f"({b['kept_share_of_test_events']:.1%} of test events), aggregated through the "
              "same train-only modal hex->area mapping. Validation-mean scaling "
              f"{b['scaling_factor_val_beststate']:.3f} is computed from the same best-state "
              "predictions as the test outputs.", "",
              "| predictor (area level) | PAI@5% | hit@5% | MAE |", "|---|---:|---:|---:|"]
    for name in ("hex_summed", "hex_summed_scaled", "area_ewm30"):
        r = b[name]
        lines.append(f"| {name} | {r.get('pai@5%')} | {r.get('hit@5%')} | {r.get('mae'):.3f} |")
    for name, comp in b.items():
        if name.startswith("hex") and isinstance(comp, dict) and "ci95" in comp:
            lines.append(f"- {name}: ΔPAI@5% {comp['delta']:+.3f} "
                         f"(CI {comp['ci95'][0]:+.3f}..{comp['ci95'][1]:+.3f})")
    lines += ["", "The full-targets comparison (all events, reported-area attribution) is kept "
              "in metrics.json under `broadcast.full_targets_incomparable` and must not be "
              "read as an estimate of geo-detail value.",
              "Exploratory: single split, test 2025 previously examined, no multiple-comparison "
              "correction; seeds do not substitute geographic folds. H3-GNN (graph messages on "
              "the hex adjacency) is future work with its own experiment ID."]
    (rdir / "report.md").write_text("\n".join(lines) + "\n")
    write_json(rdir / "metrics.json", metrics)

    section = [SECTION_BEGIN,
               "## Geo layer: H3 res9 point-event training (separate experiment)", "",
               f"Detail: `reports/geo_h3/report.md`, metrics: `results/geo_h3/`. "
               f"{m['n_hexes']} hexes from `crime_events_geo.parquet` (Gold `{m['gold_version']}`), "
               "registry-absent hex-days are true zeros, mobility never assigned to hexes, "
               "hex->area mapping from train events only.", "",
               "Scope: per-hex GRU WITHOUT graph messages (adjacency built, unused). Tests "
               "temporal learnability on the H3 grid, not H3-GNN. Hex vs area PAI are not "
               "directly comparable.", "",
               "| hex-level next-day | PAI@5% | hit@5% | MAE |", "|---|---:|---:|---:|"]
    for name in ("gru_ensemble", "ewm30"):
        r = hex_m[name]
        section.append(f"| {name} | {r.get('pai@5%')} | {r.get('hit@5%')} | {r.get('mae'):.3f} |")
    c = hex_m["gru_vs_ewm30"]
    section += ["", f"GRU vs EWM-30: ΔPAI@5% {c['delta']:+.3f} "
                     f"(CI {c['ci95'][0]:+.3f}..{c['ci95'][1]:+.3f}); current conclusion: the "
                     f"per-hex GRU {'beats' if c['delta'] > 0 else 'does not beat'} EWM-30 on "
                     "this grid",
                "", f"Broadcast control, coverage-matched ({b['kept_share_of_test_events']:.1%} "
                    "of test events, same mapping both sides):", ""]
    for name in ("hex_summed_scaled", "area_ewm30"):
        r = b[name]
        section.append(f"- {name}: PAI@5% {r.get('pai@5%')}, MAE {r.get('mae'):.3f}")
    d = b.get("hex_scaled_vs_area_ewm30")
    if d:
        section.append(f"- hex(scaled) vs area EWM-30: ΔPAI@5% {d['delta']:+.3f} "
                        f"(CI {d['ci95'][0]:+.3f}..{d['ci95'][1]:+.3f})")
    for name in ("lgb_matched", "gnn"):
        comp = b.get(f"hex_scaled_vs_{name}")
        if comp:
            section.append(f"- hex(scaled) vs area {name}: ΔPAI@5% {comp['delta']:+.3f} "
                           f"(CI {comp['ci95'][0]:+.3f}..{comp['ci95'][1]:+.3f})")
    section += ["", "Conclusions about the added value of coordinate detail require this "
                "coverage-matched universe only; earlier full-target numbers are retained "
                "under `broadcast.full_targets_incomparable` for continuity."]
    section.append(SECTION_END)

    final = out / "reports" / "hetero_graph" / "report.md"
    final.parent.mkdir(parents=True, exist_ok=True)
    body = final.read_text() if final.exists() else ""
    pattern = re.compile(re.escape(SECTION_BEGIN) + r".*?" + re.escape(SECTION_END),
                        flags=re.DOTALL)
    block = "\n".join(section) + "\n"
    if pattern.search(body):
        body = pattern.sub(block, body)
    else:
        body = body.rstrip("\n") + "\n\n" + block
    final.write_text(body)
    log.info("geo section appended to %s", final)


def report_stage(out: Path, args) -> None:
    metrics = json.loads((out / "results" / "geo_h3" / "metrics.json").read_text())
    geo = load_geo(out)
    seeds = [int(k.removeprefix("gru_seed")) for k in metrics["hex"] if k.startswith("gru_seed")]
    write_report(out, geo, metrics, argparse.Namespace(**{**vars(args), "seeds": seeds}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/chicago")
    p.add_argument("--stage", choices=["build", "model", "report", "all"], default="all")
    p.add_argument("--h3-res", type=int, default=9)
    p.add_argument("--min-train-events", type=int, default=GEO_MIN_TRAIN_EVENTS)
    p.add_argument("--window", type=int, default=28, choices=[7, 28, 56])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-days", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--hidden", type=int, default=32)
    args = p.parse_args()
    if args.h3_res < 0 or args.min_train_events < 1:
        p.error("invalid thresholds")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = Path(args.out).resolve()
    if args.stage in ("build", "all"):
        build(out, args.h3_res, args.min_train_events)
    if args.stage in ("model", "all"):
        model_stage(out, args)
    if args.stage == "report":
        report_stage(out, args)


if __name__ == "__main__":
    main()
