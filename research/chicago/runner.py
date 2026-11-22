"""Experiment runner for Chicago research models (§6.2/§6.3).

Each run is an immutable directory results/chicago_research/<experiment_id>/<run_id>/
with a frozen config, provenance manifest, per-seed checkpoints (best + last,
resumable), a per-epoch training log, raw per-seed and ensemble predictions on
validation/test, territorial metrics, paired comparisons against the EWM-30
baseline and a short report. Re-running never deletes other runs.

Graph models (stage B) receive fixed supports from the research dataset:
row-normalized adjacency / POI similarity / train-only OD, plus a Gaussian
distance kernel and Chebyshev Laplacian where the architecture requires it.
Support names and flags come from config `model_kwargs` (predeclared
ablations §6.3). No day-t inputs; no future labels anywhere (Gate A tests).
Primary estimand: mean raw predictions across seeds. Split: 2023/2024/2025.
Resume restores model weights and epoch counters; the optimizer restarts.
"""
from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

from .common import (calendar_matrix, evaluate, load_dataset, now, paired_delta,
                     run_id as new_run_id, write_json)
from .datasets.windows import CRIME_COL, WindowData, ewm_past
from .models import EWM30Baseline, SeqGRU, TemporalTCN
from .models.crimeforecaster import CrimeForecaster
from .models.dcrnn import DCRNN
from .models.deepcrime import DeepCrimeCrimeOnly
from .models.gwnet import GraphWaveNet
from .models.graphs import ChebConv, LearnedDirectedGraph, gaussian_distance_graph, \
    permute_adjacency, row_normalize
from .models.hetero_temporal import HeteroTemporal, train_profile
from .models.hafusion import MODES as HAFUSION_MODES, frozen_embedding
from .models.stage_d import MODES as REGION_MODES, WIDTH as REGION_WIDTH, frozen_context
from .models.mtgnn import MTGNN
from .models.stage_c import HAGEN, MultiCatGRU, StaticBaseline
from .models.stage_c2 import STHSL, MiST
from .models.stgcn import STGCN
from .models.stshn import STSHN, edge_index_from, norm_edges, psi_from_poi

log = logging.getLogger("research.runner")

PROTOCOLS = {
    "full": lambda: [],
    # Same predeclared random holdout as chicago_graph.protocols(), seed 42, 16 areas.
    "spatial_holdout": lambda: sorted(np.random.default_rng(42).choice(77, 16, replace=False).tolist()),
}
MODEL_BUILDERS = {"gru": SeqGRU, "tcn": TemporalTCN, "dcrnn": DCRNN, "gwnet": GraphWaveNet,
                  "stgcn": STGCN, "mtgnn": MTGNN, "crimeforecaster": CrimeForecaster,
                  "mc_gru": MultiCatGRU, "hagen": HAGEN, "static": StaticBaseline,
                  "stshn": STSHN, "sthsl": STHSL, "mist": MiST,
                  "hetero_temporal": HeteroTemporal, "deepcrime_crime_only": DeepCrimeCrimeOnly,
                  "hafusion_mp": SeqGRU, **dict.fromkeys(REGION_MODES, SeqGRU)}
GRAPH_MODELS = {"dcrnn", "gwnet", "stgcn", "mtgnn", "crimeforecaster", "hagen", "stshn",
                "sthsl", "mist", "hetero_temporal"}
MULTI_CHANNEL = {"mc_gru", "hagen", "static", "stshn", "sthsl", "mist", "hetero_temporal",
                 "deepcrime_crime_only"}
ALLOWED_KWARGS = {"supports", "adaptive", "learn_graph", "mix_depth", "topk", "stgcn_graph",
                  "cf_graph", "max_diffusion", "channels", "use_adaptive", "homophily_weight",
                  "n_categories", "category_head", "cross", "n_hyper", "d", "heads",
                   "n_spatial", "n_temporal", "psi_frozen", "ssl_weight", "use_attention",
                    "category_coupling", "fusion_mode", "representation_mode"}
SUPPORT_NAMES = ("adj", "adj_rev", "poi_sim", "od_rs", "od_rs_rev", "od_tx", "od_tx_rev",
                 "identity", "distance", "permuted_adj")


def default_config(**overrides) -> dict:
    cfg = {"model": "gru", "dataset_version": None, "window": 28, "protocol": "full",
           "seeds": [0, 1, 2], "epochs": 100, "patience": 15, "batch_days": 32,
           "lr": 3e-3, "weight_decay": 1e-3, "hidden": 32, "grad_clip": 5.0,
           "experiment_id": None, "model_kwargs": {}, "target": "total"}
    cfg.update(overrides)
    return cfg


def homophily_similarity(y_categories: np.ndarray, train_labels) -> torch.Tensor:
    """Cosine similarity of area TRAIN channel profiles (train labels only)."""
    train_idx = [i for i, s in enumerate(train_labels) if s == "train"]
    prof = y_categories[train_idx].sum(axis=0).astype(np.float64)      # [A, C]
    norms = np.linalg.norm(prof, axis=1, keepdims=True)
    sim = (prof @ prof.T) / np.maximum(norms @ norms.T, 1e-9)
    np.fill_diagonal(sim, 0)
    return torch.tensor(sim, dtype=torch.float32)


def area_centroids(out: Path) -> np.ndarray:
    """Centroids of the 77 area polygons, in the fixed index order (bronze boundaries)."""
    import json as _json

    from shapely import make_valid
    from shapely.geometry import shape

    gj = _json.loads((out / "bronze" / "boundaries" / "community_areas.json").read_text())
    per_area = {}
    for feat in gj["features"]:
        p = feat["properties"]
        area = int(float(p.get("area_num_1") or p.get("area_numbe") or p.get("area_num")))
        per_area[area] = make_valid(shape(feat["geometry"])).centroid
    if sorted(per_area) != list(range(1, 78)):
        raise ValueError("expected areas 1..77 in boundaries")
    return np.array([[per_area[a].y, per_area[a].x] for a in range(1, 78)])


def build_graphs(ds: dict, out: Path, cfg: dict) -> dict:
    """Fixed graph supports for stage-B models, from the pinned research dataset."""
    adj_raw = ds["adj"].astype(np.float64)              # symmetric shared-boundary adjacency
    od = np.load(out / "research" / cfg["dataset_version"] / "graph_od_train.npz")
    od_rs = np.asarray(od["flow"][0], np.float64)       # train-only rideshare OD
    od_tx = np.asarray(od["flow"][1], np.float64)        # train-only taxi OD (zero in 2023)
    registry = {
        "adj": row_normalize(adj_raw),
        "adj_rev": row_normalize(adj_raw.T),
        "poi_sim": row_normalize(np.asarray(ds["poi_sim"], np.float64)),
        "od_rs": row_normalize(np.log1p(od_rs)),
        "od_rs_rev": row_normalize(np.log1p(od_rs).T),
        "od_tx": row_normalize(np.log1p(od_tx)),
        "od_tx_rev": row_normalize(np.log1p(od_tx).T),
        "identity": torch.eye(77),
        "distance": gaussian_distance_graph(area_centroids(out)),
        "permuted_adj": row_normalize(permute_adjacency(adj_raw)),
    }
    for name, t in registry.items():
        registry[name] = t.float()
    kwargs = cfg.get("model_kwargs") or {}

    def resolve(names):
        if isinstance(names, str):
            names = [names]
        unknown = [n for n in names if n not in registry]
        if unknown:
            raise ValueError(f"unknown graph supports: {unknown}; known: {SUPPORT_NAMES}")
        return torch.stack([registry[n] for n in names]) if names else None

    graphs = {}
    model = cfg["model"]
    if model in GRAPH_MODELS:
        if model == "stgcn":
            choice = kwargs.get("stgcn_graph", "adj")
            base = {"adj": adj_raw, "identity": np.eye(77),
                    "permuted": permute_adjacency(adj_raw)}[choice]
            graphs["laplacian"] = ChebConv.scaled_laplacian(base)
            graphs["supports"] = resolve(["identity"])  # uniform interface, unused by STGCN
        else:
            if model == "crimeforecaster":
                names = [kwargs.get("cf_graph", "adj")]
            else:
                names = kwargs.get("supports", ["adj"])
            graphs["supports"] = resolve(names)
        if model == "hagen" and kwargs.get("use_adaptive", True):
            graphs["homophily_sim"] = homophily_similarity(
                ds["Y"], ds["days"]["split"].to_list())
        if model in ("stshn", "mist"):
            ei = edge_index_from(torch.as_tensor(adj_raw, dtype=torch.float32))
            graphs["edge_index"], graphs["edge_weight"] = norm_edges(ei, len(adj_raw))
        if model == "hetero_temporal":
            graphs["supports"] = resolve(["adj"])
            graphs["profile"] = train_profile(
                torch.as_tensor(ds["Y"], dtype=torch.float32),
                ds["days"]["split"].to_list())
    return graphs


def _save_preds(path: Path, days: pl.DataFrame, areas: pl.DataFrame, day_indices, y, pred):
    keys = (days.filter(pl.col("day_index").is_in(day_indices.tolist()))
            .join(areas.select("area_index", "area_id"), how="cross")
            .sort("day_index", "area_index"))
    keys.with_columns(pl.Series("y", y.reshape(-1)),
                      pl.Series("pred", pred.reshape(-1))).write_parquet(path)


def _batch_tensors(wd, day_indices, device):
    batch = wd.batch(day_indices)
    return (torch.from_numpy(batch["dyn"]).to(device),
            torch.from_numpy(batch["static"]).to(device),
            torch.from_numpy(batch["cal"]).to(device))


def _build_model(cfg, wd, graphs, device):
    kwargs = dict(cfg.get("model_kwargs") or {})
    unknown = set(kwargs) - ALLOWED_KWARGS
    if unknown:
        raise ValueError(f"unknown model_kwargs: {sorted(unknown)}; allowed: {sorted(ALLOWED_KWARGS)}")
    for key in ("supports", "cf_graph"):
        names = kwargs.get(key, ["adj"] if key == "supports" else "adj")
        bad = [n for n in ([names] if isinstance(names, str) else names) if n not in SUPPORT_NAMES]
        if bad:
            raise ValueError(f"unknown graph supports: {bad}; known: {SUPPORT_NAMES}")
    common = dict(n_dynamic=wd.n_dynamic, n_static=wd.n_static, n_cal=wd.n_cal, hidden=cfg["hidden"])
    model_name = cfg["model"]
    if model_name in ("gru", "hafusion_mp") or model_name in REGION_MODES:
        return SeqGRU(**common).to(device)
    if model_name == "tcn":
        return TemporalTCN(**common).to(device)
    supports = graphs.get("supports")
    n_supports = supports.shape[0] if supports is not None else 0
    if model_name == "dcrnn":
        return DCRNN(**common, n_supports=n_supports,
                    max_diffusion=kwargs.get("max_diffusion", 2)).to(device)
    if model_name == "gwnet":
        return GraphWaveNet(**common, adaptive=kwargs.get("adaptive", True),
                            n_supports=n_supports,
                            n_areas=wd.static.shape[0]).to(device)
    if model_name == "stgcn":
        return STGCN(**common).to(device)
    if model_name == "mtgnn":
        return MTGNN(**common, learn_graph=kwargs.get("learn_graph", True),
                    n_supports=n_supports, mix_depth=kwargs.get("mix_depth", 3),
                    topk=kwargs.get("topk", 8), n_areas=wd.static.shape[0]).to(device)
    if model_name == "crimeforecaster":
        return CrimeForecaster(**common, max_diffusion=kwargs.get("max_diffusion", 2)).to(device)
    n_cat = wd.n_categories
    if model_name == "mc_gru":
        return MultiCatGRU(**common, n_categories=n_cat).to(device)
    if model_name == "static":
        return StaticBaseline(**common, n_categories=n_cat).to(device)
    if model_name == "hagen":
        return HAGEN(**common, n_categories=n_cat,
                    use_adaptive=kwargs.get("use_adaptive", True),
                    homophily_weight=kwargs.get("homophily_weight", 0.1),
                    category_head=kwargs.get("category_head", True),
                    n_supports=n_supports, n_areas=wd.static.shape[0]).to(device)
    if model_name == "stshn":
        n_hyper = kwargs.get("n_hyper", 128)
        psi_init = (psi_from_poi(torch.from_numpy(wd.static), n_hyper)
                    if n_hyper else None)
        return STSHN(n_dynamic=wd.n_dynamic, n_static=wd.n_static, n_cal=wd.n_cal,
                     hidden=cfg["hidden"], n_categories=n_cat,
                     d=kwargs.get("d", 16), heads=kwargs.get("heads", 4),
                     n_spatial=kwargs.get("n_spatial", 2),
                     n_temporal=kwargs.get("n_temporal", 7), n_hyper=n_hyper,
                     cross=kwargs.get("cross", True), psi_init=psi_init,
                     psi_frozen=kwargs.get("psi_frozen", False),
                     n_areas=wd.static.shape[0]).to(device)
    if model_name == "sthsl":
        n_hyper = kwargs.get("n_hyper", 64)
        psi_init = (psi_from_poi(torch.from_numpy(wd.static), n_hyper)
                    if n_hyper else None)
        return STHSL(n_dynamic=wd.n_dynamic, n_static=wd.n_static, n_cal=wd.n_cal,
                    hidden=cfg["hidden"], n_categories=n_cat, n_hyper=n_hyper,
                    ssl_weight=kwargs.get("ssl_weight", 0.1), psi_init=psi_init,
                    n_areas=wd.static.shape[0]).to(device)
    if model_name == "mist":
        return MiST(n_dynamic=wd.n_dynamic, n_static=wd.n_static, n_cal=wd.n_cal,
                    hidden=cfg["hidden"], n_categories=n_cat,
                    use_attention=kwargs.get("use_attention", True)).to(device)
    if model_name == "deepcrime_crime_only":
        return DeepCrimeCrimeOnly(**common, n_categories=n_cat,
                                  use_attention=kwargs.get("use_attention", True),
                                  category_coupling=kwargs.get("category_coupling", True)).to(device)
    if model_name == "hetero_temporal":
        return HeteroTemporal(n_dynamic=wd.n_dynamic, n_static=wd.n_static,
                              n_cal=wd.n_cal, hidden=cfg["hidden"],
                              n_categories=n_cat).to(device)
    raise ValueError(f"unknown model {model_name}")


def _forward(model, dyn, stat, cal, graphs, cat_win=None):
    if cat_win is not None:
        return model(dyn, stat, cal, graphs=graphs, cat_win=cat_win)
    return model(dyn, stat, cal, graphs=graphs)


def _train_one(cfg, wd, seed, device, run_dir: Path, resume_ckpt: Path | None, graphs):
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed)
    model = _build_model(cfg, wd, graphs, device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    multi = getattr(model, "multi_channel", False)
    hom_w = getattr(model, "homophily_weight", 0) or 0
    train_days = wd.target_days("train")
    val_days = wd.target_days("validation")
    y_val = wd.targets(val_days)
    seen = torch.from_numpy(wd.seen).to(device)
    seen_np = wd.seen
    best, best_epoch, best_state = -np.inf, -1, None
    start_epoch = 0
    if resume_ckpt is not None:
        saved = torch.load(resume_ckpt, weights_only=False)
        model.load_state_dict(saved["state_dict"])
        start_epoch = saved["epoch"] + 1
        best, best_epoch = saved["best_val_pai5"], saved["best_epoch"]
        if saved.get("best_state"):
            best_state = {k: v.clone() for k, v in saved["best_state"].items()}
        log.info("seed %d: resuming after epoch %d (best %d, val PAI %.3f)",
                 seed, saved["epoch"], best_epoch, best)
    rows, stopped = [], start_epoch >= cfg["epochs"]

    def val_pass():
        model.eval()
        parts = []
        with torch.no_grad():
            for lo in range(0, len(val_days), cfg["batch_days"]):
                vidx = val_days[lo:lo + cfg["batch_days"]]
                dyn, stat, cal = _batch_tensors(wd, vidx, device)
                kw = {"cat_win": torch.from_numpy(wd.batch_cat(vidx)).to(device)} \
                    if getattr(model, "needs_cat_window", False) else {}
                parts.append(_forward(model, dyn, stat, cal, graphs, **kw).cpu().numpy())
        p = np.concatenate(parts)
        return p.sum(-1) if multi else p   # multi-channel: rank on summed counts

    for epoch in range(start_epoch, cfg["epochs"]):
        model.train()
        order = np_rng.permutation(train_days)
        losses = []
        for lo in range(0, len(order), cfg["batch_days"]):
            idx = order[lo:lo + cfg["batch_days"]]
            dyn, stat, cal = _batch_tensors(wd, idx, device)
            kw = {"cat_win": torch.from_numpy(wd.batch_cat(idx)).to(device)} \
                if getattr(model, "needs_cat_window", False) else {}
            if multi:
                target = torch.from_numpy(wd.targets_cat(idx).astype(np.float32)).to(device)
            else:
                target = torch.from_numpy(wd.targets(idx).astype(np.float32)).to(device)
            pred = _forward(model, dyn, stat, cal, graphs, **kw)
            loss = torch.nn.functional.poisson_nll_loss(pred[:, seen], target[:, seen],
                                                       log_input=False)
            if hom_w > 0 and hasattr(model, "homophily_loss"):
                loss = loss + hom_w * model.homophily_loss(graphs)
            if "cat_win" in kw and hasattr(model, "ssl_loss") and \
                    getattr(model, "ssl_weight", 0) > 0:
                loss = loss + model.ssl_weight * model.ssl_loss(
                    cat_win=kw["cat_win"], static=stat, cal=cal)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            losses.append(loss.item())
        p_val = val_pass()
        val_metrics = evaluate(p_val[:, seen_np], y_val[:, seen_np], wd.area_km2[seen_np])
        val_pai = val_metrics.get("pai@5%", float("-inf"))
        rows.append({"seed": seed, "epoch": epoch, "train_loss": float(np.mean(losses)),
                     "val_pai5": val_pai, "val_mae": val_metrics["mae"]})
        if val_pai > best:
            best, best_epoch = val_pai, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        torch.save({"state_dict": model.state_dict(),
                    "best_state": best_state, "epoch": epoch,
                    "best_val_pai5": best, "best_epoch": best_epoch, "seed": seed},
                   run_dir / "checkpoints" / f"last_seed{seed}.pt")
        if stopped or (epoch - best_epoch >= cfg["patience"]):
            stopped = True
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, rows, {"best_val_pai5": best, "best_epoch": best_epoch,
                        "stopped_early": stopped, "n_params": model.n_params}


def train_run(cfg: dict, out: Path, resume_dir: Path | None = None) -> Path:
    for key in ("model", "dataset_version", "experiment_id"):
        if not cfg.get(key):
            raise ValueError(f"config requires {key}")
    if cfg["model"] not in MODEL_BUILDERS:
        raise ValueError(f"unknown model {cfg['model']}")
    if cfg["protocol"] not in PROTOCOLS:
        raise ValueError(f"unknown protocol {cfg['protocol']}")
    if cfg["window"] not in (7, 28, 56):
        raise ValueError("window must be one of 7, 28, 56")
    if set(cfg.get("model_kwargs") or {}) - ALLOWED_KWARGS:
        raise ValueError(f"model_kwargs not in {sorted(ALLOWED_KWARGS)}")
    if cfg["model"] == "deepcrime_crime_only" and cfg.get("target") != "categories":
        raise ValueError("deepcrime_crime_only requires --target categories")
    hafusion = cfg["model"] == "hafusion_mp"
    family = cfg["model"]
    region_context = family in REGION_MODES
    if region_context:
        options = cfg.get("model_kwargs") or {}
        mode = options.get("representation_mode", REGION_MODES[family][0])
        if options.keys() - {"representation_mode"} or mode not in REGION_MODES[family]:
            raise ValueError(f"{family} accepts only representation_mode in {REGION_MODES[family]}")
        if cfg["protocol"] != "full" or cfg.get("target") != "total" or cfg["window"] != 28:
            raise ValueError("Stage D context requires full protocol, total counts and L28")
    if hafusion:
        options = cfg.get("model_kwargs") or {}
        if (options.keys() - {"fusion_mode"}
                or options.get("fusion_mode", "attention") not in HAFUSION_MODES):
            raise ValueError(f"hafusion_mp accepts only fusion_mode in {HAFUSION_MODES}")
        if cfg["protocol"] != "full" or cfg.get("target") != "total":
            raise ValueError("hafusion_mp supports full protocol and total counts only")
    rid = resume_dir.name if resume_dir else new_run_id()
    run_dir = out / "results" / "chicago_research" / cfg["experiment_id"] / rid
    if resume_dir:
        if not (run_dir / "config.json").exists():
            raise ValueError(f"cannot resume: no config in {run_dir}")
        saved = json.loads((run_dir / "config.json").read_text())
        if {k: v for k, v in saved.items() if k != "epochs"} != \
           {k: v for k, v in cfg.items() if k != "epochs"}:
            raise ValueError("resume config differs from the original run (except epochs)")
    else:
        if run_dir.exists():
            raise ValueError(f"run exists: {run_dir}; use --resume or a new experiment-id")
        run_dir.mkdir(parents=True)
        (run_dir / "checkpoints").mkdir()
        write_json(run_dir / "config.json", cfg)

    t0 = time.time()
    ds = load_dataset(out, cfg["dataset_version"])
    hidden = PROTOCOLS[cfg["protocol"]]()
    graphs = {} if hafusion or region_context else build_graphs(ds, out, cfg)
    multi = cfg.get("target") == "categories"
    if multi and cfg["model"] not in MULTI_CHANNEL:
        raise ValueError("target=categories requires a multi-channel model "
                          f"({sorted(MULTI_CHANNEL)})")
    cal = calendar_matrix(ds["days"]["day"].to_list())
    wd = WindowData(ds["X"], ds["ride_observed"], ds["static"], cal,
                    ds["Y"].sum(axis=2), ds["days"]["split"].to_list(),
                    window=cfg["window"], hidden_areas=hidden, area_km2=ds["area_km2"],
                    y_categories=ds["Y"] if multi else None)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(2)
    graphs = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in graphs.items()}
    if hafusion:
        mode = (cfg.get("model_kwargs") or {}).get("fusion_mode", "attention")
        artifact = run_dir / "hafusion_pretrain.pt"
        if resume_dir and not artifact.exists() and any((run_dir / "checkpoints").glob("*.pt")):
            raise ValueError("cannot resume HAFusion downstream training without its frozen embedding")
        log.info("HAFusion %s: preparing frozen train-period embedding on %s", mode, device)
        embedding = frozen_embedding(ds, mode, device, artifact)
    context_artifact = None
    if region_context:
        if family == "region_context_control":
            embedding = np.zeros((len(wd.static), REGION_WIDTH), dtype=np.float32)
        else:
            context_artifact = run_dir / "region_pretrain.pt"
            if resume_dir and not context_artifact.exists() and any((run_dir / "checkpoints").glob("*.pt")):
                raise ValueError("cannot resume downstream training without its frozen Stage D context")
            log.info("Stage D %s/%s: preparing frozen train-region context on %s", family, mode, device)
            embedding = frozen_context(ds, family, mode, device, context_artifact)
    if hafusion or region_context:
        area_col = ds["manifest"]["static_features"].index("area_km2")
        wd.static = np.column_stack((wd.static[:, area_col], embedding))
        # No raw mobility or POI bypasses the representation in any control.
        wd.dyn = wd.dyn[..., [CRIME_COL, wd.n_dynamic // 2 + CRIME_COL]]
        wd.n_dynamic, wd.n_static = wd.dyn.shape[-1], wd.static.shape[-1]

    val_days = wd.target_days("validation")
    test_days = wd.target_days("test")
    y_val, y_test = wd.targets(val_days), wd.targets(test_days)
    y_cat_test = wd.targets_cat(test_days) if multi else None
    domains = ({"all": np.arange(77)} if not hidden else
               {"seen": wd.seen, "hidden": np.array(hidden)})

    if multi:
        cat = ds["Y"].astype(np.float64).copy()
        cat[:, hidden] = np.nan  # hidden-area histories removed, as for the total series
        ewm_ch = np.stack([ewm_past(cat[..., c], 30) for c in range(cat.shape[-1])], -1)
        ewm_val = ewm_ch[val_days].sum(-1)
        ewm_test = ewm_ch[test_days].sum(-1)
    else:
        raw = ds["X"][..., CRIME_COL].astype(np.float64).copy()
    if not multi:
        raw[:, hidden] = np.nan
        ewm_val = EWM30Baseline().predict(raw, val_days)
        ewm_test = EWM30Baseline().predict(raw, test_days)

    def _pred_total(p):
        return p.sum(-1) if multi else p

    channels = (ds["crime_types"]["channel"].to_list() if multi else [])

    def _save_cat_preds(path, day_indices, y_cat, pred):
        keys = (ds["days"].filter(pl.col("day_index").is_in(day_indices.tolist()))
                .join(ds["areas"].select("area_index", "area_id"), how="cross")
                .sort("day_index", "area_index"))
        keys = keys.join(pl.DataFrame({"channel_id": range(pred.shape[-1]),
                                       "channel": channels}), how="cross")
        # (day, area) row-major, channel innermost: matches reshape of [T, A, C]
        keys.with_columns(pl.Series("y", y_cat.reshape(-1)),
                          pl.Series("pred", pred.reshape(-1))).write_parquet(path)

    seed_preds, seed_rows, seed_stats = {}, [], {}
    for seed in cfg["seeds"]:
        resume_ckpt = (run_dir / "checkpoints" / f"last_seed{seed}.pt"
                       if resume_dir and (run_dir / "checkpoints" / f"last_seed{seed}.pt").exists()
                       else None)
        model, rows, stats = _train_one(cfg, wd, seed, device, run_dir, resume_ckpt, graphs)
        seed_rows += rows
        seed_stats[seed] = stats
        p_val = model.predict_days(wd, val_days, graphs)
        p_test = model.predict_days(wd, test_days, graphs)
        seed_preds[seed] = (p_val, p_test)
        _save_preds(run_dir / f"pred_val_{cfg['model']}_seed{seed}.parquet",
                    ds["days"], ds["areas"], val_days, y_val, _pred_total(p_val))
        _save_preds(run_dir / f"pred_test_{cfg['model']}_seed{seed}.parquet",
                    ds["days"], ds["areas"], test_days, y_test, _pred_total(p_test))
        if multi:
            _save_cat_preds(run_dir / f"pred_test_cat_{cfg['model']}_seed{seed}.parquet",
                            test_days, y_cat_test, p_test)
        torch.save({"state_dict": model.state_dict(), "config": cfg, "seed": seed, **stats},
                   run_dir / "checkpoints" / f"best_seed{seed}.pt")
        log.info("seed %d: best epoch %d, val PAI@5%% %.3f", seed,
                 stats["best_epoch"] + 1, stats["best_val_pai5"])

    with open(run_dir / "training_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "epoch", "train_loss", "val_pai5", "val_mae"])
        writer.writeheader()
        writer.writerows(seed_rows)

    ens_val = np.mean([p for p, _ in seed_preds.values()], axis=0)
    ens_test = np.mean([p for _, p in seed_preds.values()], axis=0)
    tot_val, tot_test = _pred_total(ens_val), _pred_total(ens_test)
    _save_preds(run_dir / "predictions_val.parquet", ds["days"], ds["areas"], val_days, y_val, tot_val)
    _save_preds(run_dir / "predictions_test.parquet", ds["days"], ds["areas"], test_days, y_test, tot_test)
    if multi:
        _save_cat_preds(run_dir / "predictions_test_cat.parquet", test_days, y_cat_test, ens_test)

    metrics, comparisons = {}, []
    for domain, ids in domains.items():
        aa = ds["area_km2"][ids]
        key = f"{cfg['protocol']}/{domain}"
        metrics[key] = {"ensemble": evaluate(tot_test[:, ids], y_test[:, ids], aa),
                       "validation_ensemble": evaluate(tot_val[:, ids], y_val[:, ids], aa)}
        for seed, (_, p_test) in seed_preds.items():
            metrics[key][f"seed{seed}"] = evaluate(_pred_total(p_test)[:, ids], y_test[:, ids], aa)
        if domain != "hidden":
            metrics[key]["ewm30"] = evaluate(ewm_test[:, ids], y_test[:, ids], aa)
            d = paired_delta(tot_test[:, ids], ewm_test[:, ids], y_test[:, ids], aa)
            comparisons.append({"key": key, "comparison": "vs_ewm30",
                                "delta": d["delta"], "ci95": json.dumps(d["ci95"])})
            metrics[key]["ensemble_vs_ewm30"] = d
    if multi:
        seen_ids = wd.seen
        per_ch = {ch: float(np.abs(ens_test[:, seen_ids, c] - y_cat_test[:, seen_ids, c]).mean())
                  for c, ch in enumerate(channels)}
        metrics["channels"] = {
            "macro_mae": float(np.mean(list(per_ch.values()))),
            "per_channel_mae": per_ch,
            "ewm30_macro_mae": float(np.nanmean(
                np.abs(ewm_ch[test_days][:, seen_ids] - y_cat_test[:, seen_ids]))),
            "note": "per-channel MAE on seen areas; EWM reference per channel"}
    metrics["n_params"] = next(iter(seed_stats.values()))["n_params"]
    metrics["graphs"] = {
        k: (list(v.shape) if v is not None and getattr(v, "ndim", 0) > 1 else v)
        for k, v in graphs.items()}
    write_json(run_dir / "metrics.json", metrics)
    if comparisons:
        with open(run_dir / "paired_comparisons.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["key", "comparison", "delta", "ci95"])
            w.writeheader()
            w.writerows(comparisons)

    kw = cfg.get("model_kwargs") or {}
    lines = [f"# {cfg['experiment_id']} / {rid}", "",
             f"Model `{cfg['model']}` (window {cfg['window']}d, protocol {cfg['protocol']}, "
             f"kwargs {json.dumps(kw)}), dataset `{cfg['dataset_version']}`, "
             f"seeds {cfg['seeds']}, {metrics['n_params']} parameters.",
             "Primary estimand: mean raw predictions across seeds. Test 2025 is exploratory "
             "(previously examined by earlier experiments).", ""]
    for domain in domains:
        key = f"{cfg['protocol']}/{domain}"
        m = metrics[key]
        lines += [f"## {key}", "",
                  "| run | PAI@5% | hit@5% | PAI@1% | PAI@10% | MAE |", "|---|---:|---:|---:|---:|---:|"]
        for name in (["ensemble"] + [f"seed{s}" for s in cfg["seeds"]]
                     + (["ewm30"] if "ewm30" in m else [])):
            r = m[name]
            lines.append(f"| {name} | {r.get('pai@5%')} | {r.get('hit@5%')} | "
                         f"{r.get('pai@1%')} | {r.get('pai@10%')} | {r.get('mae'):.3f} |")
        if "ensemble_vs_ewm30" in m:
            c = m["ensemble_vs_ewm30"]
            lines += ["", f"ΔPAI@5% vs EWM-30: {c['delta']:+.3f} "
                          f"(95% CI {c['ci95'][0]:+.3f}..{c['ci95'][1]:+.3f}, day bootstrap 10k)"]
        lines.append("")
    lines += ["## Limits", "",
              "- Train 2023 has no taxi source; rideshare is the primary mobility check (§6.2).",
              "- OSM POI is a current snapshot (infrastructure look-ahead).",
              "- Graph supports are train-only fixed OD / boundary adjacency / POI similarity; "
              "rolling OD is a separate later adaptation.",
              "- Reference repos are read-only ports: DCRNN/MTGNN semantics verified against "
              "author code; one-step-ahead adaptation differs from the papers' decoders.",
              "- Crimes are retrospective publications; missing mobility disclosure is masked, not zero.",
              "- Spatial holdout removes hidden areas' crime history before normalization and "
              "metrics; transductive static features remain."]
    if cfg["model"] == "deepcrime_crime_only":
        lines += ["- DeepCrime Chicago adaptation: crime-only GRU hierarchy; no graph, 311, "
                  "or mobility inputs. POI projection replaces the original POI regularizer, "
                  "and the Poisson count objective replaces binary occurrence."]
    if hafusion:
        lines += ["- HAFusion MP: no land-use; POI is retrospective, and rideshare OD is train-only. "
                  "The fixed-budget encoder uses no crime labels; its frozen embedding is the only "
                  "POI/mobility input to the otherwise identical crime-history GRU."]
    if region_context:
        lines += ["- Stage D aggregate adaptation: identical crime-history GRU L28; no raw POI or OD. "
                  "Context (unless zeroed) is a fixed train-fit region summary, not a day-varying forecast input. "
                  "No validation/test mobility or crime labels are used for representation fitting."]
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")

    from .common import ROOT
    code = [ROOT / "research" / "chicago" / p for p in
            ("runner.py", "common.py", "datasets/windows.py", "datasets/build.py",
             "models/gru.py", "models/tcn.py", "models/ewm.py",
             "models/graphs.py", "models/dcrnn.py", "models/gwnet.py",
             "models/stgcn.py", "models/mtgnn.py", "models/crimeforecaster.py",
              "models/deepcrime.py", "models/hafusion.py", "models/stage_d.py", "models/common.py", "main.py")]
    from .common import digest
    write_json(run_dir / "manifest.json", {
        "run_id": rid, "created_utc": now(), "config": cfg,
        "dataset_version": cfg["dataset_version"], "dataset_manifest": ds["manifest"],
        "duration_s": round(time.time() - t0, 1), "torch_version": torch.__version__,
        "resume": bool(resume_dir), "device": str(device),
        "code_sha256": {p.name: digest(p) for p in code},
        **({"hafusion_pretrain_sha256": digest(artifact)} if hafusion else {}),
        **({"region_pretrain_sha256": digest(context_artifact)} if context_artifact else {}),
    })
    log.info("run complete: %s (%.0fs)", run_dir, time.time() - t0)
    return run_dir
