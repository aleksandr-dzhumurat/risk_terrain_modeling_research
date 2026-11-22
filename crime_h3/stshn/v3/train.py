"""Phase 2 runner (docs/archive/reaseach_phase_2.md §4): the 10 mandatory configurations.

Two paths: deterministic kernel blends (v3_p1/v3_p2) and a unified neural trainer
(everything else), both writing the artifact set of spec §9.1 to results/phase2/runs/.
Folds: primary `orig` for everything (3 seeds neural / single deterministic run);
robustness folds (rolling/geo) run with seed 0 (screening) — documented DEVIATION rule.
Ablations: the spec §5 mandatory lists, executed as trained variants for the neural
models and inference-only where the spec marks controls.

Primary contrasts (frozen BEFORE test, §7.1): full = vs EWM-30; cold = vs v2_c4_gated
AND v2_c0_static on the same 511 hidden cells. Everything else exploratory.
"""
from __future__ import annotations

import copy
import json
import os
import signal
import time

import numpy as np
import polars as pl
import torch
import torch.nn as nn

from ...common import cfg, date, log, path
from ...evaluate import hit_rate_pai, metrics, paired_pai_diff
from .. import spath
from ..dataset import hidden_cells
from ..model import edge_index_from, norm_edges
from ..v2.models import (AdaptiveGCN, CausalTCN, FlatResidual, GCN, OffsetScale, STSHNResidual,
                         UrbanBranch, V2Net, zeros_last)
from ..v2.train import count_ewm30
from . import run_dir, save_json, RES
from .features import V3Features, TAUS, SIGMAS
from .splits import ROLLING, GEO, geo_folds, rolling_splits, PRIMARY

FAMILIES = {
    "v3_p1": dict(kind="kernel", network=False),
    "v3_p2": dict(kind="kernel", network=True),
    "v3_p3": dict(kind="neural", arch="p3"),
    "v3_u1": dict(kind="neural", arch="u1"),
    "v3_u2": dict(kind="neural", arch="u2"),
    "v3_u3": dict(kind="neural", arch="u3"),
    "v3_u4": dict(kind="neural", arch="u4"),
    "v3_h1": dict(kind="neural", arch="h1"),
    "v3_g1": dict(kind="neural", arch="g1"),
    "v3_g2": dict(kind="neural", arch="g2"),
}
ABLATIONS = {  # spec §5 mandatory lists (trained = separate runs; ctrl = inference controls)
    "v3_p1": {"trained": [], "ctrl": ["no_excitation", "temporal_only", "spatial_only",
                                      "shuffled_event_dates"]},
    "v3_p2": {"trained": [], "ctrl": ["no_excitation", "network_vs_euclid", "temporal_only"]},
    "v3_p3": {"trained": ["no_ssrs", "only_ssrs", "shuffled_ssrs"], "ctrl": []},
    "v3_u1": {"trained": ["ssrs_off", "hard_gate"], "ctrl": []},
    "v3_u2": {"trained": ["morphology_only", "poi_off"], "ctrl": []},
    "v3_u3": {"trained": ["concat_no_contrastive"], "ctrl": []},
    "v3_u4": {"trained": ["adjacency_only", "function_only", "contrastive_off"], "ctrl": []},
    "v3_h1": {"trained": ["no_hypergraph", "no_ssl"], "ctrl": []},
    "v3_g1": {"trained": ["homophily_off", "feature_similarity_shuffled", "self_loops_only"],
              "ctrl": []},
    "v3_g2": {"trained": ["gcn_equal_weights", "random_neighbors", "heads_1"], "ctrl": []},
}


class Preempted(Exception):
    pass


def resolve_device() -> torch.device:
    dev = os.environ.get("STSHN_DEVICE") or cfg().get("stshn_device", "cpu")
    if dev != "auto":
        return torch.device(dev)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        try:
            torch.zeros(2, device="mps") @ torch.zeros(2, 2, device="mps")
            return torch.device("mps")
        except Exception:                                   # noqa: BLE001
            pass
    return torch.device("cpu")


def _baseline_refs(data: V3Features) -> dict:
    """Primary-contrast references: EWM-30 (full), v2_c4_gated / v2_c0_static (hidden)."""
    ta, tb = data.splits["test"]
    refs = {"ewm_30": count_ewm30(data)[ta:tb]}
    from ..v2 import boosting  # noqa: F401
    c4 = []
    for s in (0, 1, 2):
        f = RES.parent / "stshn_v2" / "experiments" / "v2_c4_gated" / f"seed_{s}" / \
            "predictions_test.parquet"
        if f.exists():
            df = pl.read_parquet(f)
            c4.append(df["p_pred"].to_numpy().reshape(tb - ta, data.R))
    if c4:
        refs["v2_c4_gated"] = np.mean(c4, 0)[:, data.hidden]
    g = spath("pred_test_gbm_static_hidden.npy")
    if g.exists():
        refs["v2_c0_static"] = np.load(g)
    return refs


# ---------------- deterministic kernel blends: v3_p1 / v3_p2 ----------------

def run_kernel(exp_id: str, fold: str = PRIMARY) -> dict:
    import scipy.sparse as sp
    data = V3Features()
    spec = FAMILIES[exp_id]
    tr, va, te = _fold_slices(data, fold)
    out = run_dir(exp_id, fold, "deterministic")
    base = torch.from_numpy(data.logit_ewm.astype(np.float32))

    def zscore(x, tr_a, tr_b):
        mu, sd = x[tr_a:tr_b].mean(), x[tr_a:tr_b].std() + 1e-6
        return (x - mu) / sd

    # val-selected (τ, σ, α): grid per spec §5.1 search space
    best = None
    for tau in TAUS:
        for sigma in SIGMAS:
            nr = data.nr_network(tau, sigma) if spec["network"] else data.nr_euclid(tau, sigma)
            nrz = zscore(nr[:, :, 0], *tr)
            for alpha in (0.0, 0.1, 0.3, 1.0):
                sc = base[va[0]:va[1]] + alpha * torch.from_numpy(nrz[va[0]:va[1]])
                pai = hit_rate_pai(sc.numpy(), data.ycnt_any[va[0]:va[1]], 0.05)[1]
                if best is None or pai > best[0]:
                    best = (pai, tau, sigma, alpha)
    _, tau, sigma, alpha = best
    nr = data.nr_network(tau, sigma) if spec["network"] else data.nr_euclid(tau, sigma)
    nrz = zscore(nr[:, :, 0], *tr)
    score = base + alpha * torch.from_numpy(nrz)
    p = torch.sigmoid(score).numpy()

    res = {"deterministic": True, "params": {"tau": tau, "sigma_km": sigma, "alpha": alpha,
                                             "val_pai5": best[0]},
           "wall_seconds": 0.0, "fold": fold}
    yv, yt = data.ycnt_any[va[0]:va[1]], data.ycnt_any[te[0]:te[1]]
    res["val"] = metrics(p[va[0]:va[1]], yv)
    res["test"] = metrics(p[te[0]:te[1]], yt)
    refs = _baseline_refs(data)
    d = paired_pai_diff(p[te[0]:te[1]], refs["ewm_30"][te[0] - 265:], yt, 0.05) \
        if fold == PRIMARY else None
    if d is not None:
        res["paired_vs_ewm30"] = d
    save_json(res, out / "metrics.json")
    save_json({"experiment": exp_id, "fold": fold, "deterministic": True, "spec": spec,
               "chosen": res["params"]}, out / "run_manifest.json")
    _export_preds(data, p[te[0]:te[1]], te, exp_id, fold, "deterministic")
    # spec §5.1/§5.2 inference controls
    ctrls = {}
    if alpha > 0:
        sc0 = base[te[0]:te[1]].numpy()
        ctrls["no_excitation"] = hit_rate_pai(sc0, yt, 0.05)[1]
        temp_only = zscore(np.abs(nr[te[0]:te[1], :, 0]), *te) * alpha + base[te[0]:te[1]].numpy()
        ctrls["temporal_only_zscored"] = hit_rate_pai(temp_only, yt, 0.05)[1]
        ev = _shuffled_dates_events(data, tau, sigma, spec["network"])
        ctrls["shuffled_event_dates"] = hit_rate_pai(
            base[te[0]:te[1]].numpy() + alpha * zscore(ev[te[0]:te[1]], *te), yt, 0.05)[1]
    if spec["network"]:
        nre = data.nr_euclid(tau, sigma)[:, :, 0]
        ctrls["euclid_variant_pai"] = hit_rate_pai(
            (base + alpha * torch.from_numpy(zscore(nre, *tr)))[te[0]:te[1]].numpy(), yt, 0.05)[1]
        ctrls["network_variant_pai"] = hit_rate_pai(score[te[0]:te[1]].numpy(), yt, 0.05)[1]
    res["controls"] = ctrls
    save_json(res, out / "metrics.json")
    log.info("v3 %s %s: tau=%.0f sigma=%.2f alpha=%.2f  test PAI@5%% %.3f  Δ vs EWM %s",
             exp_id, fold, tau, sigma, alpha, res["test"]["PAI@5%"],
             round(d["diff"], 3) if d else "n/a")
    return res


def _shuffled_dates_events(data, tau, sigma, network):
    """Shuffled-dates negative control (spec §7.4): deterministic day permutation of the
    event table, then the same NR kernel — tests that the temporal signal is real."""
    ev = pl.read_parquet(path("crimes_clean.parquet"))
    ev = ev.filter(~pl.col("categoria").is_in(cfg()["stshn_exclude_categories"]))
    perm = {d: (d * 7919 + 13) % 300 for d in range(0, 302)}   # fixed derangement-ish shuffle
    from ..categories import CHANNELS, channel
    idx = {c: i for i, c in enumerate(pl.read_parquet(path("cells.parquet"))["cell"].to_list())}
    ev = ev.with_columns(
        day=((pl.col("date") - date("data_start")).dt.total_days().cast(pl.Int32)
             ).map_elements(lambda d: perm.get(d, d), return_dtype=pl.Int32),
        cx=(pl.col("longitud") + 77.05) * 0.978 * 111.32,
        cy=(pl.col("latitud") + 12.05) * 111.32,
        chan=pl.col("modalidad_hecho").map_elements(channel, return_dtype=pl.String)
        .replace_strict({ch: i for i, ch in enumerate(CHANNELS)},
                        default=len(CHANNELS) - 1, return_dtype=pl.Int32))
    ev = ev.filter(pl.col("day").is_not_null() & pl.col("cell").is_in(idx))
    ev = ev.with_columns(cell_idx=pl.col("cell").replace_strict(idx, return_dtype=pl.Int64))

    from . import kernels as K
    days = ev["day"].to_numpy()
    coords = np.stack([ev["cx"].to_numpy(), ev["cy"].to_numpy()], 1)
    src = ev["cell_idx"].to_numpy()
    pts, _ = K.cell_grid()
    nr = np.zeros((data.D, data.R), np.float32)
    if network:
        Dm = K.road_cell_distances()
        for d in range(data.D):
            past = (days < d) & (days >= d - 90)
            if not past.any():
                continue
            tw = np.exp(-(d - days[past]) / tau).astype(np.float32)
            for s, w in zip(src[past], tw):
                dist = Dm[s]
                ok = np.isfinite(dist) & (dist < sigma * 3)
                nr[d, ok] += w * np.exp(-dist[ok] / sigma)
    else:
        from scipy.spatial import cKDTree
        tree = cKDTree(pts)
        for d in range(data.D):
            past = (days < d) & (days >= d - 90)
            if not past.any():
                continue
            tw = np.exp(-(d - days[past]) / tau).astype(np.float32)
            for e, w in zip(coords[past], tw):
                nb = tree.query_ball_point(e, sigma * 3)
                if not nb:
                    continue
                dist = np.linalg.norm(pts[nb] - e, axis=1)
                nr[d, nb] += w * np.exp(-dist / sigma)
    nr[:, data.hidden] = 0.0
    return nr


def _fold_slices(data, fold: str):
    if fold == PRIMARY:
        s = data.splits
        return (s["train"][0], s["train"][1]), (s["val"][0], s["val"][1]), (s["test"][0], s["test"][1])
    rs = rolling_splits()
    if fold in rs:
        f = rs[fold]
        return tuple(f["train"]), tuple(f["val"]), tuple(f["test"])
    return (data.splits["train"][0], data.splits["train"][1]), \
        (data.splits["val"][0], data.splits["val"][1]), (data.splits["test"][0], data.splits["test"][1])


def _export_preds(data, p, te, exp_id, fold, seed, extra=None):
    """p: ALREADY day-sliced predictions [n_days, R]."""
    cells = pl.read_parquet(path("cells.parquet"))["cell"].to_list()
    p = np.asarray(p)
    n = p.shape[0]
    rows = {"day": np.repeat(np.arange(te[0], te[1]), data.R),
            "h3_cell": np.tile(np.array(cells, dtype=object), n),
            "p_pred": p.reshape(-1).astype(np.float32),
            "y_true_count": data.ycnt_any[te[0]:te[1]].reshape(-1).astype(np.int32),
            "y_true_any": data.yany[te[0]:te[1]].reshape(-1).astype(np.int8),
            "is_hidden_history": np.tile(data.hidden, n),
            "seed": seed, "model_id": exp_id, "fold": fold}
    if extra:
        rows.update(extra)
    pl.DataFrame(rows).write_parquet(run_dir(exp_id, fold, str(seed)) / "predictions_test.parquet")


# ---------------- unified neural trainer ----------------

NEURAL_IDS = [k for k, v in FAMILIES.items() if v["kind"] == "neural"]


ABL_FLAGS: dict[tuple[str, str], dict] = {
    # trained ablations (spec §5); flags consumed by _build / train_neural
    ("v3_p3", "no_ssrs"): {"flat": "no_ssrs"}, ("v3_p3", "only_ssrs"): {"flat": "only_ssrs"},
    ("v3_p3", "shuffled_ssrs"): {"flat": "shuffled_ssrs"},
    ("v3_u1", "ssrs_off"): {"urban": "static_only"}, ("v3_u1", "hard_gate"): {"gate": "hard"},
    ("v3_u2", "morphology_only"): {"urban": "cnn_only"}, ("v3_u2", "poi_off"): {"urban": "cnn_nonpoi"},
    ("v3_u3", "concat_no_contrastive"): {"ssl": "random_init"},
    ("v3_u4", "adjacency_only"): {"rgscl": "adj"}, ("v3_u4", "function_only"): {"rgscl": "fun"},
    ("v3_u4", "contrastive_off"): {"ssl": "random_init"},
    ("v3_h1", "no_hypergraph"): {"h1": "no_emb"}, ("v3_h1", "no_ssl"): {"ssl": "random_init"},
    ("v3_g1", "homophily_off"): {"homophily": False},
    ("v3_g1", "feature_similarity_shuffled"): {"sim": "shuffled"},
    ("v3_g1", "self_loops_only"): {"g1": "loops"},
    ("v3_g2", "gcn_equal_weights"): {"g2": "gcn"}, ("v3_g2", "random_neighbors"): {"g2": "rand"},
    ("v3_g2", "heads_1"): {"g2": "h1"},
}


def _build(exp_id: str, data: V3Features, seed: int, dev, arch: str, abl: str | None = None):
    flags = ABL_FLAGS.get((exp_id, abl or ""), {})
    """Assemble (parts, mode) — mode: 'residual' (full) or 'cold' (gated holdout)."""
    from . import ssl_v3
    from .models_v3 import FootprintCNN, GATLayer, homophily_loss, urban_similarity
    torch.manual_seed(seed)
    ei_h3, w_h3 = norm_edges(edge_index_from(data.A_adj), data.R, self_loops=True)
    parts: dict = {"arch": arch, "adjs": None, "homophily": None}

    flat_ext = data.flat_norm
    if arch == "p3":                                    # SSRS into the residual features
        ssrs = np.concatenate([data.ssrs_static(bw) for bw in (0.25, 0.5, 1.0, 2.0)], 1)
        if flags.get("flat") == "shuffled_ssrs":         # fixed permutation across cells
            rngp = np.random.default_rng(0)
            ssrs = ssrs[rngp.permutation(data.R)]
        if flags.get("flat") == "only_ssrs":
            flat_ext = np.broadcast_to(ssrs[None], (data.D, *ssrs.shape)).copy()
        elif flags.get("flat") != "no_ssrs":
            ssrs_b = np.broadcast_to(ssrs[None], (data.D, *ssrs.shape))
            flat_ext = np.concatenate([flat_ext, ssrs_b], 2)
        parts["enc"] = nn.Sequential(FlatResidual(flat_ext.shape[2]))
        parts["net"] = V2Net(gate="none")
        parts["mode"] = "residual"
    elif arch in ("u1", "u3", "u4"):
        if arch == "u1":
            ssrs = data.ssrs_static(0.5)
            if flags.get("urban") == "static_only":
                parts["net"] = V2Net(n_urban=data.n_static, gate="learned")
                parts["urban_cat"] = ("static",)
            elif flags.get("gate") == "hard":
                parts["net"] = V2Net(n_urban=data.n_static + ssrs.shape[1], gate="hard")
                parts["urban_cat"] = ("static", "ssrs")
            else:
                parts["net"] = V2Net(n_urban=data.n_static + ssrs.shape[1], gate="learned")
                parts["urban_cat"] = ("static", "ssrs")
        elif arch == "u3":
            encs = ssl_v3.cookie_pretrain(data, seed, dev) if flags.get("ssl") != "random_init" \
                else [nn.Sequential(nn.Linear(v.shape[1], 32), nn.ReLU(), nn.Linear(32, 32)).to(dev)
                      for v in ssl_v3._views(data)]
            for e in encs:
                for p in e.parameters():
                    p.requires_grad = False
            parts["ssl_encs"] = [e.to(dev).eval() for e in encs]
            parts["views_dev"] = [v.to(dev) for v in ssl_v3._views(data)]  # per-view inputs
            parts["net"] = V2Net(n_urban=96, gate="learned")
            parts["urban_cat"] = ("ssl3",)
        else:
            enc = ssl_v3.rgscl_pretrain(data, seed, dev,
                                        lam=0.0 if flags.get("rgscl") == "adj" else
                                        (10.0 if flags.get("rgscl") == "fun" else 0.5)) \
                if flags.get("ssl") != "random_init" \
                else nn.Sequential(nn.Linear(data.n_static, 32), nn.ReLU(), nn.Linear(32, 32)).to(dev)
            for p in enc.parameters():
                p.requires_grad = False
            parts["ssl_encs"] = [enc.to(dev).eval()]
            parts["net"] = V2Net(n_urban=32, gate="learned")
            parts["urban_cat"] = ("ssl1",)
        parts["mode"] = "cold"
    elif arch == "u2":
        parts["cnn"] = FootprintCNN()
        n_u = 32 + data.n_static
        if flags.get("urban") == "cnn_only":
            n_u, parts["urban_cat"] = 32, ("cnn_only",)
        elif flags.get("urban") == "cnn_nonpoi":
            n_u, parts["urban_cat"] = 32 + int((~np.array(
                [c.startswith("poi_") for c in data.static_cols])).sum()), ("cnn_nonpoi",)
        else:
            parts["urban_cat"] = ("cnn_static",)
        parts["net"] = V2Net(n_urban=n_u, gate="learned")
        parts["mode"] = "cold"
    elif arch == "h1":
        use_emb = flags.get("h1") != "no_emb"
        if use_emb:
            enc_pre = ssl_v3.sthsl_pretrain(data, seed, dev) \
                if flags.get("ssl") != "random_init" \
                else nn.Sequential(nn.Linear(data.n_static, 32), nn.ReLU(), nn.Linear(32, 32)).to(dev)
            for p in enc_pre.parameters():
                p.requires_grad = False
            parts["ssl_encs"] = [enc_pre.to(dev).eval()]
        # residual = zero-init head over [TCN embedding || pretrained urban embedding]
        parts["enc"] = nn.Sequential(CausalTCN(data.n_ch),
                                     nn.Linear(64 if use_emb else 32, 1))
        zeros_last(parts["enc"])
        parts["net"] = V2Net(gate="none")
        parts["mode"] = "residual"
    elif arch == "g1":
        if flags.get("g1") == "loops":
            loops = torch.arange(data.R).repeat(2, 1)
            parts["enc"] = nn.Sequential(CausalTCN(data.n_ch), GCN(32).bind(1), nn.Linear(32, 1))
            parts["adjs"] = [(loops, torch.ones(data.R))]
        else:
            parts["enc"] = nn.Sequential(CausalTCN(data.n_ch), AdaptiveGCN(32, data.R),
                                          nn.Linear(32, 1))
        zeros_last(parts["enc"])
        parts["homophily"] = True if flags.get("homophily", True) else False
        parts["sim_shuffle"] = flags.get("sim") == "shuffled"
        parts["net"] = V2Net(gate="none")
        parts["mode"] = "residual"
    elif arch == "g2":
        if flags.get("g2") == "gcn":
            parts["enc"] = nn.Sequential(CausalTCN(data.n_ch), GCN(32).bind(1), nn.Linear(32, 1))
        elif flags.get("g2") == "rand":
            ei_r = edge_index_from(data.A_adj)
            perm = torch.randperm(ei_r.shape[1])
            parts["enc"] = nn.Sequential(CausalTCN(data.n_ch), GATLayer(32, 2), GATLayer(32, 2),
                                         nn.Linear(32, 1))
            parts["adjs_r"] = [norm_edges(ei_r[:, perm], data.R, self_loops=True)]
        elif flags.get("g2") == "h1":
            parts["enc"] = nn.Sequential(CausalTCN(data.n_ch), GATLayer(32, 1), GATLayer(32, 1),
                                         nn.Linear(32, 1))
        else:
            parts["enc"] = nn.Sequential(CausalTCN(data.n_ch), GATLayer(32, 2), GATLayer(32, 2),
                                         nn.Linear(32, 1))
        zeros_last(parts["enc"])
        parts["adjs"] = [(ei_h3, w_h3)]
        parts["net"] = V2Net(gate="none")
        parts["mode"] = "residual"
    parts["flat_ext"] = flat_ext
    if parts.get("mode") == "residual":
        parts["logit"] = data.logit_ewm
    else:
        parts["logit"] = np.where(np.isnan(data.p_ewm_masked), np.nan,
                                 np.log(np.clip(data.p_ewm_masked, 1e-4, 1 - 1e-4)))
    return parts


def train_neural(exp_id: str, seed: int, fold: str = PRIMARY, arch_override: str | None = None,
                 tag: str | None = None, abl: str | None = None) -> dict:
    if fold.startswith("geo_"):                        # spatial robustness: the FOLD's hidden set
        from .splits import geo_folds
        data = V3Features(hidden=geo_folds()[fold])
    else:
        data = V3Features()
    spec = FAMILIES[exp_id]
    arch = arch_override or spec["arch"]
    dev = resolve_device()
    out = run_dir(exp_id, fold, tag or f"seed_{seed}")
    smoke = bool(os.environ.get("STSHN_V2_SMOKE"))
    epochs = 2 if smoke else int(os.environ.get("STSHN_V2_EPOCHS", 30))
    patience = 2 if smoke else 6
    tr, va, te = _fold_slices(data, fold)
    if smoke:
        tr = (tr[0], min(tr[0] + 6, tr[1])); va = (va[0], min(va[0] + 3, va[1]))
    hidden = data.hidden
    cold = FAMILIES[exp_id].get("arch", arch) in ("u1", "u2", "u3", "u4") if not arch_override \
        else arch in ("u1", "u2", "u3", "u4")

    torch.manual_seed(seed)
    parts = _build(exp_id, data, seed, dev, arch, abl)
    net = parts["net"]
    mods = [m for m in [parts.get("enc"), parts.get("cnn"), net] if m is not None]
    model = nn.ModuleList(mods).to(dev)
    n_par = sum(p.numel() for p in model.parameters())

    flat = torch.from_numpy(parts["flat_ext"].astype(np.float32))
    logit_t = torch.from_numpy(parts["logit"].astype(np.float32))
    had = np.where(hidden[None, :], 0, np.arange(data.D)[:, None]).astype(np.float32)
    avail = np.concatenate([data.flat[:, :, -2:-1], np.log1p(had)[..., None]], -1)
    avail_t = torch.from_numpy(avail.astype(np.float32))
    static_t = torch.from_numpy(data.static_norm).to(dev)
    ssrs_t = torch.from_numpy(data.ssrs_static(0.5)).to(dev)
    if parts.get("ssl_encs") and parts["arch"] == "h1":
        with torch.no_grad():
            emb = parts["ssl_encs"][0](static_t).detach()
        parts["ssl_emb"] = emb                                  # absent in the no_hypergraph ablation

    py = data.yany[tr[0]:tr[1]][:, ~hidden].mean() if cold else data.yany[tr[0]:tr[1]].mean()
    pos_w = torch.tensor(float(np.clip((1 - py) / max(py, 1e-9), 1, 20)), device=dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w, reduction="none")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)
    sim_urban = None
    if parts.get("homophily"):
        from .models_v3 import urban_similarity
        sim_urban = urban_similarity(static_t)
        if parts.get("sim_shuffle"):
            perm = torch.randperm(data.R)
            sim_urban = sim_urban[perm][:, perm]

    def batch_of(d: int) -> dict:
        return {"flat": flat[d:d + 1], "win": torch.from_numpy(data.window([d])),
                "logit": logit_t[d:d + 1], "avail": avail_t[d:d + 1],
                "y": torch.from_numpy(data.yany[d:d + 1].astype(np.float32))}

    def urban_input(b):
        kind = parts.get("urban_cat")
        if not kind:
            return static_t[None]
        if kind == ("static", "ssrs"):
            return torch.cat([static_t, ssrs_t], -1)[None]
        if kind == ("ssl3",):
            with torch.no_grad():
                zs = [e(v) for e, v in zip(parts["ssl_encs"], parts["views_dev"])]
            return torch.cat(zs, -1)[None]
        if kind == ("ssl1",):
            with torch.no_grad():
                return parts["ssl_encs"][0](static_t)[None]
        if kind in (("cnn_static",), ("cnn_only",), ("cnn_nonpoi",)):
            patches = torch.from_numpy(data.footprints())[:, None].to(dev)
            z = parts["cnn"](patches)
            if kind == ("cnn_only",):
                return z[None]
            if kind == ("cnn_nonpoi",):
                mask = ~np.array([c.startswith("poi_") for c in data.static_cols])
                cols = torch.from_numpy(np.where(mask)[0]).to(static_t.device)
                return torch.cat([z, static_t[:, cols]], -1)[None]
            return torch.cat([z, static_t], -1)[None]
        return static_t[None]

    def residual_out(b):
        enc = parts.get("enc")
        if enc is None:
            return None
        if parts["arch"] in ("p3", "u1", "u3", "u4") and isinstance(enc, nn.Sequential) and len(enc) == 1:
            return enc(b["flat"].to(dev))
        if parts["arch"] == "h1":
            h = enc[0](b["win"].to(dev))                      # [B, R, 32]
            if "ssl_emb" in parts and "ssl_encs" in parts:
                emb = parts["ssl_emb"].expand(h.shape[0], -1, -1)
                h = torch.cat([h, emb], -1)                   # [B, R, 64]
            return enc[1](h).squeeze(-1)
        if parts["arch"] in ("g1", "g2"):
            h = enc[0](b["win"].to(dev))                    # TCN -> [B, R, d]
            if parts["arch"] == "g1":
                if isinstance(enc[1], GCN):
                    adjs = [(ei.to(dev), w.to(dev)) for ei, w in parts.get("adjs") or []]
                    h = enc[1](h, adjs)
                else:
                    h = enc[1](h)                           # adaptive GCN
                return enc[2](h).squeeze(-1)
            adj = (parts.get("adjs_r") or parts["adjs"])[0]
            if isinstance(enc[1], GCN):                        # gcn_equal_weights ablation
                return enc[2](enc[1](h, [(ei.to(dev), w.to(dev)) for ei, w in [adj]])).squeeze(-1)
            ei_use = adj[0].to(dev)
            for lay in (enc[1], enc[2]):
                h = lay(h, ei_use)
            return enc[3](h).squeeze(-1)
        return enc(b["win"].to(dev)).squeeze(-1)

    def forward(b):
        r = residual_out(b)
        logits, aux = net(b["logit"].to(dev), b["avail"].to(dev), urban_input(b), enc_out=r)
        return logits, aux, (r if r is not None else None)

    @torch.no_grad()
    def predict(days):
        model.eval()
        ps, rs = [], []
        for d in days:
            logits, aux, r = forward(batch_of(int(d)))
            ps.append(torch.sigmoid(logits)[0].float().cpu().numpy())
            rs.append(torch.nan_to_num(r)[0].float().cpu().numpy() if r is not None
                      else np.zeros(data.R, np.float32))
        model.train()
        return np.stack(ps), np.stack(rs)

    def val_metric():
        pv, _ = predict(np.arange(va[0], va[1]))
        yv = data.ycnt_any[va[0]:va[1]]
        if cold:
            pv, yv = pv[:, hidden], yv[:, hidden]
        return hit_rate_pai(pv, yv, 0.05)[1]

    history, t0w = [], time.perf_counter()
    rng = np.random.default_rng(seed)
    best, best_state, bad = -1.0, None, 0
    for epoch in range(epochs):
        model.train()
        t0, losses = time.perf_counter(), []
        for d in rng.permutation(np.arange(tr[0], tr[1])):
            b = batch_of(int(d))
            logits, aux, r = forward(b)
            l = crit(logits, b["y"].to(dev))
            if cold:
                l = l[:, ~hidden]
            loss = l.mean()
            if r is not None and r.requires_grad:
                loss = loss + 1e-3 * (r ** 2).mean()
            if cold and aux.get("urban") is not None and net.gate_kind != "urban_only" \
                    and aux["urban"].requires_grad:
                lu = crit(aux["urban"], b["y"].to(dev))[:, ~hidden]
                loss = loss + lu.mean()
            if parts.get("homophily") and r is not None and r.requires_grad:
                # HAGEN: penalise attention to urban-dissimilar cells (TCN embedding level)
                h_enc = parts.get("enc")[0](b["win"].to(dev))
                loss = loss + 0.1 * _homophily(h_enc, sim_urban)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            losses.append(float(loss))
        vm = val_metric()
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_pai5": vm,
                        "seconds": time.perf_counter() - t0})
        log.info("v3 %s %s s%s: epoch %d loss %.4f val %.3f (%.0fs)", exp_id, fold, seed,
                 epoch, float(np.mean(losses)), vm, time.perf_counter() - t0)
        if vm > best:
            best, best_state, bad = vm, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
        if bad >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save({"model": model.state_dict(), "meta": (exp_id, fold, seed)},
               out / "checkpoint_best.pt")

    pv, _ = predict(np.arange(va[0], va[1]))
    pt, rt = predict(np.arange(te[0], te[1]))
    yv, yt = data.ycnt_any[va[0]:va[1]], data.ycnt_any[te[0]:te[1]]
    res = {"params": n_par, "wall_seconds": time.perf_counter() - t0w, "n_epochs": len(history),
           "fold": fold, "seed": seed, "best_val_pai5": best}
    res["val"] = metrics(pv, yv)
    res["test"] = metrics(pt, yt)
    if cold:
        res["test_hidden"] = metrics(pt[:, hidden], yt[:, hidden])
        res["test_seen"] = metrics(pt[:, ~hidden], yt[:, ~hidden])
    else:
        res["paired_vs_ewm30"] = paired_pai_diff(
            pt, count_ewm30(data)[te[0]:te[1]], yt, 0.05)
    _export_preds(data, pt, te, exp_id, fold, f"seed_{seed}" if not tag else tag)
    save_json(res, out / "metrics.json")
    (out / "train_history.jsonl").write_text("\n".join(json.dumps(h) for h in history))
    save_json({"experiment": exp_id, "fold": fold, "seed": seed, "arch": arch, "spec": spec,
               "params": n_par, "wall_seconds": res["wall_seconds"], "smoke": smoke,
               "tag": tag}, out / "run_manifest.json")
    return res


def _homophily(h, sim_urban):
    from .models_v3 import homophily_loss
    return homophily_loss(h, sim_urban)


def run() -> None:
    ids = [i for i in os.environ.get("STSHN_V3_EXPERIMENTS", ",".join(FAMILIES)).split(",") if i]
    seeds = [int(s) for s in os.environ.get("STSHN_V3_SEEDS", "0,1,2").split(",")]
    folds = [f for f in os.environ.get("STSHN_V3_FOLDS", PRIMARY).split(",") if f]
    for exp_id in ids:
        spec = FAMILIES[exp_id]
        for fold in folds:
            if spec["kind"] == "kernel":
                done = RES / "runs" / exp_id / fold / "deterministic" / "metrics.json"
                if done.exists() and not os.environ.get("STSHN_V3_FORCE"):
                    log.info("v3 %s %s already done", exp_id, fold)
                    continue
                run_kernel(exp_id, fold)
            else:
                run_seeds = [0] if fold != PRIMARY else seeds
                for s in run_seeds:
                    done = RES / "runs" / exp_id / fold / f"seed_{s}" / "metrics.json"
                    if done.exists() and not os.environ.get("STSHN_V3_FORCE"):
                        log.info("v3 %s %s seed %d already done", exp_id, fold, s)
                        continue
                    try:
                        r = train_neural(exp_id, s, fold)
                        log.info("v3 %s %s seed %d: test PAI@5%% %.3f", exp_id, fold, s,
                                 r["test"]["PAI@5%"])
                    except Exception as e:                  # noqa: BLE001
                        log.error("v3 %s %s seed %d failed: %s", exp_id, fold, s, e)


def run_ablations(ids: list[str]) -> None:
    """Trained ablations (spec §5 lists) — seed 0 on the primary fold, tagged abl_<name>."""
    for exp_id in ids:
        for abl_name in ABLATIONS.get(exp_id, {}).get("trained", []):
            out = run_dir(exp_id, PRIMARY, f"abl_{abl_name}") / "metrics.json"
            if out.exists() and not os.environ.get("STSHN_V3_FORCE"):
                continue
            try:
                r = train_neural(exp_id, 0, PRIMARY, tag=f"abl_{abl_name}", abl=abl_name)
                log.info("v3 %s ablation %s: test PAI@5%% %.3f", exp_id, abl_name,
                         r["test"]["PAI@5%"])
            except Exception as e:                               # noqa: BLE001
                log.error("v3 %s ablation %s failed: %s", exp_id, abl_name, e)


if __name__ == "__main__":
    from ...common import setup_logging
    setup_logging()
    run()
    if os.environ.get("STSHN_V3_ABLATIONS"):
        ids = [i for i in os.environ.get("STSHN_V3_EXPERIMENTS", ",".join(FAMILIES)).split(",") if i]
        run_ablations(ids)
