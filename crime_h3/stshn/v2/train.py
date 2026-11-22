"""ST-SHN v2 trainer + experiment registry (spec §6–§8).

19 mandatory IDs: r0–r5, c0–c5, g0–g3, b1–b3. Every run saves the artifact set of spec §8
to results/stshn_v2/experiments/<id>/seed_<s>/. Mid-run checkpointing follows stshn/train.py
(epoch-boundary `_latest.pt` + SIGTERM flush + resume).

Primary confirmatory comparisons (fixed BEFORE test evaluation, spec §6 phase C):
  P1: v2_r3_tcn vs count-EWM-30 (full test, paired day-block Δ PAI@5%);
  P2: v2_c4_gated vs v2_c0_static (hidden-history cells).
Everything else is exploratory (multiple-comparison caveat applies).

Env: STSHN_V2_EXPERIMENTS, STSHN_V2_SEEDS, STSHN_V2_SMOKE (tiny run, no test eval), STSHN_V2_FORCE.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import signal
import time

import numpy as np
import polars as pl
import torch
import torch.nn as nn

from ...common import cfg, log, path
from ...evaluate import hit_rate_pai, metrics, paired_pai_diff
from .. import spath
from ..dataset import hidden_cells
from ..model import edge_index_from, norm_edges
from . import exp_dir, save_json, RES
from .features import V2Features
from .models import (AdaptiveGCN, CausalTCN, FlatResidual, GCN, OffsetScale, STSHNResidual, V2Net,
                     zeros_last)

FAMILIES = {
    "v2_r0_ewm":               dict(family="r", kind="ewm"),
    "v2_r1_offset_only":       dict(family="r", kind="neural", enc="offset"),
    "v2_r2_mlp":               dict(family="r", kind="neural", enc="mlp"),
    "v2_r3_tcn":               dict(family="r", kind="neural", enc="tcn"),
    "v2_r4_stgcn":             dict(family="r", kind="neural", enc="tcn+gcn_h3"),
    "v2_r5_stshn":             dict(family="r", kind="neural", enc="stshn"),
    "v2_c0_static":            dict(family="c", kind="legacy_gbm_static"),
    "v2_c1_poi":               dict(family="c", kind="neural", enc=None, gate="urban_only", urban="poi"),
    "v2_c2_poi_urban":         dict(family="c", kind="neural", enc=None, gate="urban_only", urban="full"),
    "v2_c3_dual":              dict(family="c", kind="neural", enc="mlp", gate="hard", urban="full"),
    "v2_c4_gated":             dict(family="c", kind="neural", enc="mlp", gate="learned", urban="full"),
    "v2_c5_ssl":               dict(family="c", kind="neural", enc="mlp", gate="hard", urban="ssl"),
    "v2_g0_h3":                dict(family="g", kind="alias_of", alias="v2_r4_stgcn"),
    "v2_g1_road":              dict(family="g", kind="neural", enc="tcn+gcn_road"),
    "v2_g2_adaptive":          dict(family="g", kind="neural", enc="tcn+adaptive"),
    "v2_g3_multiview":         dict(family="g", kind="neural", enc="tcn+gcn_multi"),
    "v2_b1_lightgbm_temporal": dict(family="b", kind="boost", feats="temporal"),
    "v2_b2_lightgbm_spatial":  dict(family="b", kind="boost", feats="temporal+static", holdout=True),
    "v2_b3_lightgbm_residual": dict(family="b", kind="boost", feats="temporal+static", holdout=True,
                                    residual=True),
    # ---- trained ablations (spec §P1.3; single seed 0, separate runs — not inference tricks)
    "v2_abl_tcn_shuffle":     dict(family="r", kind="neural", enc="tcn", ablation="shuffle_time"),
    "v2_abl_stgcn_loops":     dict(family="r", kind="neural", enc="tcn+gcn_h3", ablation="gcn_loops"),
    "v2_abl_stgcn_rand":      dict(family="r", kind="neural", enc="tcn+gcn_h3", ablation="gcn_rand"),
    "v2_abl_stshn_nocross":   dict(family="r", kind="neural", enc="stshn", ablation="nocross"),
    "v2_abl_tcn_noprior":     dict(family="r", kind="neural", enc="tcn", ablation="noprior"),
}
ALL_IDS = list(FAMILIES)
ABLATION_IDS = [k for k, v in FAMILIES.items() if v.get("kind") == "neural" and "ablation" in v]


def _md5(p) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()[:12]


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
        except Exception:                                          # noqa: BLE001
            pass
    return torch.device("cpu")


class Preempted(Exception):
    """SIGTERM (spot eviction): the epoch-boundary checkpoint is already flushed."""


def count_ewm30(data: V2Features) -> np.ndarray:
    """Legacy count-based causal EWM-30 score [D, R] (the project's strongest simple baseline)."""
    a = np.float32(0.5 ** (1 / 30))
    out = np.zeros((data.D, data.R), np.float32)
    for d in range(1, data.D):
        out[d] = a * out[d - 1] + data.ycnt_any[d - 1]
    return out


# ---------------- model assembly ----------------

def build_parts(spec: dict, data: V2Features, seed: int) -> dict:
    torch.manual_seed(seed)
    R = data.R
    ei_h3, w_h3 = norm_edges(edge_index_from(data.A_adj), R, self_loops=True)
    ei_sim, w_sim = norm_edges(edge_index_from(data.A_sim), R, self_loops=False)

    def road():
        if data.A_road is None:
            return None
        a = (data.A_road + data.A_road.T).tocsr()
        return norm_edges(edge_index_from(a), R, self_loops=True)

    enc = spec.get("enc")
    ablation = spec.get("ablation")
    parts: dict = {"adjs": None}
    if enc == "offset":
        parts["enc"] = OffsetScale()
    elif enc == "mlp":
        parts["enc"] = nn.Sequential(FlatResidual(data.n_flat))
    elif enc == "tcn":
        parts["enc"] = nn.Sequential(CausalTCN(data.n_ch), nn.Linear(32, 1))
        zeros_last(parts["enc"])
    elif enc == "tcn+gcn_h3":
        parts["enc"] = nn.Sequential(CausalTCN(data.n_ch), GCN(32).bind(1), nn.Linear(32, 1))
        zeros_last(parts["enc"])
        if ablation == "gcn_loops":                       # self-loops-only graph (spec §P1.3.3)
            loops = torch.arange(R).repeat(2, 1)
            parts["adjs"] = [(loops, torch.ones(R))]
        elif ablation == "gcn_rand":                      # randomised neighbour identities
            ei = edge_index_from(data.A_adj)
            perm = torch.randperm(ei.shape[1])
            parts["adjs"] = [norm_edges(ei[:, perm], R, self_loops=True)]
        else:
            parts["adjs"] = [(ei_h3, w_h3)]
    elif enc == "tcn+gcn_road":
        r = road()
        parts["enc"] = nn.Sequential(CausalTCN(data.n_ch), GCN(32).bind(1), nn.Linear(32, 1))
        zeros_last(parts["enc"])
        parts["adjs"] = [r] if r is not None else [(ei_h3, w_h3)]     # documented fallback
    elif enc == "tcn+adaptive":
        parts["enc"] = nn.Sequential(CausalTCN(data.n_ch), AdaptiveGCN(32, R), nn.Linear(32, 1))
        zeros_last(parts["enc"])
    elif enc == "tcn+gcn_multi":
        r = road()
        parts["enc"] = nn.Sequential(CausalTCN(data.n_ch), GCN(32).bind(3 if r else 2), nn.Linear(32, 1))
        zeros_last(parts["enc"])
        parts["adjs"] = [(ei_h3, w_h3), (ei_sim, w_sim)] + ([r] if r is not None else [])
    elif enc == "stshn":
        parts["enc"] = STSHNResidual(n_cat=data.n_ch, n_regions=R, ei=ei_h3, w=w_h3,
                                     cross=spec.get("ablation") != "nocross")
    else:
        parts["enc"] = None
    if spec["family"] == "c":
        # urban view per spec §P2.2: c1 = POI-only features, c2+ = full static matrix.
        # The SSL branch splits the two views internally and needs the full matrix.
        n_view = data.view_poi.shape[1] if spec.get("urban") == "poi" else data.n_static
        parts["net"] = V2Net(n_urban=n_view, gate=spec.get("gate", "hard"))
    else:
        parts["net"] = V2Net(gate="none")
    return parts


def residual_out(parts: dict, batch: dict, dev) -> torch.Tensor | None:
    enc = parts.get("enc")
    if enc is None or isinstance(enc, OffsetScale):
        return None
    if isinstance(enc, STSHNResidual):
        return enc(batch["win"].to(dev))
    if isinstance(enc, nn.Sequential) and len(enc) == 1:              # mlp
        return enc(batch["flat"].to(dev))
    if isinstance(enc, nn.Sequential) and isinstance(enc[1], AdaptiveGCN):
        return enc[2](enc[1](enc[0](batch["win"].to(dev)))).squeeze(-1)
    if isinstance(enc, nn.Sequential) and parts.get("adjs"):          # tcn+gcn
        h = enc[0](batch["win"].to(dev))
        adjs = [(ei.to(h.device), w.to(h.device)) for ei, w in parts["adjs"]]
        return enc[2](enc[1](h, adjs)).squeeze(-1)
    if isinstance(enc, nn.Sequential):                               # tcn
        return enc(batch["win"].to(dev)).squeeze(-1)
    return None


# ---------------- unified neural trainer ----------------

def train_neural(exp_id: str, seed: int) -> dict:
    spec = FAMILIES[exp_id]
    data = V2Features()
    dev = resolve_device()
    smoke = bool(os.environ.get("STSHN_V2_SMOKE"))
    epochs = 2 if smoke else int(os.environ.get("STSHN_V2_EPOCHS", 30))
    patience = 2 if smoke else 6
    out = exp_dir(exp_id, seed)
    (tra, trb), (va, vb), (ta, tb) = data.splits["train"], data.splits["val"], data.splits["test"]
    if smoke:
        trb, vb, tb = min(tra + 8, trb), min(va + 4, vb), min(ta + 3, tb)
    holdout_family = spec["family"] == "c"
    hidden = data.hidden

    torch.manual_seed(seed)
    parts = build_parts(spec, data, seed)
    net = parts["net"]
    if spec.get("urban") == "ssl":                                   # c5: contrastive-pretrained urban branch
        from .ssl import pretrain_urban
        net.urban_branch = pretrain_urban(data, seed, dev)
        for p in net.urban_branch.enc1.parameters():                # frozen pretrained views only;
            p.requires_grad = False                                 # the zero-init head must train (aux BCE)
        for p in net.urban_branch.enc2.parameters():
            p.requires_grad = False
    mods = [m for m in [parts.get("enc"), net] if m is not None]
    model = nn.ModuleList(mods).to(dev)
    n_par = sum(p.numel() for p in model.parameters())

    flat = torch.from_numpy(data.flat_norm)
    # r/g/b families rank hidden cells with their own (unmasked) prior; the c-family MUST use
    # the masked prior (NaN on hidden) so the gate routes hidden cells to the urban branch —
    # passing the unmasked prior here would leak hidden history into "cold start" predictions.
    logit_src = data.logit_ewm if not holdout_family else np.where(
        np.isnan(data.p_ewm_masked), np.nan, np.log(np.clip(data.p_ewm_masked, 1e-4, 1 - 1e-4)))
    logit_ewm = torch.from_numpy(logit_src.astype(np.float32))        # [D, R]
    # urban view per family spec: POI-only for c1, full static otherwise (SSL splits internally)
    static_view = torch.from_numpy(
        data.view_poi if spec.get("urban") == "poi" else data.static_norm).to(dev)
    had = np.where(hidden[None, :], 0, np.arange(data.D)[:, None]).astype(np.float32)  # observed days
    avail = np.concatenate([data.flat[:, :, -2:-1], np.log1p(had)[..., None]], -1)     # [D, R, 2]
    avail_t = torch.from_numpy(avail)
    train_mask = slice(None) if not holdout_family else ~hidden
    py = data.yany[tra:trb][:, train_mask].mean()
    pos_w = torch.tensor(float(np.clip((1 - py) / max(py, 1e-9), 1, 20)), device=dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w, reduction="none")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-4)

    def batch_of(d: int) -> dict:
        win = torch.from_numpy(data.window([d]))
        if spec.get("ablation") == "shuffle_time" and model.training:   # spec §P1.3.2 (train only)
            win = win[:, torch.randperm(win.shape[1])]
        prior = logit_ewm[d:d + 1]
        if spec.get("ablation") == "noprior":                            # spec §P1.3.5
            prior = torch.zeros_like(prior)
        return {"flat": flat[d:d + 1], "win": win,
                "logit": prior, "avail": avail_t[d:d + 1],
                "y": torch.from_numpy(data.yany[d:d + 1].astype(np.float32))}

    def forward(batch: dict):
        if isinstance(parts.get("enc"), OffsetScale):                 # r1: scalar path
            return parts["enc"](torch.nan_to_num(batch["logit"].to(dev), nan=0.0)), None
        r = residual_out(parts, batch, dev)
        logits, aux = net(batch["logit"].to(dev), batch["avail"].to(dev), static_view[None],
                          enc_out=r)
        return logits, aux

    @torch.no_grad()
    def predict(days: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        was_training = model.training
        model.eval()
        ps, rs = [], []
        for d in days:
            logits, aux = forward(batch_of(int(d)))
            ps.append(torch.sigmoid(logits)[0].float().cpu().numpy())
            r = aux["residual"] if aux is not None and aux.get("residual") is not None else None
            rs.append(torch.nan_to_num(r)[0].float().cpu().numpy() if r is not None
                      else np.zeros(data.R, np.float32))
        if was_training:
            model.train()
        return np.stack(ps).astype(np.float32), np.stack(rs).astype(np.float32)

    def val_metric() -> float:
        pv, _ = predict(np.arange(va, vb))
        yv = data.ycnt_any[va:vb]
        if holdout_family:
            pv, yv = pv[:, hidden], yv[:, hidden]
        return hit_rate_pai(pv, yv, 0.05)[1]

    latest = out / "_latest.pt"
    epoch0, best, bad, best_state = 0, -1.0, 0, None
    if latest.exists() and not smoke:
        ck = torch.load(latest, map_location=dev, weights_only=False)
        if ck.get("meta") == (exp_id, seed):
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            epoch0, best, bad, best_state = ck["epoch"], ck["best"], ck["bad"], ck["best_state"]
            log.info("v2 %s seed %d: RESUME from epoch %d", exp_id, seed, epoch0)

    preempt = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: preempt.__setitem__("flag", True))
    history, t0w = [], time.perf_counter()
    rng = np.random.default_rng(seed)

    def save_latest(epoch: int):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch,
                    "best": best, "bad": bad, "best_state": best_state,
                    "meta": (exp_id, seed)}, latest)

    try:
        for epoch in range(epoch0, epochs):
            model.train()
            t0, losses, gnorms = time.perf_counter(), [], []
            for d in rng.permutation(np.arange(tra, trb)):
                b = batch_of(int(d))
                logits, aux = forward(b)
                l = crit(logits, b["y"].to(dev))                       # [B, R]
                if holdout_family:
                    l = l[:, ~hidden]                                  # hidden targets never train c-models
                loss = l.mean()
                if aux is not None and aux.get("residual") is not None and aux["residual"].requires_grad:
                    loss = loss + 1e-3 * (aux["residual"] ** 2).mean()  # spec §P1.1 residual penalty
                # spec §P2.1: p_urban is a static probability from urban features — trained here by
                # an auxiliary BCE on SEEN cells only (no hidden labels); for urban_only models the
                # main loss already trains the branch, for hard gates u would otherwise see no gradient.
                if holdout_family and aux is not None and aux.get("urban") is not None \
                        and net.gate_kind != "urban_only" and aux["urban"].requires_grad:
                    lu = crit(aux["urban"], b["y"].to(dev))[:, ~hidden]
                    loss = loss + lu.mean()
                opt.zero_grad()
                loss.backward()
                gnorms.append(float(torch.nn.utils.clip_grad_norm_(params, 1.0)))
                opt.step()
                losses.append(float(loss))
                if preempt["flag"]:
                    save_latest(epoch)
                    raise Preempted
            vm = val_metric()
            history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val_pai5": vm,
                            "lr": opt.param_groups[0]["lr"], "grad_norm": float(np.mean(gnorms)),
                            "seconds": time.perf_counter() - t0})
            log.info("v2 %s seed %d: epoch %d loss %.4f val PAI@5%% %.3f (%.0fs)", exp_id, seed,
                     epoch, float(np.mean(losses)), vm, time.perf_counter() - t0)
            if vm > best:
                best, best_state, bad = vm, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
            save_latest(epoch + 1)
            if bad >= patience:
                break
            if preempt["flag"]:
                raise Preempted
        if best_state is not None:
            model.load_state_dict(best_state)
    finally:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    torch.save({"model": model.state_dict(), "meta": (exp_id, seed)}, out / "checkpoint_best.pt")
    latest.unlink(missing_ok=True)

    # ---- predictions + metrics ----
    cells = pl.read_parquet(path("cells.parquet"))["cell"].to_list()
    days_val, days_test = np.arange(va, vb), np.arange(ta, tb)
    pv, rv = predict(days_val)
    res: dict = {"params": n_par, "wall_seconds": time.perf_counter() - t0w, "n_epochs": len(history)}
    tinf = time.perf_counter()
    pt, rt = predict(days_test)
    res["inference_ms_per_day"] = (time.perf_counter() - tinf) * 1000 / max(len(days_test), 1)

    def export(ps, rs, days, split: str):
        n = len(days)
        pl.DataFrame({
            "day": np.repeat(days, data.R),
            "h3_cell": np.tile(np.array(cells, dtype=object), n),
            "y_true_any": data.yany[days].reshape(-1).astype(np.int8),
            "y_true_count": data.ycnt_any[days].reshape(-1).astype(np.int32),
            "p_pred": ps.reshape(-1),
            "p_ewm": data.p_ewm_masked[days].reshape(-1),             # NaN on hidden cells (spec §8)
            "residual_logit": rs.reshape(-1),
            "is_hidden_history": np.tile(hidden, n),
            "history_available_days": had[days].reshape(-1).astype(np.int32),
            "seed": seed, "model_id": exp_id,
        }).write_parquet(out / f"predictions_{split}.parquet")

    export(pv, rv, days_val, "val")
    res["val"] = metrics(pv, data.ycnt_any[va:vb])
    if not smoke:
        export(pt, rt, days_test, "test")
        res["test"] = metrics(pt, data.ycnt_any[ta:tb])
        if holdout_family:
            res["test_hidden"] = metrics(pt[:, hidden], data.ycnt_any[ta:tb][:, hidden])
            res["test_seen"] = metrics(pt[:, ~hidden], data.ycnt_any[ta:tb][:, ~hidden])
        ewm = count_ewm30(data)
        res["ewm30_pai5_reference"] = hit_rate_pai(ewm[ta:tb], data.ycnt_any[ta:tb], 0.05)[1]
        if holdout_family:
            res["paired_vs_ewm30_hidden"] = paired_pai_diff(
                pt[:, hidden], ewm[ta:tb][:, hidden], data.ycnt_any[ta:tb][:, hidden], 0.05)
        else:
            res["paired_vs_ewm30"] = paired_pai_diff(pt, ewm[ta:tb], data.ycnt_any[ta:tb], 0.05)
    save_json(res, out / "metrics.json")
    (out / "train_history.jsonl").write_text("\n".join(json.dumps(h) for h in history))
    save_json({"experiment": exp_id, "seed": seed, "family": spec["family"], "spec": spec,
               "smoke": smoke, "params": n_par, "wall_seconds": res["wall_seconds"],
               "data_md5": _md5(spath("X_counts.npy")), "static_md5": _md5(path("static_features.parquet")),
               "config_stshn": {k: v for k, v in cfg().items() if k.startswith("stshn")},
               "device": str(dev), "code_version": "no-git-repo"}, out / "run_manifest.json")
    torch.save({"model": model.state_dict(), "meta": (exp_id, seed)}, out / "checkpoint_final.pt")
    return res


# ---------------- deterministic / alias / legacy entries ----------------

def run_ewm_reference() -> dict:
    """v2_r0_ewm: the causal binary-EWM-30 prior itself — the r-family identity target."""
    data = V2Features()
    out = exp_dir("v2_r0_ewm", 0)
    (va, vb), (ta, tb) = data.splits["val"], data.splits["test"]
    p = data.p_ewm                                              # NOTE: unmasked — hidden cells still ranked
    res = {"params": 0, "deterministic": True,
           "val": metrics(p[va:vb], data.ycnt_any[va:vb]),
           "test": metrics(p[ta:tb], data.ycnt_any[ta:tb])}
    ewm = count_ewm30(data)
    res["paired_binaryEWM_vs_countEWM30"] = paired_pai_diff(p[ta:tb], ewm[ta:tb], data.ycnt_any[ta:tb], 0.05)
    cells = pl.read_parquet(path("cells.parquet"))["cell"].to_list()
    pl.DataFrame({"day": np.repeat(np.arange(ta, tb), data.R),
                  "h3_cell": np.tile(np.array(cells, dtype=object), tb - ta),
                  "y_true_any": data.yany[ta:tb].reshape(-1).astype(np.int8),
                  "y_true_count": data.ycnt_any[ta:tb].reshape(-1).astype(np.int32),
                  "p_pred": p[ta:tb].reshape(-1).astype(np.float32),
                  "p_ewm": p[ta:tb].reshape(-1).astype(np.float32),
                  "residual_logit": np.zeros((tb - ta) * data.R, np.float32),
                  "is_hidden_history": np.tile(data.hidden, tb - ta),
                  "history_available_days": np.where(
                      np.tile(data.hidden, tb - ta), 0,
                      np.repeat(np.arange(ta, tb), data.R)).astype(np.int32),
                  "seed": 0, "model_id": "v2_r0_ewm"}).write_parquet(out / "predictions_test.parquet")
    save_json(res, out / "metrics.json")
    save_json({"experiment": "v2_r0_ewm", "seed": 0, "deterministic": True,
               "data_md5": _md5(spath("X_counts.npy"))}, out / "run_manifest.json")
    return res


def run_alias(exp_id: str) -> dict:
    """Shared-artifact IDs (g0 = r4): reuse the reference run's metrics, manifest notes the alias."""
    ref_id = FAMILIES[exp_id]["alias"]
    res = json.loads((RES / "experiments" / ref_id / "seed_0" / "metrics.json").read_text())
    out = exp_dir(exp_id, 0)
    save_json(res, out / "metrics.json")
    save_json({"experiment": exp_id, "seed": 0, "alias_of": ref_id,
               "data_md5": _md5(spath("X_counts.npy"))}, out / "run_manifest.json")
    return res


def run() -> None:
    ids = [i for i in os.environ.get("STSHN_V2_EXPERIMENTS", ",".join(ALL_IDS)).split(",") if i]
    seeds = [int(s) for s in os.environ.get("STSHN_V2_SEEDS", "0,1,2").split(",")]
    for exp_id in ids:
        spec = FAMILIES[exp_id]
        if spec["kind"] == "ewm":
            run_ewm_reference()
            log.info("v2 %s: deterministic EWM reference done", exp_id)
        elif spec["kind"] == "alias_of":
            run_alias(exp_id)
            log.info("v2 %s: alias of %s", exp_id, spec["alias"])
        elif spec["kind"] == "legacy_gbm_static":
            from .boosting import run_legacy_static
            run_legacy_static(exp_id)
        elif spec["kind"] == "boost":
            from .boosting import run_boost
            for s in seeds:
                run_boost(exp_id, s)
        else:
            run_seeds = [0] if "ablation" in spec else seeds    # ablations: single seed (spec §P1.3)
            for s in run_seeds:
                if (RES / "experiments" / exp_id / f"seed_{s}" / "metrics.json").exists() \
                        and not os.environ.get("STSHN_V2_FORCE"):
                    log.info("v2 %s seed %d already done, skipping", exp_id, s)
                    continue
                try:
                    r = train_neural(exp_id, s)
                    log.info("v2 %s seed %d: test PAI@5%% %.3f", exp_id, s,
                             r.get("test", {}).get("PAI@5%", float("nan")))
                except Preempted:
                    log.info("v2 %s seed %d: preemption — checkpoint saved, exiting", exp_id, s)
                    raise SystemExit(0)
                except Exception as e:                              # noqa: BLE001
                    log.error("v2 %s seed %d failed: %s", exp_id, s, e)


if __name__ == "__main__":
    from ...common import setup_logging
    setup_logging()
    run()
