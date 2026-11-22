"""ST-SHN training: one variant × seed → checkpoint + raw/calibrated val & test predictions + metrics.

Plan §6 (optimisation), §7.1 (metrics), §7.3 (variant grid). Variants A0–A10 are named dicts of
overrides; a `_holdout` suffix switches to the hidden-history regime (§7.4: inputs of the held-out
cells are zeroed, no loss on them, metrics on those cells only).

Env overrides for smoke runs: STSHN_VARIANTS, STSHN_SEEDS, STSHN_EPOCHS, STSHN_DEVICE,
STSHN_MAX_TRAIN_DAYS.
"""
from __future__ import annotations

import copy
import json
import os
import signal
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import cfg, log
from ..evaluate import calibrate, hit_rate_pai, metrics
from ..tb import TB
from . import save_json, spath
from .dataset import TensorData, hidden_cells
from .model import STSHN, psi_from_poi

# plan §7.3; keys override the config defaults (stshn_*). `a0_authors` = block-verified faithful port of
# the authors' code (plan §12): hypergraph inside each spatial layer with residual, raw unnormalised Ψ,
# temporal layers REPLACE days 1..T-1, stack averages add_n/range, mean over time, per-category negative
# sampling (neg_rate=4), no pos_weight, dropout 0.
VARIANTS: dict[str, dict] = {
    "a0_authors": {"authors": True, "dropout": 0.0, "neg_rate": 4},
    "a0_paper": {},                                             # plan §5.5 sketch on H3 (§12 deviations apply)
    "a1_offset": {"offset": True},
    "a2_poi_node": {"offset": True, "poi_node": True},
    "a3_poi_sim": {"offset": True, "poi_sim": True},
    "a4_poi_hyper": {"offset": True, "poi_hyper": "init"},
    "a4_poi_hyper_frozen": {"offset": True, "poi_hyper": "frozen"},
    "a5_all_poi": {"offset": True, "poi_node": True, "poi_sim": True, "poi_hyper": "init"},
    "a6_no_hyper": {"offset": True, "n_hyper": 0},
    "a7_no_temporal": {"offset": True, "n_temporal": 0},
    "a8_no_cross": {"offset": True, "cross": False},
    "a9_single_channel": {"offset": True, "single_channel": True},
    "a10_lag1": {"offset": True, "lag": 1},
}


def resolve_device() -> torch.device:
    dev = os.environ.get("STSHN_DEVICE") or cfg()["stshn_device"]
    if dev != "auto":
        return torch.device(dev)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():                       # plan §6: probe MPS, fall back to CPU
        try:
            torch.zeros(2, device="mps") @ torch.zeros(2, 2, device="mps")
            return torch.device("mps")
        except Exception as e:                                  # noqa: BLE001
            log.info("stshn: MPS probe failed (%s), using CPU", e)
    return torch.device("cpu")


def build_model(data: TensorData, p: dict, seed: int) -> STSHN:
    c = cfg()
    torch.manual_seed(seed)
    psi_init = psi_from_poi(data.static, p.get("n_hyper", c["stshn_hyperedges"])) if p.get("poi_hyper") else None
    return STSHN(
        n_cat=data.C, n_regions=data.R, d=c["stshn_d"], heads=c["stshn_heads"],
        n_spatial=c["stshn_spatial_layers"], n_temporal=p.get("n_temporal", c["stshn_temporal_layers"]),
        n_hyper=p.get("n_hyper", c["stshn_hyperedges"]),
        n_static=data.n_static if p.get("poi_node") else 0, psi_init=psi_init,
        psi_frozen=p.get("poi_hyper") == "frozen", use_sim=bool(p.get("poi_sim")),
        use_offset=bool(p.get("offset")), cross=p.get("cross", True),
        dropout=p.get("dropout", c["stshn_dropout"]), authors=bool(p.get("authors")))


@torch.no_grad()
def predict(model: STSHN, data: TensorData, days: np.ndarray, hidden, dev, bs: int) -> np.ndarray:
    """Sigmoid scores [len(days), R, C+1]."""
    model.eval()
    out = np.empty((len(days), data.R, data.C + 1), np.float32)
    static = data.static.to(dev)
    ei, w = data.ei.to(dev), data.w.to(dev)
    ei_sim = data.ei_sim.to(dev) if model.sim is not None else None
    w_sim = data.w_sim.to(dev) if model.sim is not None else None
    for i in range(0, len(days), bs):
        dd = days[i:i + bs].tolist()
        x, _, off = data.batch(dd, hidden)
        logits = model(x.to(dev), ei, w, static=static, ei_sim=ei_sim, w_sim=w_sim, offset=off.to(dev))
        out[i:i + len(dd)] = torch.sigmoid(logits).float().cpu().numpy()
    return out


def f1_scores(p_val: np.ndarray, yb_val: np.ndarray, p_test: np.ndarray, yb_test: np.ndarray) -> dict:
    """Micro/Macro-F1 with the threshold(s) chosen on val (plan §7.1). p/y: [days, R, O]."""

    def f1(pred, y):
        tp = float((pred & (y > 0)).sum())
        pr = tp / max(float(pred.sum()), 1)
        rc = tp / max(float((y > 0).sum()), 1)
        return 2 * pr * rc / max(pr + rc, 1e-9)

    def best_th(p, y):
        ths = np.unique(np.quantile(p, np.linspace(0.05, 0.99, 39)))
        return float(ths[int(np.argmax([f1(p >= t, y) for t in ths]))])

    out = {"Micro-F1": f1(p_test >= best_th(p_val, yb_val), yb_test)}
    macro = [f1(p_test[:, :, o] >= best_th(p_val[:, :, o], yb_val[:, :, o]), yb_test[:, :, o])
             for o in range(p_val.shape[2])]
    out["Macro-F1"] = float(np.mean(macro))
    return out


class Preempted(Exception):
    """Raised when SIGTERM (spot eviction) arrives: the mid-run checkpoint is already flushed."""


def sampled_neg_loss(logits: torch.Tensor, y: torch.Tensor, neg_rate: int,
                     visible=None) -> torch.Tensor:
    """Authors' classification loss (HG_ST_labcode.sampleTrainBatch): labels are effectively
    {1, -1, 0}; per output, every positive plus neg_rate·|positives| randomly sampled negatives enter
    the BCE, the rest are ignored (their imbalance handling — ours uses pos_weight instead)."""
    losses = []
    for o in range(logits.shape[-1]):
        lo = F.binary_cross_entropy_with_logits(logits[..., o].reshape(-1), y[..., o].reshape(-1),
                                                reduction="none")
        pos = (y[..., o].reshape(-1) > 0.5)
        if visible is not None:
            vis = torch.from_numpy(np.asarray(visible).reshape(-1)).to(lo.device)
            lo, pos = lo[vis], pos[vis]
        mask = pos.clone()
        n_neg = min(int(neg_rate * int(pos.sum())), int((~pos).sum()))
        if n_neg:
            neg_idx = (~pos).nonzero(as_tuple=True)[0]
            mask[neg_idx[torch.randperm(len(neg_idx), device=lo.device)[:n_neg]]] = True
        if bool(mask.any()):
            losses.append(lo[mask].mean())
    return torch.stack(losses).mean() if losses else logits.sum() * 0.0


def train_one(variant: str, seed: int) -> dict:
    c = cfg()
    holdout = variant.endswith("_holdout")
    base = variant[: -len("_holdout")] if holdout else variant
    p = VARIANTS[base]
    data = TensorData(single_channel=bool(p.get("single_channel")), lag=p.get("lag"))
    hidden = hidden_cells() if holdout else None
    visible = slice(None) if hidden is None else ~hidden
    (va, vb), (ta, tb) = data.splits["val"], data.splits["test"]
    dev = resolve_device()

    model = build_model(data, p, seed).to(dev)
    n_par = sum(q.numel() for q in model.parameters())
    log.info("stshn %s seed %d: D=%d R=%d C=%d window=%d lag=%d, %d params, device %s%s",
             variant, seed, data.D, data.R, data.C, data.window, data.lag, n_par, dev,
             ", holdout" if holdout else "")

    pos_w = torch.tensor(data.pos_weights(c["stshn_pos_weight_cap"], None if hidden is None else ~hidden),
                         device=dev)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_w, reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=c["stshn_lr"], weight_decay=c["stshn_weight_decay"])
    epochs = int(os.environ.get("STSHN_EPOCHS", c["stshn_epochs"]))
    patience = c["stshn_patience"]
    train_days = np.arange(*data.splits["train"])
    if m := os.environ.get("STSHN_MAX_TRAIN_DAYS"):              # smoke runs only
        train_days = train_days[: int(m)]
    rng = np.random.default_rng(seed)
    static, ei, w = data.static.to(dev), data.ei.to(dev), data.w.to(dev)
    ei_sim = data.ei_sim.to(dev) if model.sim is not None else None
    w_sim = data.w_sim.to(dev) if model.sim is not None else None
    pred_bs = 8 if data.R <= 500 else (2 if data.R > 1500 else 4)
    tbw = TB(f"stshn_{variant}_{seed}")

    try:
        def val_pai() -> float:
            pv = predict(model, data, np.arange(va, vb), hidden, dev, pred_bs)[:, :, -1]
            yv = data.ycnt_any[va:vb]
            if hidden is not None:                                   # holdout runs: early-stop on hidden cells only
                pv, yv = pv[:, hidden], yv[:, hidden]
            return hit_rate_pai(pv, yv, 0.05)[1]

        # ---- mid-run checkpointing: resume + periodic save + SIGTERM flush (plan §13.2) ----
        # stshn_<variant>_<seed>_latest.pt holds the CURRENT weights + optimizer + loop position, so a
        # spot eviction / wedge loses at most stshn_ckpt_every_steps steps instead of the whole run.
        # It is removed on successful completion; the final stshn_<variant>_<seed>.pt keeps the BEST state.
        latest = spath(f"stshn_{variant}_{seed}_latest.pt")
        every = int(os.environ.get("STSHN_CKPT_EVERY", c.get("stshn_ckpt_every_steps", 2000)))
        step, pi, perm = 0, 0, None                      # global steps, position in the epoch permutation
        epoch0, bad, best, best_state = 0, 0, -1.0, None
        if latest.exists():
            ck = torch.load(latest, map_location=dev, weights_only=False)
            if ck.get("meta") == (variant, seed, data.window, data.lag):
                model.load_state_dict(ck["state_dict"])
                opt.load_state_dict(ck["opt"])
                epoch0, step, bad, best = ck["epoch"], ck["step"], ck["bad"], ck["best"]
                pi, perm, best_state = ck["pi"], ck["perm"], ck["best_state"]
                rng.bit_generator.state = ck["rng"]
                log.info("stshn %s seed %d: RESUME from epoch %d, step %d (best val PAI@5%% %.3f)",
                         variant, seed, epoch0, step, best)
            else:
                log.info("stshn %s seed %d: latest checkpoint is from another config, starting fresh",
                         variant, seed)

        preempt = {"flag": False}

        def on_sigterm(signum, frame):                    # spot eviction: flush and leave cleanly
            preempt["flag"] = True

        prev_handler = signal.signal(signal.SIGTERM, on_sigterm)

        def save_latest(epoch: int) -> None:
            torch.save({"state_dict": model.state_dict(), "opt": opt.state_dict(),
                        "epoch": epoch, "step": step, "pi": pi, "perm": perm,
                        "bad": bad, "best": best, "best_state": best_state,
                        "rng": rng.bit_generator.state,
                        "meta": (variant, seed, data.window, data.lag)}, latest)

        try:
            for epoch in range(epoch0, epochs):
                model.train()
                t0, losses, gnorms = time.perf_counter(), [], []
                if perm is None or pi >= len(perm):
                    perm, pi = rng.permutation(train_days), 0
                while pi < len(perm):
                    d = perm[pi]
                    pi += 1
                    step += 1
                    x, y, off = data.batch([int(d)], hidden)
                    logits = model(x.to(dev), ei, w, static=static, ei_sim=ei_sim, w_sim=w_sim, offset=off.to(dev))
                    if p.get("neg_rate"):
                        loss = sampled_neg_loss(logits, y.to(dev), p["neg_rate"],
                                                 None if hidden is None else visible)
                    else:
                        l = crit(logits, y.to(dev))                      # [B, R, C+1]
                        if hidden is not None:
                            l = l[:, visible]                            # no loss on hidden-history cells
                        loss = l.mean()
                    opt.zero_grad()
                    loss.backward()
                    gnorms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)))
                    opt.step()
                    losses.append(loss.item())
                    if step % every == 0:
                        save_latest(epoch)
                    if preempt["flag"]:
                        save_latest(epoch)
                        raise Preempted
                lr = opt.param_groups[0]["lr"]
                for g in opt.param_groups:                               # paper: lr decay 0.96 per epoch
                    g["lr"] *= c["stshn_lr_decay"]
                pai = val_pai()
                log.info("stshn %s seed %d: epoch %d  loss %.4f  val PAI@5%% %.3f  (%.0fs)",
                         variant, seed, epoch, float(np.mean(losses)), pai, time.perf_counter() - t0)
                tbw.scalar("loss/train", float(np.mean(losses)), epoch)
                tbw.scalar("val/pai5", pai, epoch)
                tbw.scalar("train/lr", lr, epoch)
                tbw.scalar("train/grad_norm_mean", float(np.mean(gnorms)), epoch)
                tbw.scalar("train/grad_norm_max", float(np.max(gnorms)), epoch)
                tbw.scalar("train/epoch_seconds", time.perf_counter() - t0, epoch)
                for pname, ptensor in model.named_parameters():         # plan §12: weight histograms
                    tbw.histogram(f"weights/{pname}", ptensor.detach().cpu(), epoch)
                tbw.flush()                                             # survive preemption (plan §12.1)
                if pai > best:
                    best, best_state, bad = pai, copy.deepcopy(model.state_dict()), 0
                else:
                    bad += 1
                    if bad >= patience:
                        break
                perm, pi = None, 0                       # fresh permutation for the next epoch
                save_latest(epoch + 1)                   # epoch-boundary checkpoint
                if preempt["flag"]:
                    raise Preempted
            if best_state is None:
                raise RuntimeError(f"no epoch completed for {variant} seed {seed}")
            model.load_state_dict(best_state)
        finally:
            signal.signal(signal.SIGTERM, prev_handler)   # restore the previous SIGTERM disposition

        ckpt = {"state_dict": best_state, "variant": variant, "base": base, "seed": seed,
                "params": p, "n_cat": data.C, "n_regions": data.R, "window": data.window, "lag": data.lag,
                "best_val_pai5": best}
        torch.save(ckpt, spath(f"stshn_{variant}_{seed}.pt"))

        pv_raw = predict(model, data, np.arange(va, vb), hidden, dev, pred_bs)
        pt_raw = predict(model, data, np.arange(ta, tb), hidden, dev, pred_bs)
        np.save(spath(f"pred_val_{variant}_{seed}.npy"), pv_raw)
        np.save(spath(f"pred_test_{variant}_{seed}.npy"), pt_raw)

        # isotonic calibration per output (plan §6); then metrics, on hidden cells only if holdout
        sel = slice(None) if hidden is None else hidden
        n_sel = data.R if hidden is None else int(hidden.sum())
        yv_bin, yt_bin = data.ybin[va:vb][:, sel], data.ybin[ta:tb][:, sel]
        yv_any, yt_any = data.ycnt_any[va:vb][:, sel], data.ycnt_any[ta:tb][:, sel]
        pv = np.empty((vb - va, n_sel, data.C + 1), np.float32)
        pt = np.empty((tb - ta, n_sel, data.C + 1), np.float32)
        for o in range(data.C + 1):
            yv = data.ycnt[va:vb][:, sel, o] if o < data.C else data.ycnt_any[va:vb][:, sel]
            pv[:, :, o] = calibrate(pv_raw[:, :, o][:, sel], yv, pv_raw[:, :, o][:, sel])
            pt[:, :, o] = calibrate(pv_raw[:, :, o][:, sel], yv, pt_raw[:, :, o][:, sel])
        np.save(spath(f"pred_val_{variant}_{seed}_cal.npy"), pv)
        np.save(spath(f"pred_test_{variant}_{seed}_cal.npy"), pt)

        res = metrics(pt[:, :, -1], yt_any)                          # "any" head: main table (plan §7.1)
        res.update(f1_scores(pv[:, :, :-1], yv_bin, pt[:, :, :-1], yt_bin))
        res["PAI5_by_channel"] = {
            f"ch{c}": hit_rate_pai(pt[:, :, c], data.ycnt[ta:tb][:, sel, c], 0.05)[1] for c in range(data.C)}
        res["best_val_pai5"] = best
        res["holdout"] = holdout
        tbw.scalar("val/best_pai5", best, 0)
        tbw.scalars("test", {k: v for k, v in res.items() if not isinstance(v, dict)}, 0)
        tbw.scalars("test/pai5_channel", res["PAI5_by_channel"], 0)
        tbw.pr_curve("test/pr_curve_any", yt_any > 0, pt[:, :, -1])  # "any" head, calibrated
        latest.unlink(missing_ok=True)                     # run complete: drop the mid-run checkpoint
        return res
    finally:
        tbw.close()


def run() -> None:
    variants = (os.environ.get("STSHN_VARIANTS", ",".join(cfg()["stshn_variants"])) or "").split(",")
    seeds = [int(s) for s in os.environ.get("STSHN_SEEDS", ",".join(map(str, cfg()["stshn_seeds"]))).split(",")]
    mfile = spath("metrics_stshn.json")
    all_results: dict = {}
    if mfile.exists():
        all_results = json.loads(mfile.read_text())
    for v in variants:
        for s in seeds:
            if str(s) in all_results.get(v.strip(), {}):          # finished run on disk (spot-preempt resume)
                log.info("stshn %s seed %d already done, skipping", v.strip(), s)
                continue
            try:
                res = train_one(v.strip(), s)
            except Preempted:
                log.info("stshn %s seed %d: SIGTERM — mid-run checkpoint flushed, exiting for clean resume "
                         "(rerun the stage; finished runs and this run's progress are kept)", v.strip(), s)
                raise SystemExit(0)
            except KeyboardInterrupt:
                raise
            except Exception as e:                               # noqa: BLE001 — one run must not kill the grid
                log.error("stshn %s seed %d failed: %s", v, s, e)
                continue
            all_results.setdefault(v.strip(), {})[str(s)] = res
            save_json(all_results, "metrics_stshn.json")
            log.info("stshn %s seed %d: PAI@5%% %.3f  PR-AUC %.3f", v.strip(), s,
                     res["PAI@5%"], res["PR-AUC"])
