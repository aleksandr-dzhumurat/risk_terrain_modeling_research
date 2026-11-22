"""Step 8.2: train the ST-GNN, early-stop on val PAI@5% (horizon 1), calibrate on val, evaluate on test.

Two test views:
  h1         every test slot predicted one slot ahead (same information as the GBM baselines)
  day_ahead  at each midnight, predict the 4 slots of the next day (the product use case)
"""
from __future__ import annotations

import copy
import os
import time

import numpy as np
import torch
import torch.nn as nn

from ..common import cfg, log, path, save_json, slots_per_day, split_ranges
from ..evaluate import calibrate, hit_rate_pai, metrics
from ..features import load_panel
from ..tb import TB
from .dataset import GraphData
from .model import STCrimeGNN


def device() -> torch.device:
    if os.environ.get("GNN_DEVICE"):
        return torch.device(os.environ["GNN_DEVICE"])
    if cfg().get("gnn_device"):
        return torch.device(cfg()["gnn_device"])
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(model, data: GraphData, ts: list[int], dev, bs: int) -> np.ndarray:
    """Sigmoid scores [len(ts), N, H]."""
    model.eval()
    out = []
    for i in range(0, len(ts), bs):
        x, ctx, _, st, ei, ew = data.batch(ts[i:i + bs])
        logit = model(x.to(dev), ctx.to(dev), ei.to(dev), ew.to(dev), st.to(dev))
        out.append(torch.sigmoid(logit).float().cpu().numpy().reshape(len(ts[i:i + bs]), data.N, -1))
    return np.concatenate(out)


def run() -> None:
    c = cfg()
    torch.manual_seed(c["seed"])
    rng = np.random.default_rng(c["seed"])
    spd, H = slots_per_day(), c["horizon_slots"]
    hist = c["history_days"] * spd
    sp_ = split_ranges()
    (tra, trb), (va, vb), (ta, tb) = sp_["train"], sp_["val"], sp_["test"]

    panel = load_panel()
    data = GraphData(panel, (tra, trb), hist, H)
    dev = device()
    model = STCrimeGNN(data.f_ctx, data.f_dyn, d=c["gnn_d"], horizon=H, n_slot_types=data.n_slot_types).to(dev)
    ei, ew = data.edge_index, data.edge_weight

    pos_rate = float(panel.ybin[tra:trb].mean())
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos_rate) / pos_rate).clamp(max=50).to(dev))
    opt = torch.optim.AdamW(model.parameters(), lr=c["gnn_lr"], weight_decay=1e-4)
    train_ts = np.arange(tra, trb - H + 1)
    val_ts = list(range(va, vb))
    bs = c["gnn_batch"]
    log.info("gnn: N=%d, %d edges, hist %d, H %d, f_ctx %d, f_dyn %d, %d params, device %s",
             data.N, ei.shape[1], hist, H, data.f_ctx, data.f_dyn,
             sum(p.numel() for p in model.parameters()), dev)

    tbw = TB("gnn")
    try:
        best, best_state, bad = -1.0, None, 0
        for epoch in range(c["gnn_epochs"]):
            model.train()
            t0, losses, gnorms = time.perf_counter(), [], []
            ts = rng.choice(train_ts, c["gnn_windows_per_epoch"], replace=False)
            for i in range(0, len(ts), bs):
                x, ctx, y, st, ei_b, ew_b = data.batch(ts[i:i + bs].tolist())
                logit = model(x.to(dev), ctx.to(dev), ei_b.to(dev), ew_b.to(dev), st.to(dev))
                loss = crit(logit, y.to(dev))
                opt.zero_grad()
                loss.backward()
                gnorms.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)))
                opt.step()
                losses.append(loss.item())
            p_val = predict(model, data, val_ts, dev, bs * 2)[:, :, 0]
            _, pai = hit_rate_pai(p_val, panel.y[va:vb], 0.05)
            log.info("gnn: epoch %d  loss %.4f  val PAI@5%% %.3f  (%.0fs)", epoch, np.mean(losses), pai,
                     time.perf_counter() - t0)
            tbw.scalar("loss/train", float(np.mean(losses)), epoch)
            tbw.scalar("val/pai5", pai, epoch)
            tbw.scalar("train/grad_norm_mean", float(np.mean(gnorms)), epoch)
            tbw.scalar("train/grad_norm_max", float(np.max(gnorms)), epoch)
            tbw.scalar("train/epoch_seconds", time.perf_counter() - t0, epoch)
            for name, p in model.named_parameters():              # plan §12: weight histograms
                tbw.histogram(f"weights/{name}", p.detach().cpu(), epoch)
            tbw.flush()                                           # survive preemption (plan §12.1)
            if pai > best:
                best, best_state, bad = pai, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= c["gnn_patience"]:
                    break
        model.load_state_dict(best_state)
        torch.save(best_state, path("gnn.pt"))

        # h1: one-step-ahead for every slot with a full H-label window
        p_val = predict(model, data, val_ts, dev, bs * 2)
        test_ts = list(range(ta, tb - H + 1))
        p_test = predict(model, data, test_ts, dev, bs * 2)
        y_val, y_test = panel.y[va:vb], panel.y[ta:ta + len(test_ts)]
        p_h1 = calibrate(p_val[:, :, 0], y_val, p_test[:, :, 0])
        res = {"gnn_h1": metrics(p_h1, y_test)}

        # day-ahead: issue at slot_of_day 0, cover the next H slots with horizons 0..H-1
        def day_ahead(p: np.ndarray, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
            starts = [t for t in range(a, b - H + 1) if (t % spd) == 0]
            rows = np.concatenate([p[t - a] for t in starts], axis=1).T        # [len(starts)*H, N]
            ys = np.concatenate([panel.y[t:t + H] for t in starts])
            return rows, ys

        pv, yv = day_ahead(p_val, va, vb)
        pt, yt = day_ahead(p_test, ta, tb)
        res["gnn_day_ahead"] = metrics(calibrate(pv, yv, pt), yt)

        gbm = np.load(path("pred_test_gbm_full.npy")).astype(np.float32)[:len(y_test)]
        res["gbm_full_h1 (reference)"] = metrics(gbm, y_test)
        tbw.scalar("val/best_pai5", best, 0)
        for name, r in res.items():
            tbw.scalars(f"test/{name}", r, 0)
        tbw.pr_curve("test/gnn_h1/pr_curve", y_test > 0, p_h1)    # calibrated one-step-ahead
        for k, v in res.items():
            log.info("%-24s %s", k, "  ".join(f"{m} {x:.3f}" for m, x in v.items()))
        save_json({"test": res, "best_val_pai5": best}, "metrics_gnn.json")
        with path("report_gnn.md").open("w") as f:
            cols = ["hit@1%", "hit@5%", "PAI@5%", "hit@10%", "PR-AUC", "ROC-AUC", "Brier", "ECE", "top5%_stability"]
            f.write("# ST-GNN (test split)\n\n| model | " + " | ".join(cols) + " |\n|---|" + "---|" * len(cols) + "\n")
            for n, r in res.items():
                f.write(f"| {n} | " + " | ".join(f"{r[c]:.4f}" if c in ("Brier", "ECE") else f"{r[c]:.3f}"
                                                 for c in cols) + " |\n")
    finally:
        tbw.close()
