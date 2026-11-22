"""ST-SHN ablations and paired comparisons → report_stshn.md (plan §7.5, §7.6).

  1. variant table: PAI/hit @1/5/10% etc. per variant (mean ± spread over seeds), paired PAI@5%
     differences vs a0_paper and a1_offset with a 95% day-block bootstrap CI (evaluate.paired_pai_diff);
  2. input/graph ablations on the best trained checkpoint: zero / time-shuffled / other-cell window,
     self-loops-only / random neighbours, Ψ zeroed / region-shuffled, OSM swapped, offset swapped,
     channels shuffled — each a paired diff vs the clean forecast;
  3. holdout section (hidden-history cells, §7.4) from the *_holdout runs + gbm_static baseline.

Env overrides: STSHN_ABLATE_VARIANT (checkpoint to ablate, default: best val PAI among non-holdout).
"""
from __future__ import annotations

import copy
import glob
import json
import os

import numpy as np
import torch

from ..common import cfg, log
from ..evaluate import hit_rate_pai, paired_pai_diff
from . import spath
from .dataset import TensorData, hidden_cells
from .model import STSHN
from .train import VARIANTS, build_model, resolve_device

# (name, what it shows, kind) — kind: "input" (batch transform), "model" (state transform)
ABLATIONS = [
    ("zero_input", "uses the model the series at all?", "input"),
    ("shuffle_time", "uses the model the order of the window?", "input"),
    ("other_cell_window", "uses the model the cell's own history?", "input"),
    ("loops_only", "uses the model the neighbours?", "input"),
    ("random_nbrs", "are real neighbour identities meaningful?", "input"),
    ("psi_zero", "is the hypergraph used?", "model"),
    ("psi_shuffle", "are the hyperedge memberships meaningful?", "model"),
    ("static_swap", "are OSM features used (poi_node)? exact no-op for variants without poi_node", "input"),
    ("offset_swap", "how much is just the static rate map?", "input"),
    ("channel_shuffle", "is the inter-category link used?", "input"),
]


def load_preds(variant: str) -> dict[int, np.ndarray]:
    """Raw test predictions per seed for exactly this variant. A plain glob would also match
    `<variant>_holdout_<seed>.npy` (and its seed suffix would collide), so parse the suffix strictly."""
    out = {}
    for f in glob.glob(str(spath(f"pred_test_{variant}_*.npy"))):
        name = f.rsplit("/", 1)[-1]
        if name.endswith("_cal.npy"):
            continue
        seed = name[len(f"pred_test_{variant}_"):-len(".npy")]
        if seed.isdigit():                                  # "0"; skips "holdout_2" from other variants
            out[int(seed)] = np.load(f)
    return out


def apply_input_ablation(name: str, x, off, static, ei, w, ei_sim, w_sim, data, rng):
    """Return a transformed copy of whatever the ablation touches (same shapes)."""
    R, C = data.R, data.C
    perm = torch.from_numpy(rng.permutation(R)).to(static.device)
    if name == "zero_input":
        return torch.zeros_like(x), off, static, ei, w, ei_sim, w_sim
    if name == "shuffle_time":
        return x[:, rng.permutation(x.shape[1])], off, static, ei, w, ei_sim, w_sim
    if name == "other_cell_window":
        return x[:, :, perm.cpu()], off, static, ei, w, ei_sim, w_sim
    if name == "loops_only":
        loops = torch.arange(R, device=ei.device).repeat(2, 1)
        ones = torch.ones(R, device=ei.device)
        return x, off, static, loops, ones, (loops if ei_sim is not None else None), \
            (ones if w_sim is not None else None)
    if name == "random_nbrs":
        ei2 = ei.clone()
        ei2[0] = ei2[0][torch.from_numpy(rng.permutation(ei.shape[1])).to(ei.device)]
        return x, off, static, ei2, w, ei_sim, w_sim
    if name == "static_swap":
        return x, off, static[perm], ei, w, ei_sim, w_sim
    if name == "offset_swap":
        return x, off[:, perm.cpu()], static, ei, w, ei_sim, w_sim
    if name == "channel_shuffle" and C > 1:
        return x[..., rng.permutation(C)], off, static, ei, w, ei_sim, w_sim
    return x, off, static, ei, w, ei_sim, w_sim


@torch.no_grad()
def predict_ablated(model, data, days, hidden, dev, bs, ablation: str, rng) -> np.ndarray:
    model.eval()
    out = np.empty((len(days), data.R, data.C + 1), np.float32)
    static = data.static.to(dev)
    ei, w = data.ei.to(dev), data.w.to(dev)
    ei_sim = data.ei_sim.to(dev) if model.sim is not None else None
    w_sim = data.w_sim.to(dev) if model.sim is not None else None
    if ablation == "psi_zero":
        if model.psi is not None:                   # a no-op when the model has no hypergraph
            model.psi.data.zero_()
    elif ablation == "psi_shuffle":
        if model.psi is not None:
            model.psi.data = model.psi.data[:, torch.from_numpy(rng.permutation(model.psi.shape[1]))]
    for i in range(0, len(days), bs):
        dd = days[i:i + bs].tolist()
        x, _, off = data.batch(dd, hidden)
        x, off, static2, ei2, w2, ei_sim2, w_sim2 = apply_input_ablation(
            ablation, x, off, static, ei, w, ei_sim, w_sim, data, rng)
        logits = model(x.to(dev), ei2, w2, static=static2, ei_sim=ei_sim2, w_sim=w_sim2, offset=off.to(dev))
        out[i:i + len(dd)] = torch.sigmoid(logits).float().cpu().numpy()
    return out


def model_ablations(data, dev) -> list[dict]:
    import re
    cands = []
    for f in glob.glob(str(spath("stshn_*_*.pt"))):
        m = re.match(r"stshn_(.+)_(\d+)\.pt", f.rsplit("/", 1)[-1])
        if m and not m.group(1).endswith("_holdout"):
            ck = torch.load(f, map_location="cpu", weights_only=False)
            cands.append((ck["best_val_pai5"], m.group(1), int(m.group(2)), ck))
    if not cands:
        return []
    want = os.environ.get("STSHN_ABLATE_VARIANT")
    if want:
        sel = [t for t in cands if t[1] == want] or cands
    else:
        sel = [t for t in cands if t[1] == "a1_offset"] or cands
    best = max(sel)
    _, variant, seed, ck = best
    log.info("stshn ablate: checkpoint %s seed %d (val PAI@5%% %.3f)", variant, seed, ck["best_val_pai5"])

    # old checkpoints carry a Parameter in "params" (the histogram loop once shadowed the variant
    # dict); the variant is fully recoverable from VARIANTS[base]
    p = ck["params"] if isinstance(ck["params"], dict) else VARIANTS[ck["base"]]
    data = TensorData(single_channel=bool(p.get("single_channel")), lag=ck["lag"])
    torch.manual_seed(seed)
    model = build_model(data, p, seed)
    model.load_state_dict(ck["state_dict"])
    model = model.to(dev)
    (ta, tb) = data.splits["test"]
    days = np.arange(ta, tb)
    y = data.ycnt_any[ta:tb]
    bs = 8 if data.R <= 500 else (2 if data.R > 1500 else 4)
    rng = np.random.default_rng(0)
    clean = predict_ablated(copy.deepcopy(model), data, days, None, dev, bs, "none", rng)[:, :, -1]
    base_pai = hit_rate_pai(clean, y, 0.05)[1]
    rows = [{"ablation": "clean", "shows": "—", "PAI5": round(base_pai, 3), "diff": 0.0,
             "lo": 0.0, "hi": 0.0}]
    for name, shows, kind in ABLATIONS:
        m2 = copy.deepcopy(model) if kind == "model" else model
        p = predict_ablated(m2, data, days, None, dev, bs, name,
                            np.random.default_rng(1))[:, :, -1]
        d = paired_pai_diff(clean, p, y, 0.05)
        rows.append({"ablation": name, "shows": shows, "PAI5": round(hit_rate_pai(p, y, 0.05)[1], 3),
                     "diff": round(d["diff"], 3), "lo": round(d["lo"], 3), "hi": round(d["hi"], 3)})
    return rows


def load_baselines() -> dict[str, dict]:
    """Day-level baselines (plan §7.2): metrics + saved calibrated test predictions."""
    out: dict[str, dict] = {}
    j = spath("metrics_baselines_day.json")
    if not j.exists():
        return out
    bl = json.loads(j.read_text())
    for name, m in bl.get("test", {}).items():
        p = spath(f"pred_test_{name}.npy")
        if p.exists():
            out[name] = {"metrics": m, "p": np.load(p)}
    return out


def run() -> None:
    data = TensorData()
    dev = resolve_device()
    (ta, tb) = data.splits["test"]
    y = data.ycnt_any[ta:tb]
    hidden = hidden_cells()

    # ---- variant table from saved calibrated predictions ----
    metrics_path = spath("metrics_stshn.json")
    res = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    baselines = load_baselines()
    lines: list[str] = ["| model | seeds | PAI@5% | hit@5% | PR-AUC | Δ vs a0 [95% CI] | Δ vs a1 [95% CI] |",
                        "|---|---|---|---|---|---|---|"]
    variants = sorted({v for v in res if not v.endswith("_holdout")})
    preds = {v: load_preds(v) for v in variants}
    mean_pred = {v: np.mean(list(ps.values()), 0) for v, ps in preds.items() if ps}
    base_p = {v: mean_pred[v][:, :, -1] for v in mean_pred}
    for v in variants:
        rs = [r for r in res[v].values()]
        pai = [r["PAI@5%"] for r in rs]
        cell = [v, f"{len(rs)}", f"{np.mean(pai):.3f}±{np.std(pai):.3f}",
                f"{np.mean([r['hit@5%'] for r in rs]):.3f}", f"{np.mean([r['PR-AUC'] for r in rs]):.3f}"]
        for ref in ("a0_paper", "a1_offset"):
            if ref in base_p and v in base_p:
                d = paired_pai_diff(base_p[v], base_p[ref], y, 0.05)
                cell.append(f"{d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]")
            else:
                cell.append("—")
        lines.append("| " + " | ".join(cell) + " |")
    # simple alternatives (plan §7.2) — the practical-value reference for every variant above
    for name, b in baselines.items():
        m = b["metrics"]
        lines.append(f"| {name} (baseline) | — | {m['PAI@5%']:.3f} | {m['hit@5%']:.3f} | "
                     f"{m['PR-AUC']:.3f} | — | — |")

    # ---- paired ST-SHN vs baselines: the decisive comparison (plan §7.6) ----
    bl_lines: list[str] = []
    if base_p and baselines:
        bl_lines = ["| variant | vs baseline | Δ PAI@5% [95% CI] | verdict |", "|---|---|---|---|"]
        for v in sorted(base_p):
            for name in sorted(baselines):
                d = paired_pai_diff(base_p[v], baselines[name]["p"], y, 0.05)
                wins = "better" if d["lo"] > 0 else ("worse" if d["hi"] < 0 else "n.s.")
                bl_lines.append(f"| {v} | {name} | {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | {wins} |")

    # ---- holdout table (§7.4) ----
    ho_lines = ["| run | PAI@5% | hit@5% | PR-AUC |", "|---|---|---|---|"]
    for v, rs in res.items():
        if not v.endswith("_holdout"):
            continue
        for s, r in rs.items():
            ho_lines.append(f"| {v} seed {s} | {r['PAI@5%']:.3f} | {r['hit@5%']:.3f} | {r['PR-AUC']:.3f} |")
    bl = spath("metrics_baselines_day.json")
    if bl.exists():
        g = json.loads(bl.read_text()).get("spatial_holdout", {})
        for k, r in g.items():
            if isinstance(r, dict) and "PAI@5%" in r:
                ho_lines.append(f"| {k} | {r['PAI@5%']:.3f} | {r['hit@5%']:.3f} | {r['PR-AUC']:.3f} |")

    # ---- model ablations (§7.5) ----
    abl = model_ablations(data, dev)
    abl_lines = ["| ablation | shows | PAI@5% | Δ vs clean [95% CI] |", "|---|---|---|---|"]
    for r in abl:
        abl_lines.append(f"| {r['ablation']} | {r['shows']} | {r['PAI5']:.3f} | "
                         f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}] |")

    md = (f"# ST-SHN results ({cfg()['h3_res']}, test {ta}..{tb - 1})\n\n"
          "All comparisons are paired day-block bootstraps (10 000 resamples, 95% CI); a CI that does\n"
          "not contain 0 is the success criterion (plan §0). PAI@5% of a variant means nothing without\n"
          "the simple alternatives (plan §7.2) — they are in the table and the paired section below.\n\n"
          f"## Variants and day-level baselines (mean over seeds, calibrated)\n\n" + "\n".join(lines)
          + ("\n\n## ST-SHN vs simple alternatives, paired Δ PAI@5% (plan §7.6)\n\n" + "\n".join(bl_lines)
             if bl_lines else "\n\n(no baseline predictions found — run the stshn_baselines stage)")
          + "\n\n## Hidden-history cells (plan §7.4)\n\n" + "\n".join(ho_lines)
          + "\n\n## Trained-model ablations (plan §7.5)\n\n" + "\n".join(abl_lines)
          + "\n\n## Verification against the authors' code (plan §12, references/ST-SHN)\n\n"
          "The faithful port is variant `a0_authors`; `a0_paper` keeps the plan §5.5 sketch (the\n"
          "trained checkpoints above are the sketch). Attention matches in both. Differences found:\n\n"
          "| point | authors | sketch |\n|---|---|---|\n"
          "| block order | hypergraph inside EVERY spatial layer, residual `hyper(h)+h`, stack `add_n/L` | hypergraph once after all layers, stack summed |\n"
          "| hypergraph | raw signed Ψ, no normalisation (optional L1) | \\|Ψ\\| with degree normalisation |\n"
          "| self-loops | 3×3 window includes the cell itself | loops via norm_edges — match |\n"
          "| loss | all positives + 4 sampled negatives per category (1/-1/0), no pos_weight | full BCE with pos_weight, mean over outputs |\n"
          "| window / batch | 30 days, batch 1, lr 1e-3 ×0.96/epoch, global z-score | 28 days (plan param), batch 1, per-channel z-score |\n"
          "| temporal update | days 1..T-1 REPLACED by messages, day 0 kept, leakyRelu, `add_n/T`, mean over time | additive residual `e[1:]+relu(msg)`, sum over time |\n\n"
          "Also: authors' dropRate default 0 (applied to edges/Ψ, not activations); their `areaEmbeds`\n"
          "is defined but disabled; they evaluate only on cells with train positive rate in (0.2, 0.8).\n")
    spath("report_stshn.md").write_text(md)
    log.info("stshn: report_stshn.md written (%d variants, %d baselines, %d ablations)",
             len(variants), len(baselines), len(abl))


if __name__ == "__main__":
    from ..common import setup_logging
    setup_logging()
    run()
