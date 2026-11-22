"""Matched one-hop H3 support ablation for next-day category forecasting."""
from __future__ import annotations

import argparse
from functools import partial
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .common import digest, evaluate, run_id, write_json
from .datasets.h3 import VERSION
from .h3_categories import DATA_SHA, SPLITS, THRESHOLDS, category_views, macro_delta, macro_pai, prepare, verify_run
from .h3_h1 import operators
from .h3_spatial import gru_fit, shuffled_adj
from .models.graphs import graph_mm
from .models.stage_c import MultiCatGRU

MODES = ("h3", "self", "rewired")
ARMS = tuple(f"chi_h3_mc_gru_{mode}" for mode in MODES)
MIX = .5


class GraphCatGRU(MultiCatGRU):
    """Mix only the final per-hex GRU state, before the unchanged category head."""
    uses_graph = True

    def forward(self, dyn, static, cal, graphs=None):
        b, l, a, f = dyn.shape
        seq = dyn.permute(0, 2, 1, 3).reshape(b * a, l, f)
        h, _ = self.rnn(seq)
        last = h[:, -1].reshape(b, a, -1)
        last = (1 - MIX) * last + MIX * graph_mm(graphs, last)
        features = torch.cat((last, static.expand(b, -1, -1), cal[:, None].expand(-1, a, -1)), dim=-1)
        return F.softplus(self.head(features)).add(1e-6)


def graph_inputs(out, n):
    with np.load(out / "research_h3" / VERSION / "h3_edges.npz", allow_pickle=False) as e:
        adj = np.zeros((n, n), np.float32)
        adj[e["src"], e["dst"]] = 1
    rewired = shuffled_adj(adj, seed=0)
    if (not np.array_equal(rewired, rewired.T) or np.any(rewired.diagonal())
            or np.array_equal(adj, rewired) or not np.array_equal(adj.sum(1), rewired.sum(1))):
        raise ValueError("invalid degree-preserving rewiring")
    return adj, rewired


def run(out):
    if not torch.cuda.is_available():
        raise RuntimeError("category graph screening requires CUDA")
    torch.set_num_threads(4)
    wd, cells, y, labels = prepare(out)
    _, full = category_views(wd, y)
    device = torch.device("cuda")
    adj, rewired = graph_inputs(out, len(cells))
    graphs, _ = operators(adj, rewired, device)
    folder = out / "results/geo_h3_category_graph" / run_id()
    folder.mkdir(parents=True)
    print(f"run directory: {folder}", flush=True)
    edges = folder / "rewired_edges.npz"
    src, dst = np.nonzero(np.triu(rewired, 1))
    np.savez_compressed(edges, src=src, dst=dst)
    args = argparse.Namespace(hidden=32, epochs=100, patience=15, batch_days=16)
    root = Path(__file__).parent
    sources = (Path(__file__), root / "h3_categories.py", root / "h3_h1.py", root / "h3_spatial.py",
               root / "models/graphs.py", root / "models/stage_c.py")
    write_json(folder / "manifest.json", {"dataset_manifest_sha256": DATA_SHA, "thresholds": THRESHOLDS,
        "labels": labels, "seed": 0, "window": wd.L, "config": vars(args), "modes": MODES, "mix": MIX,
        "rewire_seed": 0, "rewired_edges_sha256": digest(edges), "device": torch.cuda.get_device_name(),
        "code_sha256": {p.name: digest(p) for p in sources}, "primary": "macro PAI@5% over 15 named types",
        "gate": "both paired validation macro PAI 95% lower bounds >0"})
    idx = {s: wd.target_days(s) for s in SPLITS}
    targets = {s: y[i] for s, i in idx.items()}
    builder = partial(GraphCatGRU, n_categories=len(labels))
    metrics, preds = {}, {}
    for mode, arm in zip(MODES, ARMS):
        d = folder / arm
        d.mkdir()
        pred = gru_fit(full, device, args, arm, graphs[mode]["supports"][0], d, builder=builder, score=macro_pai)
        preds[mode], metrics[mode] = dict(zip(SPLITS, pred)), {}
        for s, p in preds[mode].items():
            target = targets[s]
            if p.shape != target.shape or not np.isfinite(p).all() or (p < 0).any():
                raise ValueError(f"invalid predictions: {arm}/{s}")
            np.savez_compressed(d / f"{s}.npz", day_index=idx[s], h3_cell=cells, labels=np.array(labels), y=target, pred=p)
            metrics[mode][s] = {"macro_pai@5%": macro_pai(p, target, wd.area_km2),
                "total": evaluate(p.sum(-1), wd.y[idx[s]], wd.area_km2),
                "categories": {lab: evaluate(p[..., c], target[..., c], wd.area_km2) for c, lab in enumerate(labels)}}
        write_json(d / "metrics.json", metrics[mode])
        print(f"ARM_DONE {arm}", flush=True)
    contrasts = {mode: {s: macro_delta(preds["h3"][s], preds[mode][s], targets[s], wd.area_km2) for s in SPLITS}
                 for mode in MODES[1:]}
    gate = all(m["validation"]["ci95"][0] > 0 for m in contrasts.values())
    write_json(folder / "metrics.json", {"arms": metrics, "h3_minus_control": contrasts, "validation_gate": gate})
    lines = ["# Chicago H3 — category graph ablation", "", f"Run `{folder.name}`, L28, seed 0, exploratory test.",
             "Same category history and GRU/head in all arms. Only the fixed one-hop support changes.", "",
             "| Split | Support | Macro PAI@5% (15 named types) | Total PAI@5% | Total MAE |", "|---|---|---:|---:|---:|"]
    for s in SPLITS:
        for mode in MODES:
            m = metrics[mode][s]
            lines.append(f"| {s} | {mode} | {m['macro_pai@5%']:.3f} | {m['total']['pai@5%']:.3f} | {m['total']['mae']:.3f} |")
    lines.append("")
    for mode, contrast in contrasts.items():
        for s, m in contrast.items():
            lo, hi = m["ci95"]
            lines.append(f"- {s}: real H3 minus {mode} macro ΔPAI@5% {m['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}].")
    lines.append(f"- Both validation lower bounds >0: **{gate}**. No additional arms launched.")
    (folder / "report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/chicago"))
    p.add_argument("--verify", type=Path)
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = a.out.resolve()
    if a.verify:
        verify_run(out, a.verify, arms=ARMS)
        m = json.loads((a.verify / "manifest.json").read_text())
        edges = a.verify / "rewired_edges.npz"
        if digest(edges) != m["rewired_edges_sha256"]:
            raise ValueError("saved rewired support checksum differs")
        _, rewired = graph_inputs(out, 2848)
        src, dst = np.nonzero(np.triu(rewired, 1))
        with np.load(edges, allow_pickle=False) as e:
            np.testing.assert_array_equal(e["src"], src)
            np.testing.assert_array_equal(e["dst"], dst)
        print("Verified degree-preserving rewired support.")
    else:
        run(out)
