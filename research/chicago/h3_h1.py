"""Fixed-support H3 architecture matrix, §6.5.1 H1 (no POI or OD)."""
from __future__ import annotations

import argparse
from functools import partial
import json
import logging
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix, eye, diags
import torch
from torch.nn import functional as F

from .evaluation import budget_select
from .prediction_io import save_hex_predictions
from .common import calendar_matrix, digest, evaluate, paired_delta, run_id, write_json
from .datasets.h3 import VERSION, verify
from .datasets.windows import WindowData, ewm_past
from .h3_spatial import gru_fit, history_features, neighbor_mean, shuffled_adj, torch_support
from .models.crimeforecaster import CrimeForecaster
from .models.gwnet import GraphWaveNet
from .models.graphs import graph_mm
from .models.stgcn import STGCN


class H3WaveNet(GraphWaveNet):
    """H3-only variant: skips carry post-graph states so the last graph block is read."""
    def forward(self, dyn, static, cal, graphs=None):
        b, _, a, _ = dyn.shape
        x = self.start(dyn).permute(0, 3, 2, 1)
        skip = 0
        for block, mix in zip(self.blocks, self.gmix):
            r = block(x)
            h = r[..., -1].transpose(1, 2)
            msg = mix(h, [graph_mm(s, h) for s in graphs["supports"]])
            x = F.relu(r + msg.transpose(1, 2).unsqueeze(-1))
            skip = skip + x[..., -1].transpose(1, 2)
        z = F.relu(self.end(F.relu(skip)))
        head = self.head(torch.cat((z, static.expand(b, -1, -1), cal[:, None].expand(-1, a, -1)), dim=-1))
        return F.softplus(head.squeeze(-1)).add(1e-6)


BUILDERS = {"stgcn": partial(STGCN, channels=16), "gwnet_fixed": partial(H3WaveNet, channels=16, adaptive=False),
            "crimeforecaster": CrimeForecaster}
MODES = ("h3", "self", "rewired")
BATCH, WIDTH, EPOCHS, PATIENCE = 8, 16, 40, 8


def operators(adj, rewired, device):
    """For Chebyshev use shared λ bound 2·max_degree and keep the diagonal in self control."""
    n = len(adj)
    degree = adj.sum(1)
    np.testing.assert_array_equal(degree, rewired.sum(1))
    scale = 1 / max(float(degree.max()), 1.)
    diag = diags(np.maximum(degree, 1) * scale - 1, dtype=np.float32)
    iso = diags((degree == 0).astype(np.float32))
    def pack(m):
        return torch_support((m.tocsr(), None), device)
    out, weights = {}, {}
    for mode, a in (("h3", adj), ("self", None), ("rewired", rewired)):
        if a is None:
            walk, lap = eye(n, dtype=np.float32), diag
        else:
            sparse = csr_matrix(a)
            walk = diags(1 / np.maximum(degree, 1)) @ sparse + iso
            lap = diag - scale * sparse
        out[mode] = {"supports": (pack(walk),), "laplacian": pack(lap)}
        weights[mode] = (walk, degree == 0)
    return out, weights


def inputs(out):
    path = out / "research_h3" / VERSION
    meta = verify(path)
    if meta["version"] != VERSION or meta["shape"]["hex"] != 2848:
        raise ValueError("wrong H0 dataset")
    hexes, days = (pl.read_parquet(path / x) for x in ("hex_index.parquet", "days.parquet"))
    raw = np.load(path / "crime_total.npy", allow_pickle=False).astype(np.float32)
    n = len(hexes)
    with np.load(path / "h3_edges.npz") as e:
        adj = np.zeros((n, n), np.float32)
        adj[e["src"], e["dst"]] = 1
    if not np.array_equal(adj, adj.T) or np.any(adj.diagonal()):
        raise ValueError("invalid H3 graph")
    area = hexes["area_km2"].to_numpy()
    static = np.column_stack((area, np.log1p(hexes["n_train_events"].to_numpy())))
    wd = WindowData(raw[..., None], None, static, calendar_matrix(days["day"].to_list()), raw,
                    days["split"].to_list(), window=28, area_km2=area)
    return path, wd, days, hexes, raw, adj


def smoke(wd, graphs, device, builders=BUILDERS):
    results = {}
    batch = wd.batch(wd.target_days("train")[:BATCH])
    dyn, static, cal = (torch.from_numpy(batch[k]).to(device) for k in ("dyn", "static", "cal"))
    target = torch.as_tensor(wd.targets(wd.target_days("train")[:BATCH]), dtype=torch.float32, device=device)
    for name, build in builders.items():
        torch.manual_seed(0)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model = build(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=WIDTH).to(device)
        pred = model(dyn, static, cal, graphs=graphs)
        if pred.shape != target.shape or not torch.isfinite(pred).all():
            raise RuntimeError(f"{name}: invalid full-grid forward")
        F.poisson_nll_loss(pred, target, log_input=False).backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()):
            raise RuntimeError(f"{name}: invalid full-grid backward")
        results[name] = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        del model, pred
        print(f"SMOKE_OK {name} peak_cuda_bytes={results[name]}", flush=True)
    return results


def run(out, *, builders=BUILDERS, modes=MODES, primary="h3", track="geo_h3_h1", title="fixed-support architecture matrix (H1)",
        learned=False, extra_sources=(), extra_manifest=None, export=None):
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("H1 requires CUDA")
    torch.set_num_threads(4)
    path, wd, days, hexes, raw, adj = inputs(out)
    rewired = shuffled_adj(adj)
    graphs, weights = operators(adj, rewired, device)
    graphs["learned"] = graphs["self"]  # Learned arms override the supplied support.
    folder = out / "results" / track / run_id()
    folder.mkdir(parents=True)
    print(f"run directory: {folder}", flush=True)
    args = argparse.Namespace(hidden=WIDTH, epochs=EPOCHS, patience=PATIENCE, batch_days=BATCH)
    sources = (*extra_sources, Path(__file__), Path(__file__).with_name("h3_spatial.py"),
               *(Path(__file__).with_name("models") / f for f in ("graphs.py", "stgcn.py", "gwnet.py", "crimeforecaster.py")))
    write_json(folder / "manifest.json", {"dataset": VERSION, "dataset_manifest_sha256": digest(path / "manifest.json"),
              "code_sha256": {p.name: digest(p) for p in sources}, "seed": 0, "window": 28, "config": vars(args),
              "device": torch.cuda.get_device_name(), "families": list(builders), "modes": modes,
              **(extra_manifest or {}),
              "input": "crime history, train counts, cell area, calendar; no POI, OD, or district context"})
    u, v = np.nonzero(np.triu(rewired, k=1))
    np.savez_compressed(folder / "rewired_edges.npz", u=u, v=v)
    def spec(builder, mode):
        return partial(builder, learn=mode == "learned", n_nodes=len(hexes)) if learned else builder
    write_json(folder / "smoke.json", smoke(wd, graphs[primary], device,
                                            {k: spec(b, primary) for k, b in builders.items()}))
    indices = [wd.target_days(k) for k in ("validation", "test")]
    targets = [wd.targets(i) for i in indices]
    area = wd.area_km2
    ewm = ewm_past(raw, 30)
    local = history_features(raw)["ewm30"]
    spatial = .8 * local + .2 * neighbor_mean(local, weights["h3"], isolate_self=True)
    p = {"ewm30_legacy": [ewm[i] for i in indices], "spatial_ewm30_l28": [spatial[i - 28] for i in indices]}
    splits = ("validation", "test")
    def scores(preds):
        return {k: {**evaluate(x, y, area),
                     "unique_sets": len({budget_select(r, area, .05).tobytes() for r in x})}
                for k, x, y in zip(splits, preds, targets)}
    metrics = {k: scores(v) for k, v in p.items()}
    contrasts = {}
    for name, builder in builders.items():
        for mode in modes:
            arm = f"chi_h3_{name}_{mode}"
            arm_folder = folder / arm
            arm_folder.mkdir()
            p[arm] = gru_fit(wd, device, args, arm, graphs[mode], arm_folder, builder=spec(builder, mode),
                             export=export if mode == "learned" else None)
            if not all(np.isfinite(x).all() for x in p[arm]):
                raise ValueError(f"nonfinite predictions: {arm}")
            metrics[arm] = scores(p[arm])
            for split, idx, y, pred in zip(splits, indices, targets, p[arm]):
                save_hex_predictions(arm_folder / f"{split}.parquet", days, hexes, idx, y, pred)
            write_json(arm_folder / "metrics.json", metrics[arm])
            print(f"ARM_DONE {arm}", flush=True)
        a = f"chi_h3_{name}_{primary}"
        for b in (*[f"chi_h3_{name}_{mode}" for mode in modes if mode != primary],
                  "spatial_ewm30_l28", "ewm30_legacy"):
            contrasts[f"{a} vs {b}"] = {k: paired_delta(pa, pb, y, area)
                for k, pa, pb, y in zip(splits, p[a], p[b], targets)}
    write_json(folder / "metrics.json", {"arms": metrics, "contrasts": contrasts})
    lines = [f"# Chicago H3 {title}", "", f"Run `{folder.name}`, `{VERSION}`, seed 0. Test is exploratory.",
             "No POI or OD. Legacy EWM uses more history than L28.", "",
             "| Arm | Val PAI@5% | Test PAI@5% | Test MAE | Poisson deviance | Hit@5% | Area share | Unique sets |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a, m in metrics.items():
        t = m["test"]
        lines.append(f"| {a} | {m['validation']['pai@5%']:.3f} | {t['pai@5%']:.3f} | {t['mae']:.3f} | "
                     f"{t['poisson_deviance']:.3f} | {t['hit@5%']:.4f} | {t['selected_share@5%']:.4f} | {t['unique_sets']} |")
    lines += ["", "| Paired ΔPAI (10k days bootstrap) | Validation [95% CI] | Test [95% CI] |", "|---|---:|---:|"]
    def fmt(m):
        return f"{m['delta']:+.3f} [{m['ci95'][0]:+.3f}, {m['ci95'][1]:+.3f}]"
    lines.extend(f"| {a} | {fmt(m['validation'])} | {fmt(m['test'])} |" for a, m in contrasts.items())
    (folder / "report.md").write_text("\n".join(lines) + "\n")


def verify_run(out, folder, *, builders=BUILDERS, modes=MODES):
    path, wd, days, hexes, _, _ = inputs(out)
    m = json.loads((folder / "manifest.json").read_text())
    if m["dataset_manifest_sha256"] != digest(path / "manifest.json"):
        raise ValueError("downloaded run used a different dataset")
    for fam in builders:
        for mode in modes:
            arm = folder / f"chi_h3_{fam}_{mode}"
            for split in ("validation", "test"):
                saved = pl.read_parquet(arm / f"{split}.parquet").sort("day_index", "hex_index")
                idx = wd.target_days(split)
                np.testing.assert_array_equal(saved["day_index"].to_numpy(), np.repeat(idx, len(hexes)))
                np.testing.assert_array_equal(saved["h3_cell"].to_numpy(), np.tile(hexes["h3_cell"].to_numpy(), len(idx)))
                np.testing.assert_array_equal(saved["y"].to_numpy(), wd.targets(idx).ravel())
    print(f"Verified pinned dataset and all {len(builders) * len(modes)} prediction supports.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("data/chicago"))
    p.add_argument("--verify", type=Path)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = p.parse_args()
    if args.verify:
        verify_run(args.out.resolve(), args.verify)
    else:
        run(args.out.resolve())
