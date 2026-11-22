"""§6.5.1 queue 1: matched H3 next-day forecasting with no POI or mobility."""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
from scipy.sparse import csr_matrix, diags
from torch import nn
from torch.nn import functional as F

from pipelines.chicago.geography import load_geo
from .evaluation import budget_select
from .prediction_io import save_hex_predictions
from .common import calendar_matrix, digest, evaluate, paired_delta, run_id, write_json
from .datasets.windows import WindowData, ewm_past
from .models.gru import SeqGRU

LOG = logging.getLogger(__name__)
WINDOW = 28
EWM_WEIGHTS = (0., .1, .2, .35, .5, .75, 1.)
TREE_ROUNDS = (50, 100, 200)
SEED = 0


def support(adj):
    a = csr_matrix(adj, dtype=np.float32)
    degree = np.asarray(a.sum(axis=1)).ravel()
    return (diags(1 / np.maximum(degree, 1)) @ a).tocsr(), degree == 0


def neighbor_mean(x, graph, *, isolate_self=False):
    weights, isolated = graph
    z = (weights @ x.T).T
    if isolate_self:
        z[:, isolated] = x[:, isolated]
    return z


def shuffled_adj(adj, seed=SEED):
    """Seeded double-edge swaps preserve every node's degree (including isolates)."""
    links = list(zip(*np.nonzero(np.triu(adj, 1))))
    if not links:
        return np.zeros_like(adj)
    edges = set(links)
    rng = np.random.default_rng(seed)
    for i, j in rng.integers(len(links), size=(len(links) * 20, 2)):
        a, b = links[i]
        c, d = links[j]
        if len({a, b, c, d}) != 4:
            continue
        if rng.integers(2):
            c, d = d, c
        e, f = tuple(sorted((a, d))), tuple(sorted((c, b)))
        if e in edges or f in edges:
            continue
        edges.difference_update((links[i], links[j]))
        edges.update((e, f))
        links[i], links[j] = e, f
    result = np.zeros_like(adj)
    for a, b in edges:
        result[a, b] = result[b, a] = 1
    return result


def history_features(raw):
    """Rows are t=28..D-1; every input is in [t-28,t), including bounded EWM."""
    w = np.lib.stride_tricks.sliding_window_view(raw, WINDOW, axis=0)[:-1]
    result = {f"lag{k}": w[..., -k] for k in (1, 2, 3, 7, 14, 28)}
    result.update({f"mean{k}": w[..., -k:].mean(-1) for k in (7, 14, 28)})
    for half in (7, 30):
        a = np.exp2(-np.arange(WINDOW - 1, -1, -1) / half)
        result[f"ewm{half}"] = np.einsum("dha,a->dh", w, a / a.sum()).astype(np.float32)
    return result


def choose(predictions, y, area):
    # Iteration order fixes ties (alpha=0 / smallest tree budget preferred).
    return max(predictions, key=lambda k: evaluate(predictions[k], y, area)["pai@5%"])


def lgb_fit(raw, history, cal, static, split, graph, folder, threads):
    import lightgbm as lgb

    h = raw.shape[1]
    groups = dict(history)
    if graph is not None:
        groups.update({f"neighbor_{k}": neighbor_mean(v, graph) for k, v in history.items()})
    names = list(groups) + [f"cal{i}" for i in range(cal.shape[-1])] + ["area_km2", "log_train_events"]

    def matrix(days):
        # Slice split before materializing the tabular matrix.
        return np.column_stack([v[days].reshape(-1) for v in groups.values()]
                               + [np.repeat(col[days], h) for col in cal[WINDOW:].T]
                               + [np.tile(col, len(days)) for col in static.T]).astype(np.float32)

    tr, va, te = [np.flatnonzero(split[WINDOW:] == k) for k in ("train", "validation", "test")]
    train = lgb.Dataset(matrix(tr), label=raw[tr + WINDOW].ravel(), feature_name=names)
    tree = lgb.train(dict(objective="poisson", learning_rate=.05, num_leaves=31,
                          min_data_in_leaf=100, verbosity=-1, num_threads=threads, seed=SEED,
                          deterministic=True, force_col_wise=True), train, num_boost_round=max(TREE_ROUNDS))
    v = matrix(va)
    candidates = {k: tree.predict(v, num_iteration=k, num_threads=threads).reshape(-1, h) for k in TREE_ROUNDS}
    k = choose(candidates, raw[va + WINDOW], static[:, 0])
    tree.save_model(str(folder / "model.txt"), num_iteration=k)
    write_json(folder / "selection.json", {"trees": k, "val_pai": {
        str(i): evaluate(p, raw[va + WINDOW], static[:, 0])["pai@5%"] for i, p in candidates.items()}})
    return candidates[k], tree.predict(matrix(te), num_iteration=k, num_threads=threads).reshape(-1, h)


class H3SAGE(SeqGRU):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        h = self.rnn.hidden_size
        self.mix = nn.Linear(2 * h, h)
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn, static, cal, graphs=None):
        b, l, a, f = dyn.shape
        h, _ = self.rnn(dyn.permute(0, 2, 1, 3).reshape(b * a, l, f))
        last = h[:, -1].reshape(b, a, -1)
        msg = last if graphs is None else torch.sparse.mm(graphs, last.transpose(0, 1)
                 .reshape(a, -1)).reshape(a, b, -1).transpose(0, 1)
        z = last + F.relu(self.mix(torch.cat((last, msg), dim=-1)))
        x = torch.cat((z, static.expand(b, -1, -1), cal[:, None].expand(-1, a, -1)), dim=-1)
        return F.softplus(self.head(x).squeeze(-1)).add(1e-6)


def torch_support(graph, device):
    a = graph[0].tocoo()
    return torch.sparse_coo_tensor(np.stack((a.row, a.col)), a.data, a.shape, device=device,
                                   check_invariants=True).coalesce()


def gru_fit(wd, device, args, arm, graph, folder, *, builder=None, export=None, score=None, seed=SEED,
            batch_features=()):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cls = builder or (SeqGRU if arm == "gru" else H3SAGE)
    model = cls(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=args.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.001)
    tr, va, te = [wd.target_days(k) for k in ("train", "validation", "test")]
    stats = torch.from_numpy(wd.static).to(device)

    def chunks(idx):
        return (idx[i:i + args.batch_days] for i in range(0, len(idx), args.batch_days))

    def forward(idx):
        b = wd.batch(idx)
        extra = {key: torch.from_numpy(b[key]).to(device) for key in batch_features}
        return model(torch.from_numpy(b["dyn"]).to(device), stats, torch.from_numpy(b["cal"]).to(device),
                     graphs=graph, **extra)

    @torch.no_grad()
    def predict(idx):
        model.eval()
        return np.concatenate([forward(i).cpu().numpy() for i in chunks(idx)])

    best, best_epoch, curve = -np.inf, 0, []
    started = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    path = folder / "best.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for idx in chunks(rng.permutation(tr)):
            opt.zero_grad(set_to_none=True)
            target = torch.as_tensor(wd.targets(idx), device=device, dtype=torch.float32)
            loss = F.poisson_nll_loss(forward(idx), target, log_input=False)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            opt.step()
            losses.append(loss.detach())
        val = predict(va)
        pai = (score(val, wd.targets(va), wd.area_km2) if score is not None
               else evaluate(val, wd.targets(va), wd.area_km2)["pai@5%"])
        curve.append({"epoch": epoch, "train_loss": float(torch.stack(losses).mean()), "val_pai": pai})
        if pai > best:
            best, best_epoch = pai, epoch
            torch.save(model.state_dict(), path)
        if epoch == 1 or epoch % 5 == 0:
            LOG.info("%s epoch %d validation PAI %.3f (best %.3f)", arm, epoch, pai, best)
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(torch.load(path, weights_only=True, map_location=device))
    outputs = predict(va), predict(te)
    if export is not None:
        export(model, folder)
    write_json(folder / "training.json", {"best_epoch": best_epoch, "n_params": model.n_params, "epochs": curve,
              "seconds": time.monotonic() - started,
              "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None})
    return outputs


def run(args):
    out = Path(args.out).resolve()
    geo = load_geo(out)
    m = geo["manifest"]
    if (m["gold_version"], m["h3_res"], m["n_hexes"], m["min_train_events"]) != (
            "chicago_20261117_geo", 9, 2848, 30):
        raise ValueError("wrong pinned H3 universe")
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    raw, adj = geo["X"][..., 0], geo["adj"]
    days, hexes = geo["days"], geo["hexes"]
    split = days["split"].to_numpy()
    va, te = [np.flatnonzero(split == k) for k in ("validation", "test")]
    area = hexes["area_km2"].to_numpy()
    static = np.column_stack((area, np.log1p(hexes["n_train_events"].to_numpy())))
    np.testing.assert_array_equal(raw[split == "train"].sum(0), hexes["n_train_events"].to_numpy())
    cal = calendar_matrix(days["day"].to_list())
    folder = out / "results" / "geo_h3_spatial" / run_id()
    folder.mkdir(parents=True)
    print(f"run directory: {folder}", flush=True)
    manifest = {"geo_manifest": m, "geo_manifest_sha256": digest(out / "graph_geo/manifest.json"),
                "code_sha256": digest(Path(__file__)), "args": vars(args), "seed": SEED, "window": WINDOW,
                "ewm_weights": EWM_WEIGHTS, "tree_rounds": TREE_ROUNDS}
    write_json(folder / "manifest.json", manifest)
    graph = support(adj)
    history = history_features(raw)
    ewm = ewm_past(raw, 30)
    local = history["ewm30"]
    nb = neighbor_mean(local, graph, isolate_self=True)
    yv, yt = (raw[i].astype(np.float64) for i in (va, te))
    alpha_pai = {w: evaluate((1 - w) * local[va-WINDOW] + w * nb[va-WINDOW], yv, area)["pai@5%"]
                 for w in EWM_WEIGHTS}
    alpha = max(alpha_pai, key=alpha_pai.get)
    mean = raw[split == "train"].mean(0)
    score, preds = {}, {}

    def save(arm, pv, pt):
        if not (np.isfinite(pv).all() and np.isfinite(pt).all()):
            raise ValueError(f"nonfinite predictions: {arm}")
        path = folder / arm
        path.mkdir(exist_ok=True)
        save_hex_predictions(path / "validation.parquet", days, hexes, va, yv, pv)
        save_hex_predictions(path / "test.parquet", days, hexes, te, yt, pt)
        score[arm] = {"validation": evaluate(pv, yv, area), "test": evaluate(pt, yt, area),
                      "test_unique_selections": len({budget_select(p, area, .05).tobytes() for p in pt})}
        preds[arm] = pv, pt
        write_json(path / "metrics.json", score[arm])
        LOG.info("%s finished (val %.3f, test %.3f)", arm, score[arm]["validation"]["pai@5%"], score[arm]["test"]["pai@5%"])
        print(f"ARM_DONE {arm}", flush=True)

    save("train_mean", np.broadcast_to(mean, yv.shape), np.broadcast_to(mean, yt.shape))
    save("ewm30_legacy", ewm[va], ewm[te])
    save("ewm30_l28", local[va-WINDOW], local[te-WINDOW])
    mixed = (1 - alpha) * local + alpha * nb
    save("spatial_ewm30", mixed[va-WINDOW], mixed[te-WINDOW])
    for arm in ("lgbm_local", "lgbm_spatial"):
        path = folder / arm
        path.mkdir()
        save(arm, *lgb_fit(raw, history, cal, static, split, graph if arm.endswith("spatial") else None, path, args.threads))

    wd = WindowData(geo["X"], None, static, cal, raw, split, window=WINDOW, area_km2=area)
    shuffled = shuffled_adj(adj)
    assert np.array_equal(shuffled.sum(0), adj.sum(0))
    u, v = np.nonzero(np.triu(shuffled, 1))
    np.savez_compressed(folder / "rewired_edges.npz", u=u, v=v)
    actual, random = [torch_support(g, device) for g in (graph, support(shuffled))]
    for arm, g in (("gru", None), ("sage_self", None), ("sage_rewired", random), ("sage_h3", actual)):
        path = folder / arm
        path.mkdir()
        save(arm, *gru_fit(wd, device, args, arm, g, path))

    pairs = [("spatial_ewm30", "ewm30_l28"), ("spatial_ewm30", "ewm30_legacy"),
             ("lgbm_spatial", "lgbm_local"), ("lgbm_spatial", "spatial_ewm30"),
             ("lgbm_spatial", "ewm30_legacy"), ("sage_h3", "gru"), ("sage_h3", "sage_self"),
             ("sage_h3", "sage_rewired"), ("sage_h3", "spatial_ewm30"), ("sage_h3", "ewm30_legacy")]
    compare = {f"{a} vs {b}": {k: paired_delta(preds[a][i], preds[b][i], y, area)
                for i, (k, y) in enumerate((("validation", yv), ("test", yt)))} for a, b in pairs}
    critical = [compare[f"sage_h3 vs {b}"]["validation"] for b in
                ("gru", "sage_self", "sage_rewired", "spatial_ewm30", "ewm30_legacy")]
    gate = all(p["ci95"][0] > 0 for p in critical)
    write_json(folder / "metrics.json", {"alpha": alpha, "alpha_val_pai": alpha_pai, "arms": score, "contrasts": compare,
               "dcrnn_gate": gate, "isolates": int(graph[1].sum()), "rewired_edge_overlap": float(adj[u, v].mean())})
    lines = ["# H3 res9 spatial screening — §6.5.1", "", f"Run `{folder.name}`; device `{device}`; seed 0; exploratory test.",
             "No POI / OD. Legacy EWM uses full strictly past history; other temporal arms use L28.",
             f"Spatial EWM mixes bounded EWM-30 with neighbor mean (validation-selected α={alpha:g}).",
             "", "| Arm | Val PAI@5% | Test PAI@5% | Test MAE | Poisson deviance | Test hit@5% | Area share | Unique sets |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, s in score.items():
        t = s["test"]
        lines.append(f"| {arm} | {s['validation']['pai@5%']:.3f} | {t['pai@5%']:.3f} | {t['mae']:.3f} | "
                     f"{t['poisson_deviance']:.3f} | {t['hit@5%']:.4f} | {t['selected_share@5%']:.4f} | {s['test_unique_selections']} |")
    lines.extend(("", "| Paired ΔPAI (10k day bootstrap) | Validation [95% CI] | Test [95% CI] |", "|---|---|---|"))
    def fmt(x):
        return f"{x['delta']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"
    lines.extend(f"| {k} | {fmt(v['validation'])} | {fmt(v['test'])} |" for k, v in compare.items())
    lines += ["", f"DCRNN gate (all five predeclared GraphSAGE validation CI lower bounds >0): **{gate}**. DCRNN was not run.", ""]
    (folder / "report.md").write_text("\n".join(lines))


def verify_download(out, folder):
    """Confirm pinned input identity and exact support parity with the old H3 run."""
    geo = load_geo(out)
    prior = pl.read_parquet(out / "results/geo_h3/predictions_test.parquet").sort("day_index", "hex_index")
    metrics = json.loads((folder / "metrics.json").read_text())
    m = json.loads((folder / "manifest.json").read_text())
    if m["geo_manifest"] != geo["manifest"] or m["geo_manifest_sha256"] != digest(out / "graph_geo/manifest.json"):
        archived = folder / "vm_inputs"
        if not (archived / "manifest.json").is_file() or not (archived / "hex_index.parquet").is_file():
            raise ValueError("pinned geo manifest mismatch; archive the exact VM manifest and hex index for comparison")
        remote, local = m["geo_manifest"], geo["manifest"]
        if (digest(archived / "manifest.json") != m["geo_manifest_sha256"]
                or json.loads((archived / "manifest.json").read_text()) != remote
                or digest(archived / "hex_index.parquet") != remote["artifacts"]["hex_index.parquet"]):
            raise ValueError("archived VM inputs do not match the run's hashes")
        def comparable(manifest):
            return ({k: v for k, v in manifest.items() if k not in ("created_utc", "artifacts")},
                    {k: v for k, v in manifest["artifacts"].items() if k != "hex_index.parquet"})
        if comparable(remote) != comparable(local):
            raise ValueError("VM geo snapshot differs beyond index encoding and creation timestamp")
        vm_hexes = pl.read_parquet(archived / "hex_index.parquet").sort("hex_index")
        if not vm_hexes.drop("area_km2").equals(geo["hexes"].drop("area_km2")):
            raise ValueError("VM H3 index values differ")
        a, b = (h["area_km2"].to_numpy() for h in (vm_hexes, geo["hexes"]))
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)
        print(f"Verified archived VM snapshot; maximum area difference {np.max(np.abs(a-b)):.3g} km².")
    previous = json.loads((out / "results/geo_h3/metrics.json").read_text())["hex"]["ewm30"]
    current = metrics["arms"]["ewm30_legacy"]["test"]
    for k in ("pai@5%", "hit@5%", "mae"):
        np.testing.assert_allclose(current[k], previous[k], rtol=1e-6)
    cols = ["day_index", "hex_index", "h3_cell", "y"]
    for arm in metrics["arms"]:
        saved = pl.read_parquet(folder / arm / "test.parquet").sort("day_index", "hex_index")
        if not prior.select(cols).equals(saved.select(cols)):
            raise ValueError(f"mismatched test evaluation universe: {arm}")
    print("Matched prior H3 support and reproduced legacy EWM-30 metrics.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/chicago")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-days", type=int, default=16)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--verify", type=Path, help="Verify an already completed downloaded run")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args = p.parse_args()
    if args.verify:
        verify_download(Path(args.out), args.verify)
    else:
        run(args)
