"""Stage E (§6.6, minimal v1): street-level training from gold/crime_events_geo.

Street nodes come from the geo table's `street` field; per-street daily counts
over the same 1096 days; train-only support threshold (>= MIN_TRAIN_EVENTS) and
train-only modal street->area mapping. The street graph links streets that
share a community area (bipartite projection, symmetric, no self loops).

Models (matched, same window contract as the area track): EWM-30 per street and
a GAT-lite temporal model — one graph-attention layer over the street graph
(GATv2-style: attention from a linear transform of the concatenated endpoints)
applied to the last-step GRU state, then the shared prediction head. Evaluation:
street-level PAI by street support (equal weights, documented) and the same
coverage-matched broadcast control as the geo layer (sum street predictions into
their modal areas, identical event universe on both sides). No person entities;
mobility is area-level and never assigned to streets.

CLI: --stage build|model|report|all; artifacts in data/chicago/graph_street/
and results/reports street_h3-style directories; idempotent section in
reports/hetero_graph/report.md between STREET markers.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import re
from pathlib import Path

import numpy as np
import polars as pl
import torch
from torch import nn

from pipelines.chicago.constants import N_AREAS
from research.chicago.evaluation import day_hits
from pipelines.chicago.versions import current_version, validate_snapshot
from research.chicago.common import calendar_matrix, evaluate, paired_delta, write_json
from research.chicago.datasets.windows import WindowData, ewm_past
from research.chicago.models import EWM30Baseline

log = logging.getLogger("chicago_street")

MIN_TRAIN_EVENTS = 20
WINDOW = 28
SECTION_BEGIN = "<!-- STREET SECTION BEGIN -->"
SECTION_END = "<!-- STREET SECTION END -->"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve_gold(out: Path) -> tuple[str, Path]:
    version = current_version(out, "gold")
    if version in (None, "unversioned"):
        raise ValueError("no versioned active Gold")
    d = out / "versions" / "gold" / version
    validate_snapshot(d)
    if not (d / "data" / "crime_events_geo.parquet").is_file():
        raise ValueError("Gold has no crime_events_geo.parquet")
    return version, d / "data"


def build(out: Path, min_events: int) -> dict:
    gdir = out / "graph_street"
    if (gdir / "manifest.json").exists():
        raise ValueError(f"street graph exists: {gdir}")
    gdir.mkdir(parents=True)
    version, data = resolve_gold(out)
    events = pl.read_parquet(data / "crime_events_geo.parquet")
    mt = pl.read_parquet(data / "model_table.parquet").sort("day", "area")
    splits = mt.group_by("day", "split").agg(n=pl.len()).sort("day")
    days = splits["day"].to_list()
    split_of = dict(zip(splits["day"], splits["split"]))
    day_index = {d: i for i, d in enumerate(days)}
    train_days = [d for d in days if split_of[d] == "train"]

    localized = events.filter(pl.col("coordinates_available") &
                             pl.col("area_from_point").is_not_null() &
                             pl.col("street").is_not_null())
    support = (localized.filter(pl.col("event_date").is_in(train_days))
               .group_by("street").agg(n_train_events=pl.len()))
    keep = support.filter(pl.col("n_train_events") >= min_events)
    streets = sorted(keep["street"].to_list())
    index_of = {s: i for i, s in enumerate(streets)}
    used = localized.filter(pl.col("street").is_in(streets))
    S = len(streets)
    log.info("%d streets kept (>= %d train events) from %d localized street events",
             S, min_events, localized.height)

    # Train-only modal street -> area mapping; ties by smaller area id.
    train_used = used.filter(pl.col("event_date").is_in(train_days))
    mapping = (train_used.group_by("street", "area_from_point").agg(n=pl.len())
               .sort(["street", "n", "area_from_point"], descending=[False, True, False])
               .group_by("street", maintain_order=True).first())
    street_rows = (pl.DataFrame({"street": streets})
                   .join(keep, on="street", how="left")
                   .join(mapping.select("street", "area_from_point"), on="street", how="left")
                   .with_columns(street_index=pl.int_range(pl.len()))
                   .select("street_index", "street", "area_from_point", "n_train_events"))
    if street_rows["area_from_point"].null_count():
        raise ValueError("unmapped street; internal error")
    street_rows = street_rows.rename({"area_from_point": "area"})
    street_rows.write_parquet(gdir / "street_index.parquet")

    x = np.zeros((len(days), S), np.int64)
    counts = used.group_by("event_date", "street").agg(n=pl.len())
    for day, street, n in counts.iter_rows():
        x[day_index[dt.date.fromisoformat(str(day))], index_of[street]] = n
    np.save(gdir / "X.npy", x[..., None].astype(np.float32))

    area = street_rows["area"].to_numpy()
    target_area = np.zeros((len(days), N_AREAS), np.int64)   # coverage-matched universe
    np.add.at(target_area.T, area - 1, x.T)
    np.save(gdir / "targets_area.npy", target_area)

    # Street graph: shared-area bipartite projection (symmetric, no self loops).
    adj = np.zeros((S, S), np.float32)
    members = [np.flatnonzero(area == a) for a in range(1, N_AREAS + 1)]
    for m in members:
        if len(m):
            adj[np.ix_(m, m)] = 1.0
    np.fill_diagonal(adj, 0.0)
    np.savez_compressed(gdir / "graph_static.npz", adjacency=adj)

    pl.DataFrame({"day_index": range(len(days)), "day": days,
                  "split": [split_of[d] for d in days]}).write_parquet(gdir / "days.parquet")
    write_json(gdir / "manifest.json", {
        "gold_version": version, "min_train_events": min_events,
        "n_streets": S, "n_days": len(days),
        "events": {"localized_street_events": localized.height,
                   "used": used.height,
                   "dropped_low_support": localized.height - used.height},
        "mapping": "modal localized area from TRAIN events only; ties by smaller id",
        "graph": "streets sharing a community area; symmetric; no self loops",
        "metrics_note": "street PAI uses uniform per-street weights (support-based "
                        "weighting is a future refinement); broadcast control is the "
                        "coverage-matched comparison, as in the geo layer",
        "sources": {"gold/crime_events_geo.parquet": digest(data / "crime_events_geo.parquet"),
                    "gold/model_table.parquet": digest(data / "model_table.parquet")},
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "code_sha256": {"research/chicago/street.py": digest(Path(__file__))},
    })
    log.info("street graph built: %d streets, %d edges", S, int(adj.sum()))
    return json.loads((gdir / "manifest.json").read_text())


class StreetGAT(nn.Module):
    """GAT-lite: GRU over the street window + one GATv2-style attention layer
    over the shared-area street graph, then the shared head."""

    def __init__(self, n_dynamic: int, n_static: int, n_cal: int, hidden: int = 32,
                 n_categories: int = 1):
        super().__init__()
        self.rnn = nn.GRU(n_dynamic, hidden, batch_first=True)
        self.att_src = nn.Linear(hidden, hidden)
        self.att_dst = nn.Linear(hidden, hidden)
        self.att = nn.Linear(2 * hidden, 1)
        self.msg = nn.Linear(hidden, hidden)
        self.context = nn.Linear(n_static + n_cal, hidden)
        self.head = nn.Linear(hidden, 1)
        self.n_params = sum(p.numel() for p in self.parameters())

    def forward(self, dyn, static, cal, graphs=None, cat_win=None):
        b, l, s, f = dyn.shape
        seq = dyn.permute(0, 2, 1, 3).reshape(b * s, l, f)
        out, _ = self.rnn(seq)
        h = out[:, -1].reshape(b, s, -1)                      # [B, S, H]
        ei = graphs["edge_index"]                            # [2, M]
        j, i = ei
        logits = self.att(torch.cat([self.att_dst(h[:, i]), self.att_src(h[:, j])], -1))
        exp = torch.softmax(logits, dim=1)                   # softmax over incoming edges
        msg = torch.zeros_like(h).index_add(1, i, exp * self.msg(h[:, j]))
        ctx = self.context(torch.cat(
            [static.unsqueeze(0).expand(b, s, -1), cal.unsqueeze(1).expand(b, s, -1)], -1))
        out = self.head(torch.relu(h + msg + ctx)).squeeze(-1)
        return nn.functional.softplus(out).add(1e-6)          # [B, S]


def _train_street(geo, device, epochs=100, patience=15, seeds=(0, 1, 2)):
    days = geo["days"]["day"].to_list()
    cal = calendar_matrix(days)
    static = np.log1p(geo["streets"]["n_train_events"].to_numpy())[:, None]
    wd = WindowData(geo["X"], None, static, cal, geo["X"][..., 0],
                    geo["days"]["split"].to_list(), window=WINDOW,
                    area_km2=np.ones(len(geo["streets"])))
    ei = torch.as_tensor(np.vstack(np.nonzero(geo["adj"])), dtype=torch.long)
    graphs = {"edge_index": ei}
    val_days, test_days = wd.target_days("validation"), wd.target_days("test")
    y_val, y_test = wd.targets(val_days), wd.targets(test_days)
    preds = {}
    for seed in seeds:
        torch.manual_seed(seed)
        np_rng = np.random.default_rng(seed)
        model = StreetGAT(wd.n_dynamic, wd.n_static, wd.n_cal).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
        best, best_epoch, best_state = -np.inf, -1, None
        for epoch in range(epochs):
            model.train()
            order = np_rng.permutation(wd.target_days("train"))
            for lo in range(0, len(order), 16):
                idx = order[lo:lo + 16]
                bt = wd.batch(idx)
                cw = wd.batch_cat(idx) if wd.y_cat is not None else None
                pred = model(torch.from_numpy(bt["dyn"]).to(device),
                             torch.from_numpy(bt["static"]).to(device),
                             torch.from_numpy(bt["cal"]).to(device), graphs=graphs)
                target = torch.from_numpy(wd.targets(idx).astype(np.float32)).to(device)
                loss = torch.nn.functional.poisson_nll_loss(pred, target, log_input=False)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                opt.step()
            model.eval()
            with torch.no_grad():
                p_val = model(torch.from_numpy(wd.batch(val_days)["dyn"]).to(device),
                              torch.from_numpy(wd.batch(val_days)["static"]).to(device),
                              torch.from_numpy(wd.batch(val_days)["cal"]).to(device),
                              graphs=graphs).cpu().numpy()
            pai = evaluate(p_val, y_val, np.ones(p_val.shape[1])).get("pai@5%", float("-inf"))
            if pai > best:
                best, best_epoch, best_state = pai, epoch, {
                    k: v.clone() for k, v in model.state_dict().items()}
            if epoch - best_epoch >= patience:
                break
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            def _pass(ids):
                bt = wd.batch(ids)
                return model(torch.from_numpy(bt["dyn"]).to(device),
                             torch.from_numpy(bt["static"]).to(device),
                             torch.from_numpy(bt["cal"]).to(device), graphs=graphs
                             ).cpu().numpy()
            preds[seed] = (_pass(val_days), _pass(test_days))
        log.info("street GAT seed %d: best epoch %d, val PAI@5%% %.3f", seed,
                 best_epoch + 1, best)
    return wd, preds, val_days, test_days, y_val, y_test


def model_stage(out: Path, args) -> None:
    gdir = out / "graph_street"
    geo = {"manifest": json.loads((gdir / "manifest.json").read_text()),
           "streets": pl.read_parquet(gdir / "street_index.parquet").sort("street_index"),
           "days": pl.read_parquet(gdir / "days.parquet").sort("day_index"),
           "X": np.load(gdir / "X.npy"), "adj": np.load(gdir / "graph_static.npz")["adjacency"],
           "targets_area": np.load(gdir / "targets_area.npy")}
    device = torch.device("cpu")
    wd, preds, val_days, test_days, y_val, y_test = _train_street(geo, device)
    rdir = out / "results" / "street"
    rdir.mkdir(parents=True, exist_ok=True)

    raw = geo["X"][..., 0].astype(np.float64)
    ewm_val = EWM30Baseline().predict(raw, val_days)
    ewm_test = EWM30Baseline().predict(raw, test_days)
    ens_test = np.mean([p for _, p in preds.values()], axis=0)
    ens_val = np.mean([p for p, _ in preds.values()], axis=0)
    ones = np.ones(geo["X"].shape[1])
    metrics = {"street": {
        "gat_ensemble": evaluate(ens_test, y_test, ones),
        "ewm30": evaluate(ewm_test, y_test, ones),
        "gat_vs_ewm30": paired_delta(ens_test, ewm_test, y_test, ones),
    }}
    # Coverage-matched broadcast: same street-event universe on both sides.
    area = geo["streets"]["area"].to_numpy() - 1

    def to_area(p):
        out = np.zeros((p.shape[0], N_AREAS))
        np.add.at(out.T, area, p.T)
        return out

    agg_val, agg_test = to_area(ens_val), to_area(ens_test)
    targets = geo["targets_area"].astype(np.float64)
    ewm_area_val = EWM30Baseline().predict(targets, val_days)
    ewm_area_test = EWM30Baseline().predict(targets, test_days)
    scale = targets[val_days].sum() / max(agg_val.sum(), 1e-9)
    area_km2_area = pl.read_parquet(out / "silver" / "areas.parquet").sort("area")["area_km2"].to_numpy()
    metrics["broadcast"] = {
        "universe": "events with a recognized street, modal train-only street->area mapping",
        "scaling_factor_val_beststate": float(scale),
        "gat_summed_scaled": evaluate(agg_test * scale, targets[test_days], area_km2_area),
        "area_ewm30": evaluate(ewm_area_test, targets[test_days], area_km2_area),
    }
    metrics["broadcast"]["gat_vs_area_ewm30"] = paired_delta(
        agg_test * scale, ewm_area_test, targets[test_days], area_km2_area)

    write_json(rdir / "metrics.json", metrics)
    write_report(out, geo, metrics, args)
    log.info("street model done: GAT PAI@5%% %.3f vs EWM %.3f",
             metrics["street"]["gat_ensemble"].get("pai@5%"),
             metrics["street"]["ewm30"].get("pai@5%"))


def write_report(out: Path, geo, metrics, args) -> None:
    rdir = out / "reports" / "street"
    rdir.mkdir(parents=True, exist_ok=True)
    m, b = metrics["street"], metrics["broadcast"]
    lines = ["# Street layer (H3-style point events, street granularity)", "",
             f"{geo['manifest']['n_streets']} streets (>= {geo['manifest']['min_train_events']} "
             "train events) from crime_events_geo.parquet (Gold "
             f"`{geo['manifest']['gold_version']}`). Street PAI uses uniform per-street "
             "weights (documented approximation).", "",
             "| street-level next-day | PAI@5% | hit@5% | MAE |", "|---|---:|---:|---:|"]
    for name in ("gat_ensemble", "ewm30"):
        r = m[name]
        lines.append(f"| {name} | {r.get('pai@5%')} | {r.get('hit@5%')} | {r.get('mae'):.3f} |")
    c = m["gat_vs_ewm30"]
    lines += ["", f"GAT vs EWM-30: ΔPAI@5% {c['delta']:+.3f} (CI {c['ci95'][0]:+.3f}"
                  f"..{c['ci95'][1]:+.3f})", "",
              "Coverage-matched broadcast to community areas:", "",
              f"- gat_summed_scaled: PAI@5% {b['gat_summed_scaled'].get('pai@5%')}, "
              f"MAE {b['gat_summed_scaled'].get('mae'):.3f}",
              f"- area_ewm30: PAI@5% {b['area_ewm30'].get('pai@5%')}, "
              f"MAE {b['area_ewm30'].get('mae'):.3f}"]
    d = b["gat_vs_area_ewm30"]
    lines += ["", f"broadcast ΔPAI@5% {d['delta']:+.3f} (CI {d['ci95'][0]:+.3f}..{d['ci95'][1]:+.3f})",
              "Exploratory; single split; uniform street weights; minimal §6.6 v1 "
              "(segment embeddings from history only; no road-geometry adjacency, no GATv2 "
              "residual stack — future iterations)."]
    (rdir / "report.md").write_text("\n".join(lines) + "\n")

    section = [SECTION_BEGIN, "## Street layer: street-granularity training (separate experiment)", "",
               f"Detail: `reports/street/report.md`, metrics: `results/street/`. "
               f"{geo['manifest']['n_streets']} streets, train-only modal street->area mapping, "
               "uniform street weights.", "",
               f"- street GAT: PAI@5% {m['gat_ensemble'].get('pai@5%')} vs street EWM-30 "
               f"{m['ewm30'].get('pai@5%')} (Δ {m['gat_vs_ewm30']['delta']:+.3f})",
               f"- broadcast (coverage-matched): {b['gat_summed_scaled'].get('pai@5%')} vs area "
               f"EWM-30 {b['area_ewm30'].get('pai@5%')} "
               f"(Δ {b['gat_vs_area_ewm30']['delta']:+.3f})",
               SECTION_END]
    final = out / "reports" / "hetero_graph" / "report.md"
    final.parent.mkdir(parents=True, exist_ok=True)
    body = final.read_text() if final.exists() else ""
    pattern = re.compile(re.escape(SECTION_BEGIN) + r".*?" + re.escape(SECTION_END), re.DOTALL)
    block = "\n".join(section) + "\n"
    body = pattern.sub(block, body) if pattern.search(body) else \
        body.rstrip("\n") + "\n\n" + block
    final.write_text(body)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/chicago")
    p.add_argument("--stage", choices=["build", "model", "all"], default="all")
    p.add_argument("--min-train-events", type=int, default=MIN_TRAIN_EVENTS)
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = Path(args.out).resolve()
    if args.stage in ("build", "all"):
        build(out, args.min_train_events)
    if args.stage in ("model", "all"):
        model_stage(out, args)


if __name__ == "__main__":
    main()
