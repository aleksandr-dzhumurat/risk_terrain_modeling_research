"""Public Chicago area/POI relational graph, docs/chicago_graph_mermaid_diagrams.md §4.

No people or individual rides. All dynamic inputs precede the forecast day.
CLI: --stage build|model|all; model runs LightGBM in a separate process before torch.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
from pipelines.chicago.constants import FEATURE_SUFFIXES, N_AREAS, POI_KEYS
from pipelines.chicago.geography import adjacency
from research.chicago.evaluation import day_hits

REPO_ROOT = Path(__file__).resolve().parents[2]

log = logging.getLogger("chicago_graph")


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def feature_names(mt):
    # Whitelist prevents observed same-day counts and targets leaking into inputs.
    names = ["area_km2", "is_weekend", "is_holiday", "doy_sin", "doy_cos"]
    names += [f"dow_{i}" for i in range(1, 8)] + [f"month_{i}" for i in range(1, 13)]
    names += [f"{s}_{suffix}" for s in ("crime_count", "rideshare_pickups",
              "rideshare_dropoffs", "taxi_pickups", "taxi_dropoffs") for suffix in FEATURE_SUFFIXES]
    names += [f"poi_{c}" for c in POI_KEYS] + ["poi_total_per_km2"]
    missing = set(names) - set(mt.columns)
    if missing:
        raise ValueError(f"missing Gold features: {sorted(missing)}; rebuild poi and gold first")
    return names


def validate_grid(mt, areas):
    expected = list(range(1, N_AREAS + 1))
    if areas["area"].to_list() != expected:
        raise ValueError("expected area IDs 1..77")
    days = mt["day"].unique().sort().to_list()
    if not days or days != [days[0] + dt.timedelta(days=i) for i in range(len(days))]:
        raise ValueError("Gold days must be contiguous")
    if mt.height != len(days) * N_AREAS or mt.unique(["day", "area"]).height != mt.height:
        raise ValueError("Gold must have one row per (day, area)")
    if mt["area"].unique().sort().to_list() != expected:
        raise ValueError("Gold area IDs differ from node IDs")
    splits = mt.group_by("day").agg(n=pl.col("split").n_unique())
    if splits["n"].max() != 1:
        raise ValueError("split must be consistent across areas on each day")
    return days


def od_windows(od, rides, days, top_k=8):
    """Observed OD counts only, [t-window,t), with explicit incomplete disclosure.

    Absent pairs are not claimed to be true zeros. Edges describe published flows;
    source/pair observation counts document missingness separately.
    """
    day_index = {d: i for i, d in enumerate(days)}
    outputs = []
    node_features = {}
    for source in ("rideshare", "taxi"):
        raw = np.zeros((len(days), N_AREAS, N_AREAS), np.float64)
        observed = np.zeros_like(raw, dtype=np.int32)
        rows = od.filter(pl.col("source") == source)
        rows = rows.filter(pl.col("day").is_between(days[0], days[-1]))
        if rows.filter((pl.col("trips") < 0) | ~pl.col("origin").is_between(1, N_AREAS) |
                       ~pl.col("destination").is_between(1, N_AREAS)).height:
            raise ValueError("invalid OD counts or area IDs")
        if rows.unique(["day", "origin", "destination"]).height != rows.height:
            raise ValueError("duplicate OD keys")
        di = np.array([day_index[d] for d in rows["day"].to_list()], dtype=int)
        origin = rows["origin"].to_numpy() - 1
        dest = rows["destination"].to_numpy() - 1
        raw[di, origin, dest] = rows["trips"].to_numpy()
        observed[di, origin, dest] = 1
        cov = np.zeros(len(days), np.int32)
        for d in rides.filter(pl.col("source") == source)["day"].unique().to_list():
            if d in day_index:
                cov[day_index[d]] = 1
        cs = np.concatenate([np.zeros_like(raw[:1]), np.cumsum(raw, axis=0)])
        obs = np.concatenate([np.zeros_like(observed[:1]), np.cumsum(observed, axis=0)])
        cc = np.r_[0, np.cumsum(cov)]
        windows, pair_days, source_days = {}, {}, {}
        ti = np.arange(len(days))
        for w in (7, 28):
            lo = np.maximum(0, ti - w)
            windows[w] = cs[ti] - cs[lo]
            pair_days[w] = obs[ti] - obs[lo]
            source_days[w] = cc[ti] - cc[lo]
            for direction, axis in (("out", 2), ("in", 1)):
                counts = windows[w].sum(axis)
                values = counts.copy()
                values[source_days[w] == 0] = np.nan
                values[pair_days[w].sum(axis) == 0] = np.nan
                node_features[f"od_{source}_{direction}_sum{w}_past"] = values
        for t, day in enumerate(days):
            # Stable top-k by observed 28d volume, IDs break ties; no intra-area edges.
            flow = windows[28][t].copy()
            np.fill_diagonal(flow, 0)
            for a in range(N_AREAS):
                order = np.argsort(-flow[a], kind="stable")[:top_k]
                for b in order:
                    if flow[a, b] < 10:
                        continue
                    outputs.append((day, a + 1, int(b) + 1, source, float(windows[7][t, a, b]),
                        float(flow[a, b]), int(pair_days[7][t, a, b]), int(pair_days[28][t, a, b]),
                        int(source_days[7][t]), int(source_days[28][t]), "partial"))
    edges = pl.DataFrame(outputs, schema={"asof_day": pl.Date, "src_area_id": pl.Int64,
        "dst_area_id": pl.Int64, "source": pl.String, "flow_7d": pl.Float64, "flow_28d": pl.Float64,
        "observed_pair_days_7d": pl.Int64, "observed_pair_days_28d": pl.Int64,
        "observed_source_days_7d": pl.Int64, "observed_source_days_28d": pl.Int64,
        "coverage_status": pl.String}, orient="row")
    return edges, node_features


def build(out, with_od=False):
    sdir, gdir = out / "silver", out / "graph"
    gdir.mkdir(parents=True, exist_ok=True)
    areas = pl.read_parquet(sdir / "areas.parquet").sort("area")
    mt = pl.read_parquet(out / "gold/model_table.parquet").sort("day", "area")
    days = validate_grid(mt, areas)
    names = feature_names(mt)
    poi = pl.read_parquet(sdir / "poi_area.parquet").sort("area")
    objects = pl.read_parquet(sdir / "poi_objects.parquet")
    if objects.filter(~pl.col("area").is_between(1, N_AREAS)).height:
        raise ValueError("invalid POI assignments; run uv run -m pipelines.chicago.etl --stage poi, then gold")
    if poi["poi_total"].sum() != objects.height:
        raise ValueError("POI totals do not reconcile")
    for c in POI_KEYS:
        if poi[f"poi_{c}"].sum() != objects.filter(pl.col("category") == c).height:
            raise ValueError(f"POI category total mismatch: {c}")
        if not np.array_equal(mt[f"poi_{c}"].to_numpy().reshape(-1, N_AREAS),
                              np.broadcast_to(poi[f"poi_{c}"].to_numpy(), (len(days), N_AREAS))):
            raise ValueError("Gold POI values are stale; rebuild gold")
    area_nodes = areas.rename({"area": "area_id"}).join(
        poi.select("area", *[f"poi_{c}" for c in POI_KEYS]).rename({"area": "area_id"}), on="area_id")
    area_nodes.write_parquet(gdir / "area_nodes.parquet")
    node_rows = [{"node_index": i, "node_type": "area", "node_id": str(i + 1)} for i in range(N_AREAS)]
    node_rows += [{"node_index": N_AREAS + i, "node_type": "poi_category", "node_id": c}
                  for i, c in enumerate(POI_KEYS)]
    pl.DataFrame(node_rows).write_parquet(gdir / "node_index.parquet")
    pl.DataFrame({"poi_category_id": list(range(len(POI_KEYS))), "category": list(POI_KEYS)}).write_parquet(
        gdir / "poi_category_nodes.parquet")
    # Only train categories; optional crime-type edges are deliberately not instantiated.
    train_days = mt.filter(pl.col("split") == "train")["day"].unique()
    crime_types = (pl.read_parquet(sdir / "crime_events.parquet")
                   .filter(pl.col("event_date").is_in(train_days.implode()))
                   ["primary_type"].drop_nulls().unique().sort().to_list())
    pl.DataFrame({"crime_type_id": range(len(crime_types)), "primary_type": crime_types}).write_parquet(
        gdir / "crime_type_index.parquet")
    adj = adjacency(json.loads((out / "bronze/boundaries/community_areas.json").read_text()))
    adj.write_parquet(gdir / "area_adj_edges.parquet")
    rows = []
    for row in poi.iter_rows(named=True):
        for i, c in enumerate(POI_KEYS):
            count = int(row[f"poi_{c}"])
            if count > 0:
                rows.append({"area_id": row["area"], "poi_category_id": i, "poi_count": count,
                    "poi_density": count / row["area_km2"], "weight": float(np.log1p(count))})
    edges = pl.DataFrame(rows, schema={"area_id": pl.Int64, "poi_category_id": pl.Int64,
        "poi_count": pl.Int64, "poi_density": pl.Float64, "weight": pl.Float64})
    edges.write_parquet(gdir / "area_poi_edges.parquet")
    adj.select(src_node=pl.col("src_area_id") - 1, dst_node=pl.col("dst_area_id") - 1).write_parquet(
        gdir / "edge_index_adj.parquet")
    adj.select("boundary_relation").write_parquet(gdir / "edge_attr_adj.parquet")
    edges.select(src_node=pl.col("area_id") - 1,
                 dst_node=pl.col("poi_category_id") + N_AREAS).write_parquet(gdir / "edge_index_poi.parquet")
    edges.select("poi_count", "poi_density", "weight").write_parquet(gdir / "edge_attr_poi.parquet")
    features = mt.select(pl.col("area").alias("area_id"), "day", "split", *names)
    # Past coverage is explicit per area/side. Missing disclosures remain missing, not zeros.
    rides = pl.read_parquet(sdir / "rides_area_day.parquet")
    coverage_names = []
    for source in ("rideshare", "taxi"):
        for side in ("pickup", "dropoff"):
            col = f"{source}_{side}_observed_lag1"
            cov = (rides.filter((pl.col("source") == source) & (pl.col("side") == side))
                .select(pl.col("area").alias("area_id"),
                        (pl.col("day") + dt.timedelta(days=1)).alias("day"))
                .unique().with_columns(pl.lit(True).alias(col)))
            features = features.join(cov, on=["area_id", "day"], how="left").with_columns(pl.col(col).fill_null(False))
            coverage_names.append(col)
    features = features.sort("day", "area_id")
    if with_od:
        od_edges, od_features = od_windows(pl.read_parquet(sdir / "od_area_day.parquet"), rides, days)
        od_edges.write_parquet(gdir / "area_od_edges_day.parquet")
        for name, values in od_features.items():
            features = features.with_columns(pl.Series(name, values.reshape(-1)))
        coverage_names += list(od_features)
    else:
        (gdir / "area_od_edges_day.parquet").unlink(missing_ok=True)
    features.write_parquet(gdir / "area_day_features.parquet")
    mt.select(pl.col("area").alias("area_id"), "day", "target_crime_count", "split").write_parquet(
        gdir / "labels_area_day.parquet")
    schema = {"version": 1, "forecast": "crime count on day t; dynamic inputs strictly before t",
        "area_ids": list(range(1, N_AREAS + 1)), "poi_categories": list(POI_KEYS),
        "features": names + coverage_names, "relations": ["adjacent", "has_poi", "poi_in_area"],
        "adjacency": "positive shared polygon boundary; symmetric directed edges, no self loops",
        "poi_weight": "log1p(count), row normalized separately in each direction",
        "crime_types": "train vocabulary only; no crime-type edges in minimal model",
        "coverage": "lagged observed aggregate flag, NOT a guarantee of disclosure completeness",
        "with_od": with_od,
        "od": "optional published OD graph; separate source/7d/28d relations; top-8 outgoing, >=10 published trips/28d; no self loops; all windows exclude t",
        "osm": "current snapshot; historical infrastructure look-ahead; no-POI evaluation required"}
    write_json(gdir / "graph_schema.json", schema)
    sources = [out / p for p in ("silver/areas.parquet", "silver/poi_objects.parquet", "silver/poi_area.parquet",
        "silver/crime_events.parquet", "silver/rides_area_day.parquet", "gold/model_table.parquet",
        "bronze/boundaries/community_areas.json", "bronze/osm/poi.geojson", "metadata/run_manifest.json")]
    if with_od:
        sources.append(sdir / "od_area_day.parquet")
    write_json(gdir / "graph_build_manifest.json", {
        "built_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "forecast_days": [str(days[0]), str(days[-1])], "static_asof": "OSM current snapshot, not historical",
        "sources": {str(p.relative_to(out)): digest(p) for p in sources if p.exists()},
        "artifacts": {p.name: digest(p) for p in sorted([*gdir.glob("*.parquet"), gdir / "graph_schema.json"])},
        "adj_directed_edges": adj.height, "poi_edges": edges.height,
        "poi_objects": objects.height, "code_sha256": digest(Path(__file__)),
        "etl_code_sha256": digest(REPO_ROOT / "pipelines/chicago/etl.py"),
        "data_helpers_sha256": {name: digest(REPO_ROOT / name) for name in (
            "pipelines/chicago/constants.py", "pipelines/chicago/geography.py",
            "pipelines/chicago/io.py", "pipelines/chicago/socrata.py",
            "pipelines/chicago/versions.py")}})
    log.info("graph built: %d areas, %d adjacency edges, %d POI edges", N_AREAS, adj.height, edges.height)


def load_data(out):
    gdir = out / "graph"
    manifest = json.loads((gdir / "graph_build_manifest.json").read_text())
    for name, checksum in manifest["artifacts"].items():
        if digest(gdir / name) != checksum:
            raise ValueError(f"graph artifact changed: {name}; rebuild graph")
    for name, checksum in manifest["sources"].items():
        if digest(out / name) != checksum:
            raise ValueError(f"source changed: {name}; rebuild graph")
    schema = json.loads((gdir / "graph_schema.json").read_text())
    f = pl.read_parquet(gdir / "area_day_features.parquet").sort("day", "area_id")
    labels = pl.read_parquet(gdir / "labels_area_day.parquet").sort("day", "area_id")
    if not f.select("day", "area_id", "split").equals(labels.select("day", "area_id", "split")):
        raise ValueError("feature/label keys differ")
    names = schema["features"]
    x = f.select(names).to_numpy().astype(np.float64).reshape(-1, N_AREAS, len(names))
    y = labels["target_crime_count"].to_numpy().astype(np.float64).reshape(-1, N_AREAS)
    splits = np.array(f["split"].to_list()).reshape(-1, N_AREAS)[:, 0]
    masks = {s: splits == s for s in ("train", "validation", "test")}
    if not all(m.any() for m in masks.values()):
        raise ValueError("requires train/validation/test days")
    if not (np.flatnonzero(masks["train"])[-1] < np.flatnonzero(masks["validation"])[0] and
            np.flatnonzero(masks["validation"])[-1] < np.flatnonzero(masks["test"])[0]):
        raise ValueError("train/validation/test must be chronological")
    area = pl.read_parquet(gdir / "area_nodes.parquet").sort("area_id")["area_km2"].to_numpy()
    return f, names, x, y, masks, area


def prepare(x, names, masks, hidden=(), no_poi=False):
    x = x.copy()
    if no_poi:
        keep = [i for i, n in enumerate(names) if not n.startswith("poi_")]
        names, x = [names[i] for i in keep], x[..., keep]
    crime_idx = [i for i, n in enumerate(names) if n.startswith("crime_count_")]
    for a in hidden:
        x[:, a, crime_idx] = np.nan  # entire history unavailable, including validation/test
    seen = np.ones(N_AREAS, bool)
    seen[list(hidden)] = False
    # Train-seen rows only for every normalization parameter and imputation statistic.
    fit = x[masks["train"]][:, seen].reshape(-1, x.shape[-1])
    finite = np.isfinite(fit)
    mean = np.where(finite, fit, 0).sum(0) / np.maximum(finite.sum(0), 1)
    var = np.where(finite, (fit - mean) ** 2, 0).sum(0) / np.maximum(finite.sum(0), 1)
    std = np.maximum(np.sqrt(var), 1e-6)
    missing = ~np.isfinite(x)
    z = np.where(missing, 0, (x - mean) / std)
    # Identical standardized inputs + missing flags for LightGBM, MLP, and GNN.
    z = np.concatenate([np.clip(z, -20, 20), missing.astype(float)], axis=-1).astype(np.float32)
    return z, seen, {"features": names, "mean": mean.tolist(), "std": std.tolist(), "missing_flags": True}


def metric(pred, y, area, budget=.05):
    hits, share = day_hits(pred, y, area, budget)
    valid = y.sum(1) > 0
    if not valid.any():
        raise ValueError("no test events")
    hit = float(hits.sum() / y.sum())
    return {"hit": hit, "pai": hit / float(share[valid].mean()),
            "selected_share": float(share[valid].mean())}


def paired_ci(pred, ref, y, area, resamples=10000):
    h, s = day_hits(pred, y, area, .05)
    hr, sr = day_hits(ref, y, area, .05)
    valid = y.sum(1) > 0
    h, s, hr, sr, total = h[valid], s[valid], hr[valid], sr[valid], y.sum(1)[valid]
    rng = np.random.default_rng(0)
    diffs = []
    for lo in range(0, resamples, 250):
        idx = rng.integers(0, len(total), (min(250, resamples - lo), len(total)))
        denominator = total[idx].sum(1)
        diffs.extend((h[idx].sum(1) / denominator / s[idx].mean(1) -
                      hr[idx].sum(1) / denominator / sr[idx].mean(1)).tolist())
    return {"delta": metric(pred, y, area)["pai"] - metric(ref, y, area)["pai"],
            "ci95": np.percentile(diffs, [2.5, 97.5]).tolist()}


def protocols():
    # Predeclared random area holdout (not selected using labels). All history hidden.
    hidden = sorted(np.random.default_rng(42).choice(N_AREAS, 16, replace=False).tolist())
    return {"full": [], "spatial_holdout": hidden}


def save_predictions(path, f, mask, y, pred):
    keys = f.filter(pl.col("split") == "test").select("day", "area_id")
    assert pred.shape == y[mask].shape
    keys.with_columns(pl.Series("y", y[mask].reshape(-1)),
                      pl.Series("pred", pred.reshape(-1))).write_parquet(path)


def tabular(args):
    import lightgbm as lgb
    out = Path(args.out).resolve()
    f, names, x, y, masks, area = load_data(out)
    for protocol, hidden in protocols().items():
        rdir = out / "results/hetero_graph" / protocol
        rdir.mkdir(parents=True, exist_ok=True)
        # Remove only outputs owned by this pipeline, so a different variant/seed
        # configuration cannot silently contaminate a subsequent report.
        for pattern in ("pred_*.parquet", "*_seed*.pt", "od_rewire_audit.json"):
            for old in rdir.glob(pattern):
                old.unlink()
        for no_poi in (False, True):
            z, seen, norm = prepare(x, names, masks, hidden, no_poi)
            suffix = "no_poi" if no_poi else "matched"
            train_x, train_y = z[masks["train"]][:, seen], y[masks["train"]][:, seen]
            val_x, val_y = z[masks["validation"]][:, seen], y[masks["validation"]][:, seen]
            dtr = lgb.Dataset(train_x.reshape(-1, z.shape[-1]), train_y.reshape(-1))
            dva = lgb.Dataset(val_x.reshape(-1, z.shape[-1]), val_y.reshape(-1), reference=dtr)
            def feval(p, _):
                return "pai5", metric(p.reshape(val_y.shape), val_y, area[seen])["pai"], True
            m = lgb.train({"objective": "poisson", "metric": "None", "verbosity": -1,
                "num_threads": 2, "seed": 0, "deterministic": True, "force_col_wise": True,
                "learning_rate": .05, "num_leaves": 31, "min_data_in_leaf": 100, "lambda_l2": 1},
                dtr, num_boost_round=args.boost_rounds, valid_sets=[dva], feval=feval,
                callbacks=[lgb.early_stopping(30, verbose=False)])
            p = m.predict(z[masks["test"]].reshape(-1, z.shape[-1])).reshape(-1, N_AREAS)
            save_predictions(rdir / f"pred_lgb_{suffix}.parquet", f, masks["test"], y, p)
            m.save_model(str(rdir / f"lgb_{suffix}.txt"))
            write_json(rdir / f"lgb_{suffix}_config.json", {"normalization": norm,
                "best_iteration": m.best_iteration, "heldout_area_ids": [a + 1 for a in hidden]})
            log.info("%s LightGBM %s best iteration %d", protocol, suffix, m.best_iteration)


def relation_matrices(out):
    adj = np.zeros((N_AREAS, N_AREAS), np.float32)
    for src, dst, _ in pl.read_parquet(out / "graph/area_adj_edges.parquet").iter_rows():
        adj[dst - 1, src - 1] = 1
    ap = np.zeros((N_AREAS, len(POI_KEYS)), np.float32)
    for r in pl.read_parquet(out / "graph/area_poi_edges.parquet").iter_rows(named=True):
        ap[r["area_id"] - 1, r["poi_category_id"]] = r["weight"]
    def norm(a):
        return a / np.maximum(a.sum(1, keepdims=True), 1e-9)
    return norm(adj), norm(ap), norm(ap.T)


def rewire_od(weights, rng):
    """Directed double-edge swaps preserve every node's in/out degree.

    Both windows travel together; swap only equal 7d-availability classes so degrees
    are preserved in both windows. Weights remain attached to their matrix row.
    """
    result = weights.copy()
    src, dst = np.nonzero(weights[1] > 0)
    dst = dst.copy()
    support = weights[1] > 0
    values = weights[:, src, dst].copy()
    successes = 0
    if len(src) < 2:
        return result, successes
    for _ in range(20 * len(src)):
        i, j = rng.integers(0, len(src), 2)
        a, b, u, v = src[i], src[j], dst[i], dst[j]
        if a == b or u == v or a == v or b == u or support[a, v] or support[b, u]:
            continue
        if (values[0, i] > 0) != (values[0, j] > 0):
            continue
        support[a, u] = support[b, v] = False
        support[a, v] = support[b, u] = True
        dst[i], dst[j] = v, u
        successes += 1
        if successes >= len(src):
            break
    result[:] = 0
    result[:, src, dst] = values
    return result, successes


def dynamic_matrices(out, days):
    schema = json.loads((out / "graph/graph_schema.json").read_text())
    if not schema["with_od"]:
        return None, None, None
    edges = pl.read_parquet(out / "graph/area_od_edges_day.parquet")
    di = {d: i for i, d in enumerate(days)}
    weights = np.zeros((len(days), 4, N_AREAS, N_AREAS), np.float32)
    for i, source in enumerate(("rideshare", "taxi")):
        sub = edges.filter(pl.col("source") == source)
        t = np.array([di[d] for d in sub["asof_day"].to_list()], dtype=int)
        a, b = sub["src_area_id"].to_numpy() - 1, sub["dst_area_id"].to_numpy() - 1
        for j, w in enumerate((7, 28)):
            # Target receives past messages from the origin of its incoming trips.
            weights[t, 2*i+j, b, a] = np.log1p(sub[f"flow_{w}d"].to_numpy())
    shuffled = weights.copy()
    rng = np.random.default_rng(123)
    counts = []
    for t in range(len(days)):
        for i in (0, 2):
            shuffled[t, i:i+2], n = rewire_od(weights[t, i:i+2], rng)
            counts.append(n)
    # Preserve degrees before normalization, including the sparse 7-day support.
    if not (np.array_equal((weights > 0).sum(-1), (shuffled > 0).sum(-1)) and
            np.array_equal((weights > 0).sum(-2), (shuffled > 0).sum(-2))):
        raise ValueError("OD rewiring failed degree preservation")
    stats = {"seed": 123, "successful_swaps": int(sum(counts)),
             "changed_weights": int(np.count_nonzero(weights != shuffled)),
             "degree_preservation": "every node, source, day and window; weighted strengths not preserved"}
    def normalize(w):
        return w / np.maximum(w.sum(-1, keepdims=True), 1e-9)
    return normalize(weights), normalize(shuffled), stats


def neural(args):
    import torch
    from torch import nn
    torch.set_num_threads(2)
    out = Path(args.out).resolve()
    f, names, x, y, masks, area = load_data(out)
    adj, ap, pa = relation_matrices(out)
    od, shuffled_od, rewire_stats = dynamic_matrices(out, f["day"].unique().sort().to_list())
    od_t = torch.from_numpy(od) if od is not None else None
    shuffled_t = torch.from_numpy(shuffled_od) if shuffled_od is not None else None

    class RelationalEncoder(nn.Module):
        """Two-way area/POI message passing and an independent adjacency relation."""
        def __init__(self, size, use_adj, use_poi, use_od):
            super().__init__()
            self.input = nn.Linear(size, args.hidden_dim)
            self.poi_embedding = nn.Parameter(torch.randn(len(POI_KEYS), args.hidden_dim) * .05)
            self.adj_map = nn.Linear(args.hidden_dim, args.hidden_dim, bias=False)
            self.to_poi = nn.Linear(args.hidden_dim, args.hidden_dim, bias=False)
            self.from_poi = nn.Linear(args.hidden_dim, args.hidden_dim, bias=False)
            self.od_maps = nn.ModuleList([nn.Linear(args.hidden_dim, args.hidden_dim, bias=False) for _ in range(4)])
            self.output = nn.Sequential(nn.Linear(args.hidden_dim, args.hidden_dim), nn.ReLU(),
                                        nn.Linear(args.hidden_dim, 1))
            self.use_adj, self.use_poi = use_adj, use_poi
            self.use_od = use_od
            self.register_buffer("adj", torch.from_numpy(adj))
            self.register_buffer("ap", torch.from_numpy(ap))
            self.register_buffer("pa", torch.from_numpy(pa))
        def forward(self, z, flows=None):
            h = torch.relu(self.input(z))
            result = h
            if self.use_adj:
                result = result + self.adj_map(self.adj @ h)
            if self.use_poi:
                p = torch.relu(self.poi_embedding + self.to_poi(self.pa @ h))
                result = result + self.from_poi(self.ap @ p)
            if self.use_od and flows is not None:
                for i, layer in enumerate(self.od_maps):
                    result = result + layer(flows[:, i] @ h) / 4
            return torch.nn.functional.softplus(self.output(torch.relu(result)).squeeze(-1)) + 1e-6

    variants = {"gnn": (True, True, False, True), "no_poi_edges": (True, False, False, True),
                "no_adjacency": (False, True, False, True), "node_features": (False, False, False, False),
                "no_poi": (True, False, True, True)}
    if od is not None:
        variants.update(no_od=(True, True, False, False), shuffled_od=(True, True, False, True))
    for protocol, hidden in protocols().items():
        rdir = out / "results/hetero_graph" / protocol
        if rewire_stats is not None:
            write_json(rdir / "od_rewire_audit.json", rewire_stats)
        for variant, (use_adj, use_poi, no_poi, use_od) in variants.items():
            flows_t = shuffled_t if variant == "shuffled_od" else od_t
            z, seen, norm = prepare(x, names, masks, hidden, no_poi)
            xt = torch.from_numpy(z)
            yt = torch.from_numpy(y.astype(np.float32))
            seen_t = torch.from_numpy(seen)
            ensemble = []
            for seed in args.seeds:
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                model = RelationalEncoder(z.shape[-1], use_adj, use_poi, use_od and od is not None)
                opt = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.001)
                best, best_epoch, best_state = -np.inf, 0, None
                tr = np.flatnonzero(masks["train"])
                for epoch in range(args.epochs):
                    model.train()
                    order = rng.permutation(tr)
                    for lo in range(0, len(order), 32):
                        batch = order[lo:lo + 32]
                        pred = model(xt[batch], flows_t[batch] if flows_t is not None else None)[:, seen_t]
                        loss = torch.nn.functional.poisson_nll_loss(pred, yt[batch][:, seen_t], log_input=False)
                        opt.zero_grad()
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
                        opt.step()
                    model.eval()
                    with torch.no_grad():
                        pv = model(xt[masks["validation"]], flows_t[masks["validation"]] if flows_t is not None else None).numpy()[:, seen]
                    val = metric(pv, y[masks["validation"]][:, seen], area[seen])["pai"]
                    if val > best:
                        best, best_epoch = val, epoch
                        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    elif epoch - best_epoch >= args.patience:
                        break
                model.load_state_dict(best_state)
                model.eval()
                with torch.no_grad():
                    p = model(xt[masks["test"]], flows_t[masks["test"]] if flows_t is not None else None).numpy()
                ensemble.append(p)
                torch.save({"state_dict": model.state_dict(), "normalization": norm,
                    "hidden_dim": args.hidden_dim, "variant": variant, "seed": seed,
                    "best_epoch": best_epoch + 1, "best_val_pai5": best,
                    "heldout_area_ids": [a + 1 for a in hidden]}, rdir / f"{variant}_seed{seed}.pt")
                save_predictions(rdir / f"pred_{variant}_seed{seed}.parquet", f, masks["test"], y, p)
                log.info("%s %s seed %d: epoch %d, val PAI %.3f", protocol, variant, seed, best_epoch + 1, best)
            save_predictions(rdir / f"pred_{variant}.parquet", f, masks["test"], y, np.mean(ensemble, axis=0))
    report(args)


def report(args):
    out = Path(args.out).resolve()
    f, names, x, y, masks, area = load_data(out)
    result = {}
    schema = json.loads((out / "graph/graph_schema.json").read_text())
    lines = ["# Chicago heterogeneous graph evaluation", "",
        "Public graph: 77 areas, five POI categories, shared-boundary adjacency. No person/ride IDs.",
        "Dynamic features strictly precede day t. Three-way split: 2023 train, 2024 validation, 2025 test.",
        "Primary: territorial PAI@5%, whole areas selected until the 5% budget is reached; actual area share reported.",
        "Graph, node-only MLP and LightGBM receive identical Gold features and train-only preprocessing.",
        "Primary neural estimate: mean raw predictions across seeds, then ranking. Per-seed predictions are saved.",
        "Paired day bootstrap: 10,000 resamples, seed 0, percentile 95% CI; comparisons exploratory.", ""]
    lines += [f"OD relations enabled: {schema['with_od']}. Published source-specific flows over [t−7,t) and [t−28,t); top-8 outgoing by 28-day volume (minimum 10 published trips), excluding self loops.", ""]
    for protocol, hidden in protocols().items():
        rdir = out / "results/hetero_graph" / protocol
        preds = {p.stem.removeprefix("pred_"): pl.read_parquet(p).sort("day", "area_id")["pred"].to_numpy().reshape(-1, N_AREAS)
                 for p in rdir.glob("pred_*.parquet") if "_seed" not in p.stem}
        preds["ewm30"] = x[masks["test"], :, names.index("crime_count_ewm30_past")]
        if protocol == "full":
            save_predictions(rdir / "pred_ewm30.parquet", f, masks["test"], y, preds["ewm30"])
        domains = {"all": np.arange(N_AREAS)} if not hidden else {
            "seen": np.array([a for a in range(N_AREAS) if a not in hidden]), "hidden": np.array(hidden)}
        for domain, ids in domains.items():
            key = f"{protocol}/{domain}"
            lines += [f"## {key}", "", "| Model | hit@5% | PAI@1% | PAI@5% | PAI@10% | actual area share@5% | Δ vs matched LGB (95% CI) |",
                      "|---|---:|---:|---:|---:|---:|---|"]
            yy, aa = y[masks["test"]][:, ids], area[ids]
            result[key] = {}
            for name, p in preds.items():
                if name == "ewm30" and domain == "hidden":
                    continue
                pp = p[:, ids]
                m = {f"{int(100*q)}%": metric(pp, yy, aa, q) for q in (.01, .05, .10)}
                ci = paired_ci(pp, preds["lgb_matched"][:, ids], yy, aa)
                result[key][name] = {"metrics": m, "vs_lgb_matched": ci,
                    "vs_ewm30": paired_ci(pp, preds["ewm30"][:, ids], yy, aa) if domain != "hidden" else None}
                c = ci["ci95"]
                lines.append(f"| {name} | {m['5%']['hit']:.4f} | {m['1%']['pai']:.3f} | {m['5%']['pai']:.3f} | "
                    f"{m['10%']['pai']:.3f} | {m['5%']['selected_share']:.4f} | {ci['delta']:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}] |")
            # No-POI graph has its own matched baseline to isolate infrastructure look-ahead.
            result[key]["no_poi_vs_lgb_no_poi"] = paired_ci(preds["no_poi"][:, ids], preds["lgb_no_poi"][:, ids], yy, aa)
            result[key]["graph_vs_ablations"] = {name: paired_ci(preds["gnn"][:, ids], preds[name][:, ids], yy, aa)
                for name in ("node_features", "no_poi_edges", "no_adjacency", "no_od", "shuffled_od") if name in preds}
            result[key]["per_seed"] = {p.stem.removeprefix("pred_"): metric(
                pl.read_parquet(p).sort("day", "area_id")["pred"].to_numpy().reshape(-1, N_AREAS)[:, ids], yy, aa)
                for p in sorted(rdir.glob("pred_*_seed*.parquet"))}
            lines += ["", "Graph minus ablation, PAI@5% (95% CI):", ""]
            for name, comparison in result[key]["graph_vs_ablations"].items():
                c = comparison["ci95"]
                lines.append(f"- {name}: {comparison['delta']:+.3f} [{c[0]:+.3f}, {c[1]:+.3f}]")
            lines += [""]
    lines += ["## Limits and scope", "",
        "- OSM is a current snapshot, not historical. `no_poi` removes POI inputs AND edges; `no_poi_edges` retains tabular POI inputs.",
        "- Spatial holdout: 16 area IDs sampled with seed 42 before fitting; all crime history masked, hidden labels excluded from training and validation selection.",
        "- Static graph is transductive: heldout-area geometry/POI and observed mobility may participate; heldout crime labels never do.",
        "- Bootstrap resamples individual days; serial dependence and multiple comparisons are not corrected. Results are exploratory.",
        "- Mobility disclosure flags indicate observed source/area/side aggregates, not guaranteed complete coverage; missing values stay missing until train-only imputation with flags.",
        "- Taxi is unavailable throughout train (2023). Taxi effects cannot be reliably learned from this split; missingness flags do not remove that limitation.",
        "- Optional OD extension uses published aggregate Silver counts. Unpublished pairs are not asserted to be true zero demand; edge weights represent observed, incomplete flows.",
        "- Rewired OD preserves each node's in/out degree by source/day/window with directed double-edge swaps, seed 123; weighted strengths are not preserved. Swap audits are saved.",
        "- Day nodes and crime-type edges are optional and not instantiated. Crime-type vocabulary is train-only.",
        "- Crimes are retrospective publications; strict operational publication-time replay is unavailable.",
        "- Earlier B5 results predate corrected POI assignment and must not be used as a matched comparator."]
    rdir = out / "reports/hetero_graph"
    write_json(rdir / "metrics.json", result)
    (rdir / "report.md").write_text("\n".join(lines) + "\n")
    write_json(rdir / "run_manifest.json", {"created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "arguments": vars(args), "protocols": {p: [a+1 for a in h] for p,h in protocols().items()},
        "graph_manifest_sha256": digest(out / "graph/graph_build_manifest.json"),
        "code_sha256": digest(Path(__file__)),
        "prediction_hashes": {str(p.relative_to(out)): digest(p) for p in sorted((out / "results/hetero_graph").rglob("pred_*.parquet"))}})
    log.info("report: %s", rdir / "report.md")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/chicago")
    p.add_argument("--stage", choices=["build", "model", "all", "tabular", "report"], default="all")
    p.add_argument("--with-od", action="store_true", help="include optional causal OD edges when building")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--hidden-dim", type=int, default=32)
    p.add_argument("--boost-rounds", type=int, default=500)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()
    if min(args.epochs, args.patience, args.hidden_dim, args.boost_rounds) <= 0:
        p.error("training limits must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("seeds must be unique")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    out = Path(args.out).resolve()
    if args.stage in ("build", "all"):
        build(out, args.with_od)
    if args.stage == "tabular":
        tabular(args)
    if args.stage in ("model", "all"):
        # Separate processes avoid LightGBM/torch OpenMP conflicts on macOS.
        subprocess.run([sys.executable, "-m", "research.chicago.graph", "--stage", "tabular", "--out", str(out),
                        "--boost-rounds", str(args.boost_rounds)], cwd=REPO_ROOT, check=True)
        neural(args)
    if args.stage == "report":
        report(args)


if __name__ == "__main__":
    main()
