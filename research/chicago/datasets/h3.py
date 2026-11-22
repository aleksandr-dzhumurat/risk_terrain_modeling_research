"""Build and verify the immutable H0 Chicago H3 research dataset (§6.5.1)."""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import h3
import numpy as np
import polars as pl
from shapely import make_valid
from shapely.geometry import shape

from pipelines.chicago.constants import POI_KEYS
from pipelines.chicago.geography import hex_area_mapping, hex_assign, load_geo
from pipelines.chicago.versions import validate_snapshot
from ..common import calendar_matrix, digest, evaluate, now, write_json
from .windows import WindowData, ewm_past

VERSION = "h3_res9_v1"
GOLD = "chicago_20261117_geo"
PILOT = "20261118T063619159719Z"
MIN_TYPE_EVENTS = 100  # Vocabulary cutoff, not the future category-architecture coverage gate.
OTHER = "other"
PRED_RTOL, PRED_ATOL, MAX_ABS_PRED_DELTA = 1.5e-3, 2e-5, 2e-3


def category_index(train_types):
    counts = train_types.drop_nulls().value_counts()
    return sorted(k for k, n in counts.iter_rows() if n >= MIN_TYPE_EVENTS and k.casefold() != OTHER) + [OTHER]


def build_crime(events, geo):
    days, hexes = geo["days"], geo["hexes"]
    if events["crime_id"].n_unique() != len(events):
        raise ValueError("duplicate crime IDs in pinned Gold")
    local = events.filter(pl.col("coordinates_available") & pl.col("area_from_point").is_not_null())
    local = local.with_columns(pl.Series("h3_cell", hex_assign(local["latitude"].to_numpy(),
                                                              local["longitude"].to_numpy(), 9)))
    local = local.join(days, left_on="event_date", right_on="day", how="left", validate="m:1")
    if local["day_index"].null_count():
        raise ValueError("localized event outside pinned day grid")
    train = local.filter(pl.col("split") == "train")
    support = (train.group_by("h3_cell").len().filter(pl.col("len") >= 30)["h3_cell"].sort())
    if support.to_list() != hexes["h3_cell"].to_list():
        raise ValueError("train-based hex support differs from pilot")
    used = local.join(hexes.select("h3_cell", "hex_index"), on="h3_cell", how="inner", validate="m:1")
    train_used = used.filter(pl.col("split") == "train")
    mapping = hex_area_mapping(train_used).sort("h3_cell")
    np.testing.assert_array_equal(mapping["area_from_point"].to_numpy(), hexes["area"].to_numpy())
    types = category_index(train_used["primary_type"])
    labels = used.with_columns(pl.when(pl.col("primary_type").is_in(types[:-1]))
                              .then(pl.col("primary_type")).otherwise(pl.lit(OTHER)).alias("type"))
    keys = labels.group_by("day_index", "hex_index", "type").len()
    typ = pl.DataFrame({"type": types, "type_index": np.arange(len(types))})
    keys = keys.join(typ, on="type", validate="m:1")
    y = np.zeros((len(days), len(hexes), len(types)), dtype=np.int32)
    y[tuple(keys[c].to_numpy() for c in ("day_index", "hex_index", "type_index"))] = keys["len"].to_numpy()
    total = y.sum(-1, dtype=np.int32)
    np.testing.assert_array_equal(total, geo["X"][..., 0])
    np.testing.assert_array_equal(total[days["split"].to_numpy() == "train"].sum(0), hexes["n_train_events"].to_numpy())
    if int(total.sum()) != len(used):
        raise ValueError("crime count reconciliation failed")
    period = days.select("day", "split")
    by_split = []
    type_coverage = []
    for split in ("train", "validation", "test"):
        date = period.filter(pl.col("split") == split)["day"].implode()
        raw = events.filter(pl.col("event_date").is_in(date))
        n_loc = local.filter(pl.col("split") == split).height
        n_used = used.filter(pl.col("split") == split).height
        by_split.append({"split": split, "gold_events": len(raw),
                         "no_coordinates": raw.filter(~pl.col("coordinates_available")).height,
                         "coordinates_without_area_match": len(raw) - n_loc - raw.filter(~pl.col("coordinates_available")).height,
                         "localized": n_loc, "outside_support": n_loc - n_used, "kept": n_used})
        a = y[days["split"].to_numpy() == split]
        for j, k in enumerate(types):
            b = a[..., j]
            type_coverage.append({"split": split, "type": k, "events": int(b.sum()),
                                  "active_hexes": int(b.any(axis=0).sum()), "positive_days": int(b.any(axis=1).sum()),
                                  "positive_hex_days": int(np.count_nonzero(b))})
    if sum(r["gold_events"] for r in by_split) != len(events):
        raise ValueError("Gold event outside pinned day grid")
    return total, y, typ, pl.DataFrame(by_split), pl.DataFrame(type_coverage)


def build_poi(collection, cells):
    idx = {c: i for i, c in enumerate(cells)}
    p = np.zeros((len(cells), len(POI_KEYS)), dtype=np.int32)
    qc = dict(raw_features=0, missing_key_or_group=0, duplicate=0, invalid_point=0, outside_support=0, kept=0)
    seen = set()
    for f in collection["features"]:
        qc["raw_features"] += 1
        props = f.get("properties") or {}
        key = props.get("osm_type"), props.get("osm_id")
        group = next((i for i, k in enumerate(POI_KEYS) if k in props), None)
        if None in key or group is None:
            qc["missing_key_or_group"] += 1
            continue
        if key in seen:
            qc["duplicate"] += 1
            continue
        seen.add(key)
        if f.get("geometry") is None:
            qc["invalid_point"] += 1
            continue
        geom = shape(f["geometry"])
        pt = geom if geom.geom_type == "Point" else make_valid(geom).representative_point()
        if pt.is_empty or not (-180 <= pt.x <= 180 and -90 <= pt.y <= 90):
            qc["invalid_point"] += 1
            continue
        cell = h3.latlng_to_cell(pt.y, pt.x, 9)
        if cell not in idx:
            qc["outside_support"] += 1
            continue
        p[idx[cell], group] += 1
        qc["kept"] += 1
    assert p.sum() == qc["kept"] and sum(v for k, v in qc.items() if k != "raw_features") == qc["raw_features"]
    qc["hexes_nonempty"] = int(p.any(axis=1).sum())
    qc["by_group"] = dict(zip(POI_KEYS, p.sum(axis=0).tolist()))
    return p, qc


def verify_parity(folder, out):
    """Re-evaluate legacy EWM and infer from saved pilot GRU/SAGE weights, without fitting."""
    import torch
    from ..h3_spatial import H3SAGE, support, torch_support
    from ..models.gru import SeqGRU

    pilot = out / "results/geo_h3_spatial" / PILOT
    m = json.loads((pilot / "manifest.json").read_text())
    ref = json.loads((pilot / "metrics.json").read_text())["arms"]
    x = np.load(folder / "crime_total.npy", allow_pickle=False)
    _, h = x.shape
    days = pl.read_parquet(folder / "days.parquet")
    hexes = pl.read_parquet(folder / "hex_index.parquet")
    area = hexes["area_km2"].to_numpy()
    # The archived index may have negligible cross-platform rounding in cell area.
    vm = pilot / "vm_inputs/hex_index.parquet"
    if digest(folder / "hex_index.parquet") != m["geo_manifest"]["artifacts"]["hex_index.parquet"]:
        if digest(vm) != m["geo_manifest"]["artifacts"]["hex_index.parquet"]:
            raise ValueError("archived pilot index hash mismatch")
        prior_hex = pl.read_parquet(vm).sort("hex_index")
        if not hexes.drop("area_km2").equals(prior_hex.drop("area_km2")):
            raise ValueError("pilot index mismatch")
        np.testing.assert_allclose(area, prior_hex["area_km2"].to_numpy(), rtol=0, atol=1e-11)
    static = np.column_stack((area, np.log1p(hexes["n_train_events"].to_numpy())))
    cal = calendar_matrix(days["day"].to_list())
    wd = WindowData(x[..., None], None, static, cal, x, days["split"].to_list(), window=28, area_km2=area)
    adj = np.zeros((h, h), np.float32)
    with np.load(folder / "h3_edges.npz") as e:
        adj[e["src"], e["dst"]] = 1
    device = torch.device("cpu")
    torch.set_num_threads(4)
    g = torch_support(support(adj), device)
    # The pilot passes float32 counts into the float64 EWM accumulator.
    ewm = ewm_past(x.astype(np.float32), 30)
    results = {}
    for name, cls in (("ewm30_legacy", None), ("gru", SeqGRU), ("sage_h3", H3SAGE)):
        model = None
        if cls:
            model = cls(wd.n_dynamic, wd.n_static, wd.n_cal, hidden=m["args"]["hidden"])
            model.load_state_dict(torch.load(pilot / name / "best.pt", weights_only=True, map_location=device))
            model.eval()
        results[name] = {}
        for split in ("validation", "test"):
            idx = wd.target_days(split)
            y = x[idx]
            saved = pl.read_parquet(pilot / name / f"{split}.parquet").sort("day_index", "hex_index")
            np.testing.assert_array_equal(saved["day_index"].to_numpy(), np.repeat(idx, h))
            np.testing.assert_array_equal(saved["hex_index"].to_numpy(), np.tile(np.arange(h), len(idx)))
            np.testing.assert_array_equal(saved["h3_cell"].to_numpy(), np.tile(hexes["h3_cell"].to_numpy(), len(idx)))
            np.testing.assert_array_equal(saved["y"].to_numpy(), y.ravel())
            if model is None:
                pred = ewm[idx]
            else:
                chunks = []
                with torch.inference_mode():
                    for lo in range(0, len(idx), 16):
                        b = wd.batch(idx[lo:lo + 16])
                        chunks.append(model(*(torch.from_numpy(b[k]) for k in ("dyn", "static", "cal")),
                                            graphs=g if cls is H3SAGE else None).numpy())
                pred = np.concatenate(chunks)
            before = saved["pred"].to_numpy().reshape(y.shape)
            error = float(np.max(np.abs(pred - before)))
            if model is None:
                np.testing.assert_allclose(pred, before, rtol=0, atol=1e-12)
            else:
                # CPU and CUDA recurrent kernels round differently. Require close
                # counts AND metric parity; input keys and targets still match exactly.
                np.testing.assert_allclose(pred, before, rtol=PRED_RTOL, atol=PRED_ATOL)
                if error > MAX_ABS_PRED_DELTA:
                    raise ValueError(f"pilot prediction drift too large: {name}/{split}: {error:.6g}")
            metric = evaluate(pred, y, area)
            delta = metric["pai@5%"] - ref[name][split]["pai@5%"]
            if abs(delta) > .0021:
                raise ValueError(f"pilot PAI changed: {name}/{split}: {delta:+.3f}")
            results[name][split] = {"pai": metric["pai@5%"], "pilot_pai": ref[name][split]["pai@5%"],
                                    "mae": metric["mae"], "max_prediction_abs_delta": error}
        print(f"Parity OK: {name}", flush=True)
    return {"cpu_cuda_prediction_tolerance": {"rtol": PRED_RTOL, "atol": PRED_ATOL,
                                              "max_abs_delta": MAX_ABS_PRED_DELTA},
            "max_allowed_pai_delta": .0021, "arms": results}


def verify(folder):
    meta = json.loads((folder / "manifest.json").read_text())
    for name, sha in meta["artifacts"].items():
        if digest(folder / name) != sha:
            raise ValueError(f"dataset artifact changed: {name}")
    return meta


def build(out):
    root = out / "research_h3"
    target = root / VERSION
    if target.exists():
        raise FileExistsError(f"immutable dataset already exists: {target} (use --verify)")
    root.mkdir(parents=True, exist_ok=True)
    geo = load_geo(out)
    gm = geo["manifest"]
    if (gm["gold_version"], gm["n_hexes"], gm["n_days"], gm["h3_res"], gm["min_train_events"]) != (GOLD, 2848, 1096, 9, 30):
        raise ValueError("wrong pinned geo universe")
    gd = out / "versions/gold" / GOLD
    validate_snapshot(gd)
    crime = gd / "data/crime_events_geo.parquet"
    poi = out / "bronze/osm/poi.geojson"
    crime_hash, poi_hash = digest(crime), digest(poi)
    if crime_hash != gm["sources"]["gold/crime_events_geo.parquet"]:
        raise ValueError("Gold crime hash does not match pilot geo build")
    cols = ["crime_id", "event_date", "primary_type", "area_from_point", "latitude", "longitude", "coordinates_available"]
    total, cats, typ, coverage, by_type = build_crime(pl.read_parquet(crime, columns=cols), geo)
    print(f"Aggregated {total.sum():,} crimes, {len(typ)} types including other", flush=True)
    cells = geo["hexes"]["h3_cell"].to_list()
    p, poi_qc = build_poi(json.loads(poi.read_text()), cells)
    if digest(poi) != poi_hash:
        raise ValueError("OSM snapshot changed during build")
    print(f"Aggregated {poi_qc['kept']:,} POI, {poi_qc['hexes_nonempty']:,} nonempty hexes", flush=True)
    index = {c: i for i, c in enumerate(cells)}
    edges = sorted((i, index[n]) for i, c in enumerate(cells) for n in h3.grid_disk(c, 1) if n != c and n in index)
    src, dst = np.asarray(edges, np.int32).T
    a, b = np.nonzero(geo["adj"])
    np.testing.assert_array_equal(src, a)
    np.testing.assert_array_equal(dst, b)
    with tempfile.TemporaryDirectory(prefix=f".{VERSION}.", dir=root) as work:
        folder = Path(work)
        for name in ("hex_index.parquet", "days.parquet"):
            source = out / "graph_geo" / name
            shutil.copyfile(source, folder / name)
            if digest(folder / name) != gm["artifacts"][name]:
                raise ValueError(f"source changed during build: {name}")
        typ.write_parquet(folder / "crime_type_index.parquet")
        coverage.write_parquet(folder / "crime_coverage.parquet")
        by_type.write_parquet(folder / "category_coverage.parquet")
        np.save(folder / "crime_total.npy", total, allow_pickle=False)
        np.save(folder / "crime_by_type.npy", cats, allow_pickle=False)
        np.save(folder / "poi_counts.npy", p, allow_pickle=False)
        np.savez_compressed(folder / "h3_edges.npz", src=src, dst=dst)
        write_json(folder / "parity.json", verify_parity(folder, out))
        write_json(folder / "manifest.json", {"version": VERSION, "gold": GOLD, "created_utc": now(),
            "shape": {"day": len(total), "hex": len(cells), "type": len(typ)}, "splits": gm["splits"],
            "sources": {"gold_crime_sha256": crime_hash, "geo_manifest": gm, "osm_poi_sha256": poi_hash,
                        "pilot_run": PILOT, "pilot_manifest_sha256": digest(out / "results/geo_h3_spatial" / PILOT / "manifest.json")},
            "builder_sha256": digest(Path(__file__)), "h3_library": h3.__version__,
            "data_helpers_sha256": {name: digest(Path(__file__).resolve().parents[3] / name) for name in (
                "pipelines/chicago/constants.py", "pipelines/chicago/geography.py")},
            "category": {"min_train_events": MIN_TYPE_EVENTS, "fallback": OTHER, "fit_on": "train events on kept hexes"},
            "poi": {"snapshot": "bronze/osm/poi.geojson", "retrospective": True, "groups": POI_KEYS,
                    "selection": "first supported group and first occurrence per (osm_type, osm_id)",
                    "source_available": True, "coverage": poi_qc},
            "graph": {"directed_entries": len(src), "isolates": int((np.bincount(src, minlength=len(cells)) == 0).sum())},
            "mobility": "No mobility inputs or OD edges. Train-only district mapping is metadata only.",
            "artifacts": {p.name: digest(p) for p in sorted(folder.iterdir())}})
        verify(folder)
        folder.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/chicago", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        target = args.out / "research_h3" / VERSION
        print(f"Verified {target}: {verify(target)['shape']}")
    else:
        print(f"Built and verified {build(args.out)}")
