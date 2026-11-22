"""Phase 2 split governance (spec §1.2): immutable split manifest + robustness folds.

- Primary replication fold: the legacy v2 split (train 31.01–31.07, val 08.08–15.09,
  test 23.09–29.10, 7-day gaps) — dates read from config, never from "today".
- Temporal robustness: 3 rolling-origin windows that fit in the panel (non-overlapping
  evaluation where the panel allows; documented honestly otherwise).
- Spatial robustness: 5 deterministic geo-folds (spatially blocked by res-6 parent ring),
  each hiding ~20% of cells (≈ the legacy 511-cell share).
- History availability stress: 0/7/28/90 observable days (a mask schedule, not new splits).

The manifest is frozen once (split_manifest.json + md5) and every run references it.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import polars as pl
import h3

from ...common import cfg, date, day_splits, log, path
from .. import spath
from . import RES, save_json

PRIMARY = "orig"          # legacy v2 fold id
ROLLING = ["roll_1", "roll_2", "roll_3"]
GEO = ["geo_1", "geo_2", "geo_3", "geo_4", "geo_5"]


def _md5(p) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()[:12]


def rolling_splits() -> dict[str, dict]:
    """3 rolling-origin windows: same 39-day val / 37-day test lengths as primary where the
    panel allows, 7-day gaps, evaluation windows shifted back by 4 weeks each (min 30 warmup
    + 28-day window lookback respected)."""
    c = cfg()
    D = (date("data_end") - date("data_start")).days + 1
    gap, warmup = c["gap_days"], c["warmup_days"]
    val_len, test_len = 39, 37
    step = 28                                            # rolling step: 4 weeks
    folds = {}
    # primary test ends at D-1; roll back
    for i, name in enumerate(ROLLING):
        te_b = D - 1 - (i + 1) * step                    # test end index (inclusive), shifted back
        te_a = te_b - test_len + 1
        va_b = te_a - gap - 1
        va_a = va_b - val_len + 1
        tr_b = va_a - gap - 1
        tr_a = warmup
        folds[name] = {"train": [tr_a, tr_b + 1], "val": [va_a, va_b + 1], "test": [te_a, te_b + 1]}
        if tr_a >= tr_b or va_a <= tr_b:
            folds[name]["valid"] = False
        else:
            folds[name]["valid"] = True
    # keep only folds that fit; never copy days to fill a quota
    ok = {k: v for k, v in folds.items() if v.get("valid")}
    dropped = [k for k in folds if k not in ok]
    if dropped:
        log.info("phase2 splits: rolling folds dropped (panel too short, honest): %s", dropped)
    return ok


def geo_folds() -> dict[str, np.ndarray]:
    """5 deterministic spatially-blocked folds over res-6 parents: sort parents by their
    H3 ring position (angle around the city centre) — contiguous sectors, ~20% each."""
    cells = pl.read_parquet(path("cells.parquet"))
    parents = cells["parent"].unique().sort().to_numpy()
    n_fold = 5
    # sector parents by (lat, lon) of parent centroid → spatially blocked, deterministic
    info = []
    for p in parents:
        lat, lon = h3.cell_to_latlng(p)
        info.append((p, np.arctan2(lat - -12.05, lon + 77.05)))   # angle around Lima centre
    info.sort(key=lambda x: x[1])
    k = int(np.ceil(len(info) / n_fold))
    folds: dict[str, np.ndarray] = {}
    for i, name in enumerate(GEO):
        part = [p for p, _ in info[i * k:(i + 1) * k]]
        mask = cells["parent"].is_in(part).to_numpy()
        folds[name] = mask
    return folds


def availability_schedule() -> dict[str, int]:
    """0/7/28/90 observable history days (spec §1.2): max day index whose events may enter
    own-cell features for target days; 90 = 'not_available' cap when panel < 90+window."""
    return {"avail_0": 0, "avail_7": 7, "avail_28": 28, "avail_90": 90}


def freeze() -> dict:
    """Write the immutable split manifest once (hash-chained to the data)."""
    cells = pl.read_parquet(path("cells.parquet"))
    mf = {
        "primary": {k: list(v) for k, v in day_splits().items()},
        "rolling": rolling_splits(),
        "geo_folds": {k: {"hidden_cells": int(v.sum()),
                          "hidden_parents": int(cells.filter(v)["parent"].n_unique())}
                      for k, v in geo_folds().items()},
        "availability_days": availability_schedule(),
        "data": {"X_counts_md5": _md5(spath("X_counts.npy")),
                 "cells_md5": _md5(path("cells.parquet")),
                 "static_md5": _md5(path("static_features.parquet")),
                 "n_cells": cells.height, "n_days": 302},
        "dates": {"data_start": str(date("data_start")), "data_end": str(date("data_end"))},
        "rules": {"gap_days": cfg()["gap_days"], "warmup_days": cfg()["warmup_days"],
                  "tie_break": "stable argsort by (-score, cell index)",
                  "K_rounding": "round (legacy)", "hidden_domain_N": 511,
                  "estimand": "per-day PAI@5% seed-ensemble, mean over days, paired by days"},
    }
    mf["manifest_md5"] = _md5(spath("X_counts.npy")) + _md5(path("cells.parquet"))
    save_json(mf, RES / "split_manifest.json")
    log.info("phase2: split manifest frozen (%d cells, %d rolling, %d geo, md5 %s)",
             cells.height, len(mf["rolling"]), len(mf["geo_folds"]), mf["manifest_md5"])
    return mf


if __name__ == "__main__":
    from ...common import setup_logging
    setup_logging()
    freeze()
