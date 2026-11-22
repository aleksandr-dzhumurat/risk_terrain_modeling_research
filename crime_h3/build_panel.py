"""Step 6.1: dense panel Y[T, N] (event counts per slot × cell) → Y_counts.npy, Y_bin.npy, slots.parquet."""
from __future__ import annotations

import numpy as np
import polars as pl

from .common import load_cells, log, n_slots, path, save_json, slot_calendar, split_ranges


def run() -> None:
    cells = load_cells()["cell"].to_list()
    idx = {c: i for i, c in enumerate(cells)}
    crimes = pl.read_parquet(path("crimes_clean.parquet"))
    inside = crimes.filter(pl.col("cell").is_in(cells))

    y = np.zeros((n_slots(), len(cells)), dtype=np.uint16)
    np.add.at(y, (inside["t"].to_numpy(), inside["cell"].replace_strict(idx, return_dtype=pl.Int64).to_numpy()), 1)
    ybin = (y > 0).astype(np.uint8)
    np.save(path("Y_counts.npy"), y)
    np.save(path("Y_bin.npy"), ybin)
    slot_calendar().write_parquet(path("slots.parquet"))

    splits = split_ranges()
    report = {
        "cells": len(cells), "slots": n_slots(),
        "events": crimes.height, "events_in_cells": inside.height,
        "events_outside_cells": crimes.height - inside.height,
        "positive_rate": float(ybin.mean()),
        "multi_event_share_of_positives": float((y > 1).sum() / max(ybin.sum(), 1)),
        "cells_never_positive": int((ybin.sum(0) == 0).sum()),
        "splits": {k: {"slots": [int(a), int(b)], "positive_rate": float(ybin[a:b].mean())}
                   for k, (a, b) in splits.items()},
    }
    save_json(report, "report_panel.json")
    log.info("panel: Y[%d, %d], %d/%d events inside kept cells, positive rate %.3f%%, splits %s",
             *y.shape, inside.height, crimes.height, 100 * report["positive_rate"],
             {k: v["slots"] for k, v in report["splits"].items()})
