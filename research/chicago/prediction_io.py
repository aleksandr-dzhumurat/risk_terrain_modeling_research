"""Parquet output for Chicago experiment predictions."""

from pathlib import Path

import numpy as np
import polars as pl


def save_hex_predictions(path: Path, days: pl.DataFrame, hexes: pl.DataFrame,
                         day_indices: np.ndarray, y: np.ndarray, pred: np.ndarray) -> None:
    """Write matrices aligned to ascending day_index and hex_index."""
    keys = (days.filter(pl.col("day_index").is_in(day_indices.tolist()))
            .join(hexes.select("hex_index", "h3_cell", "area"), how="cross")
            .sort("day_index", "hex_index"))
    keys.with_columns(pl.Series("y", y.reshape(-1)),
                      pl.Series("pred", pred.reshape(-1))).write_parquet(path)
