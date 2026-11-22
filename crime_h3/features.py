"""Step 6.2: dynamic features, strictly from the past (the value at slot t uses Y[:t] only).

All dynamic features are float32 arrays [T, N]. Calendar features are per slot [T].
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import scipy.sparse as sp

from .common import kring_matrix, load_cells, path, row_normalize, slots_per_day


def rolling_counts(y: np.ndarray, w: int) -> np.ndarray:
    """Sum of y over the previous w slots, excluding the current one."""
    cs = np.vstack([np.zeros((1, y.shape[1]), np.float32), np.cumsum(y, axis=0, dtype=np.float32)])
    t = np.arange(y.shape[0])
    return cs[t] - cs[np.maximum(0, t - w)]


def strided_rolling(y: np.ndarray, stride: int, n: int) -> np.ndarray:
    """Sum of y[t - stride*j] for j = 1..n (same slot-of-day / same weekly slot in the past)."""
    out = np.zeros(y.shape, np.float32)
    for j in range(1, n + 1):
        out[stride * j:] += y[:-stride * j]
    return out


def ewm_past(y: np.ndarray, halflife: float) -> np.ndarray:
    """Exponentially weighted sum of past slots: e[t] = a*e[t-1] + y[t-1]."""
    a = np.float32(0.5 ** (1 / halflife))
    out = np.zeros(y.shape, np.float32)
    for t in range(1, y.shape[0]):
        out[t] = a * out[t - 1] + y[t - 1]
    return out


def slots_since_last(y: np.ndarray, cap: int) -> np.ndarray:
    """Slots since the last event before t (cap if none)."""
    out = np.full(y.shape, cap, np.float32)
    last = np.full(y.shape[1], -10**9)
    for t in range(1, y.shape[0]):
        last = np.where(y[t - 1] > 0, t - 1, last)
        out[t] = np.minimum(t - last, cap)
    return out


def spatial(a: sp.csr_matrix, x: np.ndarray) -> np.ndarray:
    return np.asarray((a @ x.T).T, dtype=np.float32)


@dataclass
class Panel:
    cells: list[str]
    y: np.ndarray            # counts [T, N]
    ybin: np.ndarray         # 0/1 [T, N]
    cal: pl.DataFrame        # per-slot calendar
    static: np.ndarray       # [N, Fs]
    static_names: list[str]
    dyn: dict[str, np.ndarray]


def load_panel() -> Panel:
    cells = load_cells()["cell"].to_list()
    y = np.load(path("Y_counts.npy")).astype(np.float32)
    ybin = np.load(path("Y_bin.npy"))
    cal = pl.read_parquet(path("slots.parquet"))
    st = pl.read_parquet(path("static_features.parquet"))
    return Panel(cells, y, ybin, cal, st.drop("cell").to_numpy().astype(np.float32), st.columns[1:],
                 dynamic_features(y, cells))


def dynamic_features(y: np.ndarray, cells: list[str]) -> dict[str, np.ndarray]:
    spd = slots_per_day()
    a1 = kring_matrix(cells, 1, include_self=False)
    a2 = (kring_matrix(cells, 2, include_self=False) - a1).tocsr()   # exact ring 2
    a1n = row_normalize(a1)
    f: dict[str, np.ndarray] = {}
    for k in range(1, spd + 1):
        f[f"lag_{k}"] = np.vstack([np.zeros((k, y.shape[1]), np.float32), y[:-k]])
    for d in (1, 7, 30, 90):
        f[f"cnt_{d}d"] = rolling_counts(y, d * spd)
    f["cnt_same_slot_4w"] = strided_rolling(y, spd, 28)
    f["cnt_same_weekslot_8w"] = strided_rolling(y, 7 * spd, 8)
    t = np.arange(y.shape[0], dtype=np.float32)[:, None]
    f["rate_all"] = rolling_counts(y, y.shape[0]) / np.maximum(t, 1)           # expanding rate
    f["ewm_7d"] = ewm_past(y, 7 * spd)
    f["ewm_30d"] = ewm_past(y, 30 * spd)
    f["nbr_cnt_1d"] = spatial(a1, f["cnt_1d"])
    f["nbr_cnt_7d"] = spatial(a1, f["cnt_7d"])
    f["nbr_cnt_30d"] = spatial(a1, f["cnt_30d"])
    f["nbr2_cnt_30d"] = spatial(a2, f["cnt_30d"])
    f["nbr_ewm_7d"] = spatial(a1n, f["ewm_7d"])
    cap = 30 * spd
    f["since_last"] = slots_since_last(y, cap)
    y_k1 = ((spatial(a1, y) + y) > 0).astype(np.float32)
    f["since_last_k1"] = slots_since_last(y_k1, cap)
    return f


# no `month`: test months (Sep–Oct) are never seen in training, trees would extrapolate from July
CAL_COLS = ["slot_of_day", "dow", "is_holiday", "is_payday"]


def calendar_matrix(cal: pl.DataFrame) -> np.ndarray:
    return cal.select(CAL_COLS).cast(pl.Float32).to_numpy()
