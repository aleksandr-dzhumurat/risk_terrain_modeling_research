"""EWM-30 baseline (plan §6.9): no training, strictly past exponential mean.

Also serves the Gate A reproducibility check against the pinned Gold
`crime_count_ewm30_past` column.
"""
from __future__ import annotations

import numpy as np

from ..datasets.windows import ewm_past


class EWM30Baseline:
    name = "ewm30"
    trainable = False

    def __init__(self, half_life: int = 30):
        self.half_life = half_life

    def fit(self, *args, **kwargs) -> dict:
        return {"note": "EWM baseline is not trained"}

    def predict(self, crime_series: np.ndarray, day_indices: np.ndarray) -> np.ndarray:
        """crime_series: [D, A] raw counts; returns [T, A] strictly-past EWM means."""
        e = ewm_past(crime_series, self.half_life)
        return e[day_indices]
