"""Architecture adapters for Chicago research experiments (§6.3+).

Every model consumes identical WindowData inputs and predicts the total
next-day crime count per area; graph layers are added by later stages on top
of this shared backbone contract. Nonnegative outputs via softplus + eps.
"""
from .ewm import EWM30Baseline
from .gru import SeqGRU
from .tcn import TemporalTCN

__all__ = ["EWM30Baseline", "SeqGRU", "TemporalTCN"]
