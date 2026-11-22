"""Shared prediction helpers: every stage-B model exposes the same forward contract
forward(dyn [B,L,A,F], static [A,S], cal [B,C], graphs) -> [B, A] nonnegative."""
from __future__ import annotations

import numpy as np
import torch


def predict_days(model, wd, day_indices, graphs=None) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        batch = wd.batch(day_indices)
        out = model(torch.from_numpy(batch["dyn"]).to(device),
                    torch.from_numpy(batch["static"]).to(device),
                    torch.from_numpy(batch["cal"]).to(device), graphs=graphs)
    return out.cpu().numpy()
