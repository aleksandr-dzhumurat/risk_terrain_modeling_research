"""Two-view Chicago adaptation of HAFusion (MiRuacle24/HAFusion@73fbe91).

Train-only published rideshare OD and retrospective POI are reconstructed without
crime labels. No land-use or author datasets are required. The encoder is frozen
before the common next-day GRU is trained.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..common import digest

MODES = ("poi", "mobility", "concat", "attention")
WIDTH = 32
PRETRAIN_STEPS = 150
PRETRAIN_SEED = 0
REFERENCE = "MiRuacle24/HAFusion@73fbe91"


def prepare_views(poi_counts, flow, obs_days):
    """Build features and targets from static POI and verified train OD only."""
    poi = torch.log1p(torch.as_tensor(poi_counts, dtype=torch.float32))
    flow, days = (torch.as_tensor(x, dtype=torch.float32) for x in (flow, obs_days))
    observed = days > 0
    # Unknown numeric cells contribute nothing, but remain explicit in the features.
    flow = torch.where(observed, flow, 0)
    rate = torch.log1p(flow / days.clamp_min(1))
    od = torch.cat((rate, rate.T, observed.float(), observed.T.float()), dim=1)
    unit = F.normalize(poi, dim=1)
    return poi, od, flow, observed, unit @ unit.T


class RegionBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(),
                                nn.Linear(2 * width, width))

    def forward(self, regions):
        x = regions[None]
        attended, _ = self.attention(x, x, x, need_weights=False)
        x = self.norm1(x + attended)
        return self.norm2(x + self.ff(x))[0]


class HAFusionMP(nn.Module):
    def __init__(self, n_poi, n_od, mode, width=WIDTH):
        super().__init__()
        if mode not in MODES or width % 8:
            raise ValueError(f"mode must be one of {MODES} and width a multiple of 8")
        self.mode = mode
        view_width = width // 2 if mode == "concat" else width
        self.encoders = nn.ModuleDict({
            key: nn.Sequential(nn.Linear(size, view_width), RegionBlock(view_width))
            for key, size in (("poi", n_poi), ("mobility", n_od))
            if mode not in ("poi", "mobility") or key == mode
        })
        if mode == "attention":
            # InterAFL: external-memory attention across the two views of each area.
            self.memory_key = nn.Linear(width, width, bias=False)
            self.memory_value = nn.Linear(width, width, bias=False)
            self.mix_logit = nn.Parameter(torch.tensor(0.0))
            self.view_proj = nn.Linear(width, width, bias=False)
            self.view_left = nn.Linear(width, 1)
            self.view_right = nn.Linear(width, 1)
            self.region_fusion = RegionBlock(width)
        if mode != "mobility":
            self.poi_decoder = nn.Linear(width, width)
        if mode != "poi":
            self.source_decoder = nn.Linear(width, width)
            self.dest_decoder = nn.Linear(width, width)

    def forward(self, poi, od):
        views = {key: self.encoders[key](x) for key, x in (("poi", poi), ("mobility", od))
                 if key in self.encoders}
        if self.mode in ("poi", "mobility"):
            return views[self.mode]
        if self.mode == "concat":
            return torch.cat(tuple(views.values()), dim=-1)
        x = torch.stack(tuple(views.values()), dim=1)  # [area, view, latent]
        att = self.memory_key(x).softmax(dim=1)
        cross = self.memory_value(att / att.sum(dim=-1, keepdim=True).clamp_min(1e-8))
        x = torch.lerp(x, cross, self.mix_logit.sigmoid())
        z = self.view_proj(x)
        pairs = self.view_left(z) + self.view_right(z).transpose(1, 2)
        weights = F.leaky_relu(pairs, 0.3).mean((0, 2)).softmax(dim=0)
        return self.region_fusion((x * weights[None, :, None]).sum(dim=1))

    def reconstruction_loss(self, embedding, flow, observed, poi_similarity):
        losses = []
        if self.mode != "mobility":
            unit = F.normalize(self.poi_decoder(embedding), dim=1)
            losses.append(F.mse_loss(unit @ unit.T, poi_similarity))
        if self.mode != "poi":
            logits = self.source_decoder(embedding) @ self.dest_decoder(embedding).T
            losses.append(directed_od_loss(logits, flow, observed))
        return sum(losses)


def directed_od_loss(logits, flow, observed):
    """Published-volume cross entropy in both directions, conditional on coverage."""
    def cross_entropy(x, counts, mask):
        counts = torch.where(mask, counts, 0)
        # All-missing rows carry no counts and must not softmax over all -inf.
        allowed = mask | ~mask.any(dim=1, keepdim=True)
        logp = x.masked_fill(~allowed, -torch.inf).log_softmax(dim=1)
        return -(counts * logp.masked_fill(~mask, 0)).sum() / counts.sum().clamp_min(1)

    return (cross_entropy(logits, flow, observed)
            + cross_entropy(logits.T, flow.T, observed.T)) / 2


def frozen_embedding(ds, mode, device, artifact: Path, *, steps=PRETRAIN_STEPS):
    """Fit without crime arrays, or restore the exact embedding on resume."""
    if mode not in MODES or steps < 1:
        raise ValueError("invalid HAFusion mode or pretraining steps")
    directory = ds["dir"]
    meta = {"dataset_sha256": digest(directory / "manifest.json"),
            "code_sha256": digest(Path(__file__)), "mode": mode, "steps": steps,
            "seed": PRETRAIN_SEED, "width": WIDTH, "reference": REFERENCE}
    if artifact.exists():
        saved = torch.load(artifact, map_location="cpu", weights_only=True)
        if saved["meta"] != meta:
            raise ValueError("frozen HAFusion embedding provenance differs from current run")
        return saved["embedding"].numpy()

    columns = [i for i, name in enumerate(ds["manifest"]["static_features"])
               if name.startswith("poi_") and not name.startswith("poi_sub_")
               and name != "poi_total_per_km2"]
    if len(columns) != 5:
        raise ValueError("HAFusion expects the five pinned POI count groups")
    with np.load(directory / "graph_od_train.npz") as od_train:
        # v1 source order: rideshare first; taxi has no training-year coverage.
        poi, od, flow, mask, sim = (x.to(device) for x in prepare_views(
            ds["static"][:, columns], od_train["flow"][0], od_train["obs_days"][0]))
    if mode != "poi" and not bool(flow.sum() > 0):
        raise ValueError("no published train rideshare OD to pretrain HAFusion")
    rng_devices = [device.index or torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=rng_devices):
        torch.manual_seed(PRETRAIN_SEED)
        encoder = HAFusionMP(poi.shape[1], od.shape[1], mode).to(device)
        opt = torch.optim.AdamW(encoder.parameters(), lr=0.003, weight_decay=0.001)
        losses = []
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = encoder.reconstruction_loss(encoder(poi, od), flow, mask, sim)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        encoder.eval()
        with torch.no_grad():
            z = encoder(poi, od)
            z = (z - z.mean(dim=0)) / z.std(dim=0, unbiased=False).clamp_min(1e-6)
            embedding = z.cpu()
        loss_curve = torch.stack(losses).cpu()
        if not torch.isfinite(embedding).all() or not torch.isfinite(loss_curve).all():
            raise ValueError("non-finite HAFusion pretraining result")
        tmp = artifact.with_suffix(".tmp")
        torch.save({"meta": meta, "embedding": embedding, "loss": loss_curve,
                    "state_dict": {k: v.cpu() for k, v in encoder.state_dict().items()}}, tmp)
        os.replace(tmp, artifact)
    return embedding.numpy()
