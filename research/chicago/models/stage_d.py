"""Chicago aggregate adaptations; the predictor sees only frozen train-region summaries."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..common import SOURCES, digest

WIDTH = 32
STEPS = 150
MODES = {
    "region_context_control": ("none",),
    "autost_day": ("learned", "fixed", "no_contrast", "random", "no_poi", "no_mobility"),
    "graphst_day": ("full", "no_adv", "no_cross", "random", "no_poi", "no_mobility"),
    "cookie_pm": ("shared_unique", "shared", "unique", "concat", "poi", "mobility", "random"),
}
REFERENCES = {"autost_day": "HKUDS/AutoST@0ddc8b0", "graphst_day": "HKUDS/GraphST@ae6b71a",
              "cookie_pm": "CooKIE paper #11 (repository c77fbf9 has no implementation)"}


def mobility(flow, coverage):
    """Separate coverage from count; retain direction without implying arrival time."""
    mask = coverage > 0
    rate = torch.log1p(torch.where(mask, flow, 0) / coverage.clamp_min(1))
    x = torch.cat((rate, rate.mT, mask.float(), mask.mT.float()), dim=-1)
    return x, rate, torch.cat((mask, mask.mT), dim=-1)


def past_train_indices(split):
    split = np.asarray(split)
    n = int((split == "train").sum())
    if n <= 29 or not np.all(split[:n] == "train"):
        raise ValueError("expected a contiguous train prefix longer than 29 days")
    # t and t-1 each have full 28-day windows strictly before their snapshot date.
    return np.arange(29, n)


def nce(a, b):
    logits = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).mT / 0.2
    labels = torch.arange(a.shape[-2], device=a.device).expand(a.shape[:-1]).flatten()
    return (F.cross_entropy(logits.flatten(0, -2), labels)
            + F.cross_entropy(logits.mT.flatten(0, -2), labels)) / 2


def masked_mse(pred, target, mask):
    return torch.where(mask, (pred - target).square(), 0).sum() / mask.sum().clamp_min(1)


def mlp(n, d):
    return nn.Sequential(nn.Linear(n, WIDTH), nn.GELU(), nn.Linear(WIDTH, d))


class DayGraph(nn.Module):
    def __init__(self, n_poi, n_od, family, mode):
        super().__init__()
        self.family, self.mode = family, mode
        dims = {"geo": 1}
        if mode != "no_poi":
            dims["poi"] = n_poi
        if mode != "no_mobility":
            dims.update(od_out=n_od, od_in=n_od)
        self.encoders = nn.ModuleDict({k: mlp(3 * d, WIDTH) for k, d in dims.items()})
        self.gates = nn.ModuleDict({k: nn.Linear(d, 8) for k, d in dims.items()}) if (
            family == "autost_day" and mode != "fixed") else nn.ModuleDict()
        self.poi_decoder = nn.Linear(WIDTH, n_poi) if "poi" in dims else None
        self.od_decoder = nn.Linear(WIDTH, n_od // 2) if "od_out" in dims else None

    def forward(self, views, augment=False):
        encoded, budgets = [], []
        for key, encoder in self.encoders.items():
            x, past, a = views[key]
            if augment:
                u = torch.rand_like(a).clamp(1e-5, 1 - 1e-5)
                if key in self.gates:
                    q = self.gates[key](x)
                    logits = 1.4 + (q @ q.mT) / 8**0.5
                    keep = (logits.sigmoid() * (a > 0)).sum() / (a > 0).sum().clamp_min(1)
                    budgets.append((keep - 0.8).square())
                    a = a * ((logits + u.logit()) / 0.5).sigmoid()
                else:
                    a = a * (u < 0.8)
            a = a / a.sum(-1, keepdim=True).clamp_min(1e-6)
            encoded.append(encoder(torch.cat((x, a @ x, past), dim=-1)))
        return torch.stack(encoded), sum(budgets) / max(1, len(budgets))

    def loss(self, views, poi, od, mask):
        clean, _ = self(views)
        a, pa = self(views, augment=True)
        b, pb = self(views, augment=True)
        z = (a.mean(0) + b.mean(0)) / 2
        loss = 0.2 * (pa + pb)
        if self.poi_decoder is not None:
            loss = loss + F.mse_loss(self.poi_decoder(z), poi)
        if self.od_decoder is not None:
            loss = loss + masked_mse(self.od_decoder(z), od, mask)
        if self.mode != "no_contrast":
            loss = loss + nce(a.mean(0), b.mean(0))
        if self.family == "graphst_day":
            if self.mode != "no_cross":
                loss = loss + 0.5 * sum(nce(clean[0], v) for v in clean[1:]) / (len(clean) - 1)
            # One bounded latent-space ascent step; control receives equal-size random noise.
            anchor = clean.mean(0)
            if self.mode == "no_adv":
                direction = torch.where(torch.rand_like(anchor) < 0.5, -1, 1)
            else:
                probe = anchor.detach().requires_grad_()
                direction = torch.autograd.grad(nce(anchor.detach(), probe), probe)[0].sign()
            loss = loss + 0.5 * nce(anchor, anchor + 0.05 * direction)
        return loss


def day_views(poi, geo, a_poi, x, past, rate):
    b, a, _ = x.shape
    p = poi.expand(b, -1, -1)
    g = geo.sum(-1).log1p().view(1, a, 1).expand(b, -1, -1)
    return {"geo": (g, g, geo.expand(b, -1, -1)), "poi": (p, p, a_poi.expand(b, -1, -1)),
            "od_out": (x, past, rate), "od_in": (x, past, rate.mT)}


class CookiePM(nn.Module):
    """Two-modality factorization proxy: alignment, masked reconstruction, decorrelation."""
    def __init__(self, n_poi, n_od, mode):
        super().__init__()
        self.mode = mode
        in_dims, out_dims = (n_poi, n_od), (n_poi, n_od // 2)
        self.which = [0] if mode == "poi" else [1] if mode == "mobility" else [0, 1]
        width = WIDTH // len(self.which)
        self.factor = mode not in ("concat", "poi", "mobility")
        self.enc = nn.ModuleList(mlp(in_dims[i], width) for i in self.which)
        self.dec = nn.ModuleList(nn.Linear(width, out_dims[i]) for i in self.which)
        if self.factor:
            self.shared_dec = nn.ModuleList(nn.Linear(width // 2, d) for d in out_dims)

    def factors(self, x):
        return [e(x[i]) for i, e in zip(self.which, self.enc)]

    def embedding(self, x):
        z = self.factors(x)
        if not self.factor:
            return torch.cat(z, -1)
        s, u = zip(*(v.chunk(2, dim=-1) for v in z))
        return torch.cat((*[torch.zeros_like(v) if self.mode == "unique" else v for v in s],
                          *[torch.zeros_like(v) if self.mode == "shared" else v for v in u]), -1)

    def loss(self, x, y, masks):
        z = self.factors(x)
        loss = sum(masked_mse(d(v), y[i], masks[i]) for i, d, v in zip(self.which, self.dec, z))
        if self.factor:
            s, u = zip(*(v.chunk(2, dim=-1) for v in z))
            loss = loss + nce(*s)
            cross = lambda a, b: (F.normalize(a - a.mean(0), dim=0).T
                                  @ F.normalize(b - b.mean(0), dim=0)).square().mean()
            loss = loss + cross(u[0], u[1]) + sum(cross(v, w) for v in u for w in s)
            loss = loss + 0.5 * sum(masked_mse(d(v), y[i], masks[i])
                                    for i, (d, v) in enumerate(zip(self.shared_dec, s)))
        return loss


def frozen_context(ds, family, mode, device, artifact: Path, *, steps=STEPS):
    if mode not in MODES[family] or steps < 1:
        raise ValueError("invalid Stage D control or budget")
    if family == "region_context_control":
        raise ValueError("zero context does not require pretraining")
    root = ds["dir"]
    split = ds["days"]["split"].to_list()
    times = past_train_indices(split) if family != "cookie_pm" else None
    source_file = "graph_od_train.npz" if times is None else "graph_od_rolling.npz"
    only_poi = mode in ("poi", "no_mobility")
    no_poi = mode in ("mobility", "no_poi")
    dates = ds["days"]["day"].to_list()
    n_train = split.count("train")
    meta = {"dataset_sha256": digest(root / "manifest.json"), "code_sha256": digest(Path(__file__)),
            "family": family, "mode": mode, "steps": 0 if mode == "random" else steps,
            "width": WIDTH, "seed": 0, "source": None if only_poi else source_file,
            "train_dates": [str(dates[0]), str(dates[n_train - 1])], "reference": REFERENCES[family]}
    if artifact.exists():
        saved = torch.load(artifact, map_location="cpu", weights_only=True)
        if saved["meta"] != meta or tuple(saved["embedding"].shape) != (len(ds["static"]), WIDTH):
            raise ValueError("frozen Stage D context provenance or shape differs")
        return saved["embedding"].numpy()

    def tensor(x):
        return torch.as_tensor(x, dtype=torch.float32, device=device)

    cols = [i for i, name in enumerate(ds["manifest"]["static_features"])
            if name.startswith("poi_") and not name.startswith("poi_sub_")
            and name != "poi_total_per_km2"]
    if len(cols) != 5:
        raise ValueError("Stage D expects five pinned POI groups")
    n = len(ds["static"])
    poi = tensor(np.zeros((n, 5)) if no_poi else ds["static"][:, cols]).log1p()
    if only_poi:
        shape = (n, n) if times is None else (times[-1] + 1, n, n)
        flow = coverage = tensor(np.zeros(shape, np.float32))
    else:
        rs = SOURCES.index("rideshare")
        with np.load(root / source_file) as od:
            if times is None:
                flow, coverage = (tensor(od[k][rs]) for k in ("flow", "obs_days"))
            else:
                # Slice before tensor creation, masking or fitting statistics.
                flow, coverage = (tensor(od[k][:times[-1] + 1, rs])
                                  for k in ("flow_28d", "obs_pair_days_28d"))
        if not bool((coverage > 0).any()):
            raise ValueError("no train rideshare coverage")
    x, rate, mask = mobility(flow, coverage)
    od_y = x[..., :2*n]
    if times is not None:
        geo = tensor(ds["adj"])
        unit = F.normalize(poi, dim=-1)
        a_poi = (unit @ unit.T).clamp_min(0) * (1 - torch.eye(n, device=device))

        def batch(t):
            return day_views(poi, geo, a_poi, x[t], x[t-1], rate[t])

    rng_devices = [torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=rng_devices):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        encoder = (CookiePM(5, 4*n, mode) if times is None else DayGraph(5, 4*n, family, mode)).to(device)
        opt = torch.optim.AdamW(encoder.parameters(), lr=0.003, weight_decay=0.001)
        losses = []
        for _ in range(meta["steps"]):
            opt.zero_grad(set_to_none=True)
            if times is None:
                loss = encoder.loss((poi, x), (poi, od_y), (torch.ones_like(poi, dtype=torch.bool), mask))
            else:
                t = rng.choice(times, size=min(8, len(times)), replace=False)
                loss = encoder.loss(batch(t), poi.expand(len(t), -1, -1), od_y[t], mask[t])
            loss.backward()
            opt.step()
            losses.append(loss.detach())
        encoder.eval()
        with torch.no_grad():
            if times is None:
                z = encoder.embedding((poi, x))
            else:
                pooled = [encoder(batch(t))[0].mean(0).sum(0) for t in np.array_split(times, 22) if len(t)]
                z = torch.stack(pooled).sum(0) / len(times)
            embedding = ((z - z.mean(0)) / z.std(0, unbiased=False).clamp_min(1e-6)).cpu()
        curve = torch.stack(losses).cpu() if losses else torch.empty(0)
        if not torch.isfinite(embedding).all() or not torch.isfinite(curve).all():
            raise ValueError("non-finite Stage D pretraining result")
        tmp = artifact.with_suffix(".tmp")
        torch.save({"meta": meta, "embedding": embedding, "loss": curve,
                    "state_dict": {k: v.cpu() for k, v in encoder.state_dict().items()}}, tmp)
        os.replace(tmp, artifact)
    return embedding.numpy()
