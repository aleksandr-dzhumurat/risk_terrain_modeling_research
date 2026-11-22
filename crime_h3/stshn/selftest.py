"""Stage-3 self-tests on synthetic data (plan §10): run with `uv run -m crime_h3.stshn.selftest`.

Checks:
  1. forward/backward and output shapes for every variant config; loss decreases over 5 steps;
  2. zero-gate start: poi_node / poi_sim with zero gates give EXACTLY the paper model's output;
  3. permutation equivariance: permuting cells (input, static, graph, offset) permutes the output;
  4. causality: sample windows never touch days ≥ D − lag; normalisation/offset use only train/past;
  5. offset formula matches the hand-computed α-smoothed rate (plan §5.3).
No real artifacts are needed — everything runs on a synthetic graph.
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from ..common import setup_logging, log
from .dataset import TensorData, make_offset, normalize
from .model import STSHN, edge_index_from, norm_edges, psi_from_poi
from .train import VARIANTS

D, R, C, W, LAG = 60, 24, 5, 14, 0


def synth_tensor() -> TensorData:
    rng = np.random.default_rng(0)
    x = rng.poisson(0.3, (D, R, C)).astype(np.uint16)
    x[0, :, 0] = 3                                            # give day 0 some signal
    t = TensorData.__new__(TensorData)                        # bypass file loading
    t.x, t.D, t.R, t.C, t.window, t.lag = x, D, R, C, W, LAG
    t.splits = {"train": (30, 50), "val": (52, 56), "test": (58, 60)}
    t.xn = normalize(x, 50)
    t.ybin, t.yany = (x > 0).astype(np.float32), (x.sum(2) > 0).astype(np.float32)
    t.ycnt, t.ycnt_any = x.astype(np.float32), x.sum(2).astype(np.float32)
    p0 = np.concatenate([t.ybin[30:50].mean((0, 1)), [t.yany[30:50].mean()]])
    t.offset = make_offset(t.ybin, t.yany, p0, LAG, W, 30.0)
    t.static = torch.from_numpy(rng.normal(size=(R, 77)).astype(np.float32))
    t.n_static = 77
    # ring graph: 6 neighbours per cell, symmetric
    rows, cols = [], []
    for i in range(R):
        for k in (-3, -2, -1, 1, 2, 3):
            rows.append(i)
            cols.append((i + k) % R)
    import scipy.sparse as sp
    a = sp.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(R, R)).tocsr()
    t.ei, t.w = norm_edges(edge_index_from(a), R, self_loops=True)
    t.ei_sim, t.w_sim = norm_edges(edge_index_from(a), R, self_loops=False)
    return t


def model(t: TensorData, **kw) -> STSHN:
    torch.manual_seed(0)
    d = dict(n_cat=t.C, n_regions=t.R, n_spatial=2, n_temporal=3, n_hyper=8, dropout=0.0, ckpt=False)
    d.update(kw)
    return STSHN(**d)


def sample_batch(t: TensorData, days=(40, 41)):
    x, y, off = t.batch(list(days))
    return x, y, off


def check_variants(t: TensorData) -> None:
    x, y, off = sample_batch(t)
    for name, p in VARIANTS.items():
        m = model(t, n_cat=1 if p.get("single_channel") else t.C,
                  n_temporal=p.get("n_temporal", 3) if p.get("n_temporal", 3) else 0,
                  n_hyper=p.get("n_hyper", 8) if p.get("n_hyper", 8) else 0,
                  n_static=t.n_static if p.get("poi_node") else 0,
                  psi_init=psi_from_poi(t.static, 8) if p.get("poi_hyper") else None,
                  psi_frozen=p.get("poi_hyper") == "frozen", use_sim=bool(p.get("poi_sim")),
                  use_offset=bool(p.get("offset")), cross=p.get("cross", True),
                  authors=bool(p.get("authors")))
        xv, yv, offv = x, y, off
        if p.get("single_channel"):                             # A9: channels summed into one
            xv = x.sum(3, keepdim=True)
            yv = torch.cat([y[:, :, -1:], y[:, :, -1:]], -1)
            offv = off[:, :, [0, -1]]
        kw = {}
        if p.get("poi_node"):
            kw["static"] = t.static
        if p.get("poi_sim"):
            kw["ei_sim"], kw["w_sim"] = t.ei_sim, t.w_sim
        if p.get("offset"):
            kw["offset"] = offv
        out = m(xv, t.ei, t.w, **kw)
        n_cat = 1 if p.get("single_channel") else t.C
        assert out.shape == (x.shape[0], t.R, n_cat + 1), (name, out.shape)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(out, yv)
        loss.backward()
        assert torch.isfinite(loss), name
    log.info("selftest: variants OK (forward/backward, shapes)")


def check_zero_gate(t: TensorData) -> None:
    x, _, off = sample_batch(t)
    base = model(t)
    poi = model(t, n_static=t.n_static, use_sim=True)
    poi.load_state_dict(base.state_dict(), strict=False)        # shared weights identical
    assert (poi.poi_gate == 0).all() and poi.sim_gate == 0
    kw = dict(static=t.static, ei_sim=t.ei_sim, w_sim=t.w_sim)
    assert torch.allclose(base(x, t.ei, t.w), poi(x, t.ei, t.w, **kw), atol=1e-6), \
        "zero-gate POI start differs from the paper model"
    log.info("selftest: zero-gate poi_node/poi_sim start == paper model")


def check_permutation(t: TensorData) -> None:
    x, _, off = sample_batch(t)
    m = model(t, use_offset=True)
    m2 = copy.deepcopy(m)                                       # Ψ is cell-indexed: permute it too
    rng = np.random.default_rng(3)
    p = rng.permutation(t.R)                                    # new index j -> old index p[j]
    pt = torch.from_numpy(p)
    inv = np.empty_like(p)
    inv[p] = np.arange(t.R)                                     # old index -> new index
    ei2 = torch.from_numpy(inv)[t.ei]                           # remap every edge endpoint
    m2.psi.data = m2.psi.data[:, pt]
    out = m(x, t.ei, t.w, static=t.static, offset=off)
    out_p = m2(x[:, :, pt], ei2, t.w, static=t.static[pt], offset=off[:, pt])
    assert torch.allclose(out[:, pt], out_p, atol=1e-4), "output is not permutation-equivariant"
    log.info("selftest: permutation equivariance OK")


def check_causality(t: TensorData) -> None:
    d = 40
    x0, _, off0 = t.sample(d)
    # 1) mutating days at/after the window end (d − lag) or the target day must not change the input
    t2 = synth_tensor()
    t2.xn = t.xn.copy()
    t2.xn[d - LAG:] = 7.0                                       # window end .. future
    t2.ybin[d] = 1 - t2.ybin[d]                                 # the target day itself
    x1, y1, off1 = t2.sample(d)
    assert torch.equal(x0, x1), "input window sees the future"
    assert not torch.equal(y1, torch.from_numpy(t.target(d))), "target did not follow the data"

    # 2) normalisation: stats from days [0, trb) only (train-day output invariant to val/test changes)
    x_mut = t.x.copy()
    x_mut[t.splits["train"][1]:] += 100                        # val/test days must not shift the stats
    assert np.array_equal(normalize(t.x, 50)[:50], normalize(x_mut, 50)[:50]), "normalisation leaks val/test"

    # 3) offset: uses days [0, d − lag − window) only
    ybin2, yany2 = t.ybin.copy(), t.yany.copy()
    ws = d - LAG - W
    ybin2[ws:] = 1 - ybin2[ws:]
    yany2[ws:] = 1 - yany2[ws:]
    p0 = np.concatenate([t.ybin[30:50].mean((0, 1)), [t.yany[30:50].mean()]])
    off2 = make_offset(ybin2, yany2, p0, LAG, W, 30.0)
    assert np.array_equal(off2[d], t.offset[d]), "offset sees days at/after the window"

    # 4) offset formula, hand-computed (plan §5.3)
    k, alpha, p0c = int(t.ybin[:ws, 3, 1].sum()), 30.0, p0[1]
    rate = (k + alpha * p0c) / (ws + alpha)
    want = np.log(np.clip(rate, 1e-4, 1 - 1e-4) / (1 - np.clip(rate, 1e-4, 1 - 1e-4)))
    assert abs(t.offset[d, 3, 1] - want) < 1e-4, (t.offset[d, 3, 1], want)
    log.info("selftest: causality + train-only stats + offset formula OK")


def check_learning(t: TensorData) -> None:
    x, y, off = sample_batch(t)
    m = model(t, use_offset=True)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-2)
    losses = []
    for _ in range(6):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            m(x, t.ei, t.w, static=t.static, offset=off), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0], f"loss did not decrease: {losses}"
    log.info("selftest: loss decreases (%.4f -> %.4f)", losses[0], losses[-1])


def run() -> None:
    setup_logging()
    t = synth_tensor()
    check_variants(t)
    check_zero_gate(t)
    check_permutation(t)
    check_causality(t)
    check_learning(t)
    log.info("selftest: ALL CHECKS PASSED")


if __name__ == "__main__":
    run()
