"""Verification of the §7.5 ablations (plan): do static_swap / offset_swap / psi_zero / psi_shuffle
actually reach the model's computations? Two levels:
  mechanism — capture the tensors entering forward (permuted / zeroed as intended);
  effect    — predictions must change when the path exists and be a strict no-op when it doesn't.
Run: uv run python -m crime_h3.stshn.verify_ablations
"""
from __future__ import annotations

import copy

import numpy as np
import torch

from .ablate import predict_ablated
from .model import STSHN
from .selftest import synth_tensor

CHECKS: list[tuple[str, bool]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    CHECKS.append((name, ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def mk(t, authors=False, n_static=0, use_offset=True, n_hyper=8, seed=0) -> STSHN:
    torch.manual_seed(seed)
    return STSHN(n_cat=5, n_regions=t.R, d=16, heads=4, n_spatial=2, n_temporal=3, n_hyper=n_hyper,
                 n_static=n_static, use_offset=use_offset, use_sim=False, dropout=0.0, ckpt=False,
                 authors=authors).eval()


def run() -> None:
    t = synth_tensor()
    days, dev, bs = np.arange(58, 60), torch.device("cpu"), 2
    rng = lambda: np.random.default_rng(1)          # same permutation for mechanism + effect tests

    # ---- 1) mechanism: wrap forward, capture what actually enters the model ----
    m = mk(t, n_static=t.n_static)                  # poi_node + offset + hypergraph, sketch mode
    captured: dict = {}
    orig_fwd = m.forward

    def fwd(x, ei, w, static=None, ei_sim=None, w_sim=None, offset=None):
        captured.update(static=static, offset=offset, x=x)
        return orig_fwd(x, ei, w, static=static, ei_sim=ei_sim, w_sim=w_sim, offset=offset)

    m.forward = fwd                                 # instance attr shadows the bound method
    perm = torch.from_numpy(np.random.default_rng(1).permutation(t.R))

    predict_ablated(m, t, days, None, dev, bs, "static_swap", np.random.default_rng(1))
    st = captured["static"]
    check("static_swap: static entering forward IS row-permuted",
          torch.equal(st, t.static[perm]),
          f"rows changed: {int((st != t.static).any(1).sum())}/{t.R}")

    predict_ablated(m, t, days, None, dev, bs, "offset_swap", np.random.default_rng(1))
    off = captured["offset"]
    want_off = torch.from_numpy(t.offset[days])[:, perm]
    check("offset_swap: offset entering forward IS row-permuted",
          torch.equal(off, want_off),
          f"rows changed: {int((off != torch.from_numpy(t.offset[days])).any(-1).sum())}/{off.shape[0] * t.R}")

    m_psi = copy.deepcopy(m)
    m_psi.forward = fwd
    predict_ablated(m_psi, t, days, None, dev, bs, "psi_zero", np.random.default_rng(1))
    check("psi_zero: psi is all zeros during prediction", bool((m_psi.psi == 0).all()))

    m_sh = copy.deepcopy(m)
    m_sh.forward = fwd
    predict_ablated(m_sh, t, days, None, dev, bs, "psi_shuffle", np.random.default_rng(1))
    psi_perm = torch.from_numpy(np.random.default_rng(1).permutation(t.R))
    check("psi_shuffle: psi region columns permuted",
          torch.equal(m_sh.psi.data, m.psi.data[:, psi_perm]),
          f"psi shape {tuple(m_sh.psi.shape)}, dim 1 = regions")

    # ---- 2) effect: predictions change iff the path exists ----
    # poi_gate starts at EXACT zeros (zero-start, plan §4) — an untrained poi model cannot feel
    # static_swap, so simulate a trained gate for the effect test; the zero-gate case is checked
    # separately below as the zero-start property.
    m2 = mk(t, n_static=t.n_static)
    m2.poi_gate.data.normal_(0, 0.1)
    ref = predict_ablated(m2, t, days, None, dev, bs, "none", np.random.default_rng(0))
    for name in ("static_swap", "offset_swap"):
        out = predict_ablated(m2, t, days, None, dev, bs, name, np.random.default_rng(1))
        check(f"{name}: predictions change (model HAS the path)", not np.allclose(ref, out),
              f"max |Δp| = {np.abs(ref - out).max():.4f}")
    for name, mm in (("psi_zero", copy.deepcopy(m2)), ("psi_shuffle", copy.deepcopy(m2))):
        out = predict_ablated(mm, t, days, None, dev, bs, name, np.random.default_rng(1))
        check(f"{name}: predictions change (model HAS the path)", not np.allclose(ref, out),
              f"max |Δp| = {np.abs(ref - out).max():.4f}")

    # clean must be reproducible — input ablations do not mutate the shared model
    again = predict_ablated(m2, t, days, None, dev, bs, "none", np.random.default_rng(0))
    check("input ablations leave the model untouched (clean reproducible)", np.allclose(ref, again))

    # ---- 3) honest no-ops: ablation of an absent path must change NOTHING ----
    m_np = mk(t, n_static=0)                        # no poi_node
    r = predict_ablated(m_np, t, days, None, dev, bs, "none", np.random.default_rng(0))
    o = predict_ablated(m_np, t, days, None, dev, bs, "static_swap", np.random.default_rng(1))
    check("static_swap is an exact no-op without poi_node (e.g. a1 checkpoints)", np.array_equal(r, o))

    m_no = mk(t, n_static=t.n_static, use_offset=False)
    r = predict_ablated(m_no, t, days, None, dev, bs, "none", np.random.default_rng(0))
    o = predict_ablated(m_no, t, days, None, dev, bs, "offset_swap", np.random.default_rng(1))
    check("offset_swap is an exact no-op without offset", np.array_equal(r, o))

    m_nh = mk(t, n_static=0, n_hyper=0)
    r = predict_ablated(m_nh, t, days, None, dev, bs, "none", np.random.default_rng(0))
    for name in ("psi_zero", "psi_shuffle"):
        o = predict_ablated(m_nh, t, days, None, dev, bs, name, np.random.default_rng(1))
        check(f"{name} is an exact no-op without a hypergraph", np.array_equal(r, o))

    # zero-start property: with the gate still at its exact-zero init, static_swap cannot change
    # anything (this is why the trained a1_offset report row is exactly +0.000)
    m_zg = mk(t, n_static=t.n_static)
    r = predict_ablated(m_zg, t, days, None, dev, bs, "none", np.random.default_rng(0))
    o = predict_ablated(m_zg, t, days, None, dev, bs, "static_swap", np.random.default_rng(1))
    check("static_swap no-op while poi_gate is at its zero init (zero-start)", np.array_equal(r, o))

    # ---- 4) authors mode: psi ablations reach hyper_raw ----
    ma = mk(t, authors=True, n_static=t.n_static)
    ma.poi_gate.data.normal_(0, 0.1)                 # trained gate (see above)
    ra = predict_ablated(ma, t, days, None, dev, bs, "none", np.random.default_rng(0))
    for name in ("psi_zero", "psi_shuffle"):
        mm = copy.deepcopy(ma)
        oa = predict_ablated(mm, t, days, None, dev, bs, name, np.random.default_rng(1))
        check(f"authors mode {name}: predictions change", not np.allclose(ra, oa),
              f"max |Δp| = {np.abs(ra - oa).max():.4f}")
    for name in ("static_swap", "offset_swap"):
        oa = predict_ablated(ma, t, days, None, dev, bs, name, np.random.default_rng(1))
        check(f"authors mode {name}: predictions change", not np.allclose(ra, oa),
              f"max |Δp| = {np.abs(ra - oa).max():.4f}")

    n_fail = sum(1 for _, ok in CHECKS if not ok)
    print(f"\n{len(CHECKS) - n_fail}/{len(CHECKS)} checks passed")
    if n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    run()
