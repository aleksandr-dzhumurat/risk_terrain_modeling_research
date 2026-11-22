"""Research Phase 2 (docs/archive/reaseach_phase_2.md). Everything lives under results/phase2/.

10 mandatory IDs: v3_p1/p2/p3 (near-repeat / network-Hawkes / SSRS over EWM), v3_u1..u4
(cold-start urban encoders + gated), v3_h1 (ST-HSL SSL), v3_g1/g2 (HAGEN / GAT).
Primary estimand frozen in results/phase2/baseline_reconciliation.md §4.
"""
from __future__ import annotations

import json
from pathlib import Path

from ...common import ROOT

RES = ROOT / "results" / "phase2"
EXP = RES / "runs"


def run_dir(exp_id: str, fold: str, seed: str) -> Path:
    d = EXP / exp_id / fold / str(seed)
    d.mkdir(parents=True, exist_ok=True)
    return d


def arch_dir(exp_id: str) -> Path:
    d = RES / "reports" / exp_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
