"""ST-SHN v2 experiments (docs/archive/STSHN_ARCHITECTURE_EXPERIMENTS.md).

Everything lives under results/stshn_v2/; legacy data/lima/h3/res8/stshn/ is read-only for v2.
Families: r* (residual over EWM), c* (cold start), g* (graphs), b* (boosting baselines).
"""
from __future__ import annotations

import json
from pathlib import Path

from ...common import ROOT

RES = ROOT / "results" / "stshn_v2"
EXP = RES / "experiments"


def exp_dir(exp_id: str, seed: int) -> Path:
    d = EXP / exp_id / f"seed_{seed}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def arch_dir(exp_id: str) -> Path:
    d = RES / "reports" / exp_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str))
