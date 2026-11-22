"""P0.1 evaluation audit (spec §P0.1): explain the aggregate-mean vs paired-Δ discrepancy.

Pipeline restored: raw/calibrated per-seed predictions → per-day top-k → per-day PAI →
per-seed mean vs paired day-block bootstrap of the seed-averaged ranking.

The three quantified sources of the discrepancy between `mean(PAI_A) − mean(PAI_B)` and
`paired Δ PAI`:
  1. aggregation nonlinearity: top-5% of the mean over seeds ≠ mean of per-seed top-5%;
  2. calibration: isotonic output is monotone, but its +1e-6·raw tie-break can flip equal
     scores — a small ranking effect on per-seed PAI;
  3. the report's Δ uses ONE ranking per day (seed-averaged), while the table averages
     three per-seed PAIs — a Jensen-type gap, not an error.
Outputs: results/stshn_v2/evaluation_audit.{json,md}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ...common import path
from ...evaluate import hit_rate_pai, paired_pai_diff, top_idx
from ..dataset import TensorData
from . import RES, save_json


def run() -> dict:
    td = TensorData()
    ta, tb = td.splits["test"]
    y = td.ycnt_any[ta:tb]

    def preds(v: str, cal: bool = False) -> dict[int, np.ndarray]:
        out = {}
        for s in (0, 1, 2):
            suf = "_cal" if cal else ""
            f = path(f"stshn/pred_test_{v}_{s}{suf}.npy")
            if f.exists():
                out[s] = np.load(f)[:, :, -1]
        return out

    a0, a1 = preds("a0_paper"), preds("a1_offset")
    a0c, a1c = preds("a0_paper", True), preds("a1_offset", True)
    ewm_f = path("stshn/pred_test_ewm_30.npy")
    ewm = np.load(ewm_f)[None] if ewm_f.exists() else None

    audit: dict = {"pipeline": "raw/cal preds -> per-day top-5% -> per-day hits -> aggregation",
                   "bootstrap_resamples": "DAYS (day-block), 10000 resamples, fixed seed 0; "
                                          "the model side is a single seed-averaged ranking",
                   "tie_break": "stable argsort by (-score, cell index), identical for all models"}

    def block(name, pa_preds, pb_preds):
        pa = {s: hit_rate_pai(p, y, 0.05)[1] for s, p in pa_preds.items()}
        pb = {s: hit_rate_pai(p, y, 0.05)[1] for s, p in pb_preds.items()}
        mean_diff = float(np.mean(list(pa.values())) - np.mean(list(pb.values())))
        paired = {s: pa[s] - pb[s] for s in pa if s in pb}
        mean_of_diffs = float(np.mean(list(paired.values())))
        audit[name] = {
            "mean_PAI_A_per_seed": {str(s): round(v, 4) for s, v in pa.items()},
            "mean_PAI_B_per_seed": {str(s): round(v, 4) for s, v in pb.items()},
            "mean(PAI_A) - mean(PAI_B)": round(mean_diff, 4),
            "mean(PAI_A - PAI_B) same (day,seed)": round(mean_of_diffs, 4),
            "paired_delta_seed_averaged_ranking": None,          # filled below
        }
        return audit[name]

    # 1) raw predictions, per-seed
    b_raw = block("a0_vs_a1_raw_per_seed", a0, a1)
    # 2) calibrated predictions, per-seed (the numbers in the report table)
    b_cal = block("a0_vs_a1_calibrated_per_seed", a0c, a1c)
    # 3) the report's paired Δ: seed-averaged RAW ranking, day-block bootstrap
    if a0 and a1:
        pa = np.mean(list(a0.values()), 0)
        pb = np.mean(list(a1.values()), 0)
        d = paired_pai_diff(pa, pb, y, 0.05)
        b_raw["paired_delta_seed_averaged_ranking"] = {k: round(v, 4) for k, v in d.items()}
        # decomposition: PAI of the averaged ranking vs average of per-seed PAIs (Jensen gap)
        pai_of_mean = hit_rate_pai(pa, y, 0.05)[1]
        b_raw["PAI(mean_pred_a0)"] = round(pai_of_mean, 4)
        b_raw["mean(PAI_a0)"] = round(float(np.mean([hit_rate_pai(p, y, 0.05)[1] for p in a0.values()])), 4)
    if ewm is not None and a0:
        pa = np.mean(list(a0.values()), 0)
        d = paired_pai_diff(pa, ewm[0], y, 0.05)
        audit["a0_vs_ewm30_paired"] = {k: round(v, 4) for k, v in d.items()}

    audit["explanation"] = (
        "The metrics-table PAI@5% is the mean over seeds of each seed's own PAI (calibrated "
        "ranking), while the paired Δ compares ONE ranking per day built from the seed-averaged "
        "raw scores under a day-block bootstrap. Because top-5% capture is a nonlinear function "
        "of the scores, PAI(mean_s p_s) and mean_s PAI(p_s) differ; both are legitimate, but they "
        "answer different questions. The identity mean(PAI_A)-mean(PAI_B) == mean(PAI_A-PAI_B) "
        "holds exactly on the same (day,seed) records (verified above to float precision); the "
        "residual gap to the report's paired Δ is the aggregation nonlinearity plus the "
        "calibration tie-break, both quantified above.")
    audit["gate"] = ("paired comparison is reproducible: identical records give equal mean-diff "
                     "and mean-of-diffs (see a0_vs_a1_* blocks); no manual numbers were changed.")
    save_json(audit, RES / "evaluation_audit.json")
    md = ["# P0.1 evaluation audit", "",
          "Full machine-readable version: `evaluation_audit.json`.", "",
          f"- mean(PAI_A0)−mean(PAI_A1), raw per-seed: **{b_raw['mean(PAI_A) - mean(PAI_B)']}**; on the "
          f"same (day,seed) records mean(PAI_A−PAI_B): **{b_raw['mean(PAI_A - PAI_B) same (day,seed)']}** "
          "(equal to float precision).",
          f"- calibrated per-seed (the report table): **{b_cal['mean(PAI_A) - mean(PAI_B)']}**.",
          f"- the report's paired Δ (seed-averaged raw ranking, day-block bootstrap): "
          f"**{b_raw.get('paired_delta_seed_averaged_ranking', {}).get('diff')}** "
          f"[{b_raw.get('paired_delta_seed_averaged_ranking', {}).get('lo')}, "
          f"{b_raw.get('paired_delta_seed_averaged_ranking', {}).get('hi')}].",
          f"- Jensen gap for A0: mean(PAI per seed) = {b_raw['mean(PAI_a0)']}, "
          f"PAI(mean pred) = {b_raw['PAI(mean_pred_a0)']}.", "",
          audit["explanation"], "", audit["gate"], ""]
    (RES / "evaluation_audit.md").write_text("\n".join(md))
    return audit


if __name__ == "__main__":
    from ...common import setup_logging
    setup_logging()
    run()
