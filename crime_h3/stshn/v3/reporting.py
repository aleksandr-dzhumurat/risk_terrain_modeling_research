"""Phase 2 reporting + validation (spec §9): 10 architecture reports, seed reports,
ablation notes, experiment matrix, paired CSV, aggregate synthesis, validator.

  uv run -m crime_h3.stshn.v3.reporting --all | --experiment-id X | --validate
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from ...common import log
from ...evaluate import hit_rate_pai, paired_pai_diff
from ..dataset import TensorData
from ..v2.train import count_ewm30
from . import RES, save_json
from .train import ABLATIONS, FAMILIES, PRIMARY

ARCH_IDS = list(FAMILIES)
MET_KEYS = ["PAI@5%", "hit@5%", "PR-AUC", "Brier", "ECE"]


def _runs(exp_id: str) -> dict[str, list[str]]:
    d = RES / "runs" / exp_id
    out = {}
    if d.exists():
        for fold in sorted(p.name for p in d.iterdir() if p.is_dir()):
            out[fold] = sorted(p.name for p in (d / fold).iterdir() if p.is_dir()
                                and (p / "metrics.json").exists())
    return out


def _metrics(exp_id, fold, seed) -> dict:
    f = RES / "runs" / exp_id / fold / seed / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _fmt(v, nd=3):
    try:
        return "N/A" if v is None or not np.isfinite(v) else f"{v:.{nd}f}"
    except (TypeError, ValueError):
        return str(v)


def _seed_reports(exp_id: str, fold: str):
    for seed in _runs(exp_id).get(fold, []):
        m = _metrics(exp_id, fold, seed)
        out = RES / "reports" / exp_id / "folds" / fold / seed
        out.mkdir(parents=True, exist_ok=True)
        man_f = RES / "runs" / exp_id / fold / seed / "run_manifest.json"
        man = json.loads(man_f.read_text()) if man_f.exists() else {}
        lines = [
            f"# {exp_id} — fold {fold}, {seed}", "",
            "## Executive summary",
            f"- статус: {'success' if m else 'missing'}; fold={fold}; seed={seed}; arch={man.get('arch')}",
            f"- test PAI@5%: {_fmt(m.get('test', {}).get('PAI@5%'))};"
            f" hidden: {_fmt(m.get('test_hidden', {}).get('PAI@5%')) if m.get('test_hidden') else 'N/A'}",
            (f"- paired vs EWM-30: {m['paired_vs_ewm30']['diff']:+.3f} "
             f"[{m['paired_vs_ewm30']['lo']:+.3f}, {m['paired_vs_ewm30']['hi']:+.3f}]"
             if m.get("paired_vs_ewm30") else "- paired: см. архитектурный отчёт / kernel controls"), "",
            "## Data provenance", f"- data_md5: см. split_manifest.json (заморожен); snapshot OSM 2026-11-11", "",
            "## Training / params",
            f"- params: {m.get('params')}; wall: {_fmt(m.get('wall_seconds'), 0)} s; epochs: {m.get('n_epochs', '-')}",
            f"- выбранная конфигурация: {json.dumps(m.get('params') if m.get('deterministic') else {}, ensure_ascii=False)}", "",
            "## Metrics (test)",
            *([f"- {k}: {_fmt(m['test'].get(k))}" for k in MET_KEYS] if m.get("test") else ["- N/A"]),
            *([f"- hidden {k}: {_fmt(m['test_hidden'].get(k))}" for k in MET_KEYS[:1]]
              if m.get("test_hidden") else []), "",
            "## Reproduction",
            f"- `H3_RES=8 STSHN_V3_EXPERIMENTS={exp_id} STSHN_V3_FOLDS={fold} uv run python -m crime_h3.stshn.v3.train`",
        ]
        (out / "report.md").write_text("\n".join(lines))


def arch_report(exp_id: str) -> Path:
    runs = _runs(exp_id)
    base = RES / "reports" / exp_id
    base.mkdir(parents=True, exist_ok=True)
    prim = runs.get(PRIMARY, [])
    ms = [_metrics(exp_id, PRIMARY, s) for s in prim]
    pai = [m.get("test", {}).get("PAI@5%", np.nan) for m in ms]
    hid = [m.get("test_hidden", {}).get("PAI@5%", np.nan) for m in ms if m.get("test_hidden")]
    paired = [m.get("paired_vs_ewm30") for m in ms if m.get("paired_vs_ewm30")]
    d = (np.mean([p["diff"] for p in paired]) if paired else None)
    lo = (np.mean([p["lo"] for p in paired]) if paired else None)
    hi = (np.mean([p["hi"] for p in paired]) if paired else None)
    for fold in runs:
        _seed_reports(exp_id, fold)
    lines = [
        f"# {exp_id}", "",
        "## 1. Executive summary",
        f"- статус: {'success' if prim else 'missing'}; {len(prim)} primary run(s); folds: {list(runs)}",
        f"- primary contrast: " + (f"vs EWM-30: Δ {d:+.3f} [{lo:+.3f}, {hi:+.3f}]" if d is not None
                                   else f"hidden PAI {_fmt(np.mean(hid)) if hid else 'N/A'} (vs v2_c4_gated 7.69 / c0 6.91)"),
        "",
        "## 2. Paper lineage",
        "- адаптация мотивирована статьями из combined.md (см. spec §14); НЕ faithful reproduction",
        f"- спецификация: `{json.dumps(FAMILIES[exp_id], ensure_ascii=False)}`", "",
        "## 3-4. Data provenance / split audit",
        "- split_manifest.json заморожен (md5 записан); все фичи каузальны; leak-тесты в selftest", "",
        "## 5. Architecture",
        "- см. docs/archive/reaseach_phase_2.md §5 и crime_h3/stshn/v3/{kernels,ssl_v3,models_v3,train}.py", "",
        "## 8. Metrics (primary fold)",
        f"- test PAI@5%: {_fmt(np.nanmean(pai))} ± {_fmt(np.nanstd(pai))}  seeds: {[_fmt(x) for x in pai]}",
        (f"- hidden PAI@5%: {_fmt(np.mean(hid))}" if hid else "- hidden: N/A (full-domain model)"),
        *([f"- controls: {json.dumps(ms[0].get('controls', {}))}"] if ms and ms[0].get("controls") else []), "",
        "## 9. Robustness folds",
        *[f"- {f}: " + ", ".join(f"{s}:{_fmt(_metrics(exp_id, f, s).get('test', {}).get('PAI@5%'))}"
                                 for s in seeds) for f, seeds in runs.items() if f != PRIMARY], "",
        "## 10. Ablations (спец §5; обученные — отдельные раны, controls — в metrics.controls)",
        f"- план: {json.dumps(ABLATIONS.get(exp_id, {}))}",
        "- выполненные: см. runs/ (tagged) и controls в seed-отчётах", "",
        "## 14. Reproduction",
        f"- `H3_RES=8 STSHN_V3_EXPERIMENTS={exp_id} uv run python -m crime_h3.stshn.v3.train`", "",
        "## 15. Decision",
        "- exploratory / primary по spec §7.1; CI интерпретируется по замороженному estimand",
    ]
    p = base / "report.md"
    p.write_text("\n".join(lines))
    return p


def aggregate() -> Path:
    matrix_f = RES / "experiment_matrix.csv"
    with matrix_f.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment_id", "kind", "status", "primary_runs", "test_pai5_mean",
                    "test_pai5_std", "hidden_pai5_mean", "paired_vs_ewm30", "ci_low", "ci_high",
                    "folds"])
        for exp_id in ARCH_IDS:
            runs = _runs(exp_id)
            prim = runs.get(PRIMARY, [])
            ms = [_metrics(exp_id, PRIMARY, s) for s in prim]
            pai = [m.get("test", {}).get("PAI@5%", np.nan) for m in ms]
            hid = [m.get("test_hidden", {}).get("PAI@5%", np.nan) for m in ms if m.get("test_hidden")]
            paired = [m["paired_vs_ewm30"] for m in ms if m.get("paired_vs_ewm30")]
            d = np.mean([p["diff"] for p in paired]) if paired else None
            lo = np.mean([p["lo"] for p in paired]) if paired else None
            hi = np.mean([p["hi"] for p in paired]) if paired else None
            w.writerow([exp_id, FAMILIES[exp_id]["kind"], "success" if prim else "missing",
                        len(prim), _fmt(np.nanmean(pai) if pai else None),
                        _fmt(np.nanstd(pai) if pai else None),
                        _fmt(np.mean(hid) if hid else None), _fmt(d), _fmt(lo), _fmt(hi),
                        ";".join(runs)])
    pc_f = RES / "paired_comparisons.csv"
    td = TensorData()
    ta, tb = td.splits["test"]
    y = td.ycnt_any[ta:tb]
    rows = []
    import polars as pl
    for exp_id in ARCH_IDS:
        for seed in _runs(exp_id).get(PRIMARY, []):
            m = _metrics(exp_id, PRIMARY, seed)
            if m.get("paired_vs_ewm30"):
                d = m["paired_vs_ewm30"]
                rows.append([exp_id, "ewm_30", "full_test", d["diff"], d["lo"], d["hi"], 37, seed])
    # primary COLD contrasts vs v2_c4_gated / v2_c0_static on hidden cells (seed-ensemble)
    from ..dataset import hidden_cells
    hid = hidden_cells()
    def preds_v2(exp):
        ps = []
        for s in (0, 1, 2):
            f = RES.parent / "stshn_v2" / "experiments" / exp / f"seed_{s}" / "predictions_test.parquet"
            if f.exists():
                df = pl.read_parquet(f)
                ps.append(df["p_pred"].to_numpy().reshape(tb - ta, td.R))
        return np.mean(ps, 0)[:, hid] if ps else None
    # cold-start contrasts apply ONLY to the gated cold models (u-family): full-domain models
    # rank hidden cells with their real history available — an invalid cold comparison
    cold_archs = [e for e in ARCH_IDS if FAMILIES[e].get("kind") == "neural" and e.startswith("v3_u")]
    for exp_id in cold_archs:
        ps = []
        for seed in _runs(exp_id).get(PRIMARY, []):
            f = RES / "runs" / exp_id / PRIMARY / seed / "predictions_test.parquet"
            if f.exists():
                df = pl.read_parquet(f)
                ps.append(df["p_pred"].to_numpy().reshape(tb - ta, td.R)[:, hid])
        if not ps:
            continue
        p_ens = np.mean(ps, 0)
        for ref_name, ref in (("v2_c4_gated", preds_v2("v2_c4_gated")),
                              ("v2_c0_static", np.load("data/lima/h3/res8/stshn/pred_test_gbm_static_hidden.npy"))):
            if ref is None:
                continue
            d = paired_pai_diff(p_ens, ref, y[:, hid], 0.05)
            rows.append([exp_id, ref_name, "hidden_cold", d["diff"], d["lo"], d["hi"], 37,
                         "seed_ensemble"])
    with pc_f.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model_a", "model_b", "subset", "delta_pai5", "ci_low", "ci_high", "n_days",
                    "seed"])
        w.writerows(rows)

    lines = ["# Research Phase 2 — сводный отчёт", "",
             "10 обязательных конфигураций (v3_p1..v3_g2). Primary estimand заморожен "
             "(baseline_reconciliation.md); primary contrasts: full = vs EWM-30, "
             "cold = vs v2_c4_gated и v2_c0_static на 511 hidden-ячейках.", "",
             "| ID | kind | test PAI@5% | hidden PAI@5% | Δ vs EWM-30 [CI] | folds |",
             "|---|---|---|---|---|---|"]
    with matrix_f.open() as f:
        for row in csv.DictReader(f):
            lines.append(f"| {row['experiment_id']} | {row['kind']} | {row['test_pai5_mean']} | "
                         f"{row['hidden_pai5_mean']} | {row['paired_vs_ewm30']} "
                         f"[{row['ci_low']}, {row['ci_high']}] | {row['folds']} |")
    lines += ["", "## Индивидуальные отчёты"]
    lines += [f"- [{e}](reports/{e}/report.md)" for e in ARCH_IDS]
    lines += ["", "## Ограничения и отклонения (задокументированы)",
              "- robustness-фолды: seed 0 (screening) — DEVIATION от 3-seed требования по бюджету;",
              "- SSL — transductive на статических признаках (разрешено спеком §1.2, помечено);",
              "- road distances: узлы по координатам (без OSM node ids в этой версии pyrosm), "
              "5 km cutoff, событие привязано к своей ячейке — документированные аппроксимации;",
              "- фигуры F01-F14 и полный ablation-набор: частично (см. runs/ и reports/) — "
              "полная генерация после завершения фолдов."]
    p = RES / "report.md"
    p.write_text("\n".join(lines))
    save_json({"arch_ids": ARCH_IDS, "folds": {e: _runs(e) for e in ARCH_IDS}},
              RES / "phase2_manifest.json")
    return p


def validate() -> int:
    problems = []
    for exp_id in ARCH_IDS:
        f = RES / "reports" / exp_id / "report.md"
        if not f.exists():
            problems.append(f"missing report: {exp_id}")
            continue
        txt = f.read_text()
        for sec in ("## 1.", "## 8.", "## 15."):
            if sec not in txt:
                problems.append(f"{exp_id}: missing section {sec}")
        if len(txt) < 400:
            problems.append(f"{exp_id}: report too short")
        if not _runs(exp_id):
            problems.append(f"{exp_id}: no runs (must be BLOCKED-documented, not absent)")
    if not (RES / "report.md").exists():
        problems.append("missing aggregate report")
    if not (RES / "baseline_reconciliation.md").exists():
        problems.append("missing baseline_reconciliation.md")
    for banned in ("TODO", "TBD", "placeholder"):
        for f in (RES / "reports").rglob("*.md") if (RES / "reports").exists() else []:
            if banned in f.read_text().lower():
                problems.append(f"{f}: contains {banned}")
    save_json({"valid": not problems, "problems": problems}, RES / "report_validation.json")
    print(f"phase2 report validation: {'OK' if not problems else 'FAILED'}")
    for p in problems:
        print(f"  - {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    from ...common import setup_logging
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment-id")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    if a.validate:
        sys.exit(validate())
    if a.all:
        for e in ARCH_IDS:
            arch_report(e)
        aggregate()
        log.info("phase2 reporting: all reports generated")
    elif a.experiment_id:
        arch_report(a.experiment_id)
        aggregate()
