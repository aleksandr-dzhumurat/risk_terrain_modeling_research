#!/usr/bin/env bash
# Run only in a fresh, isolated deployment. No historical results are overwritten.
set -euo pipefail
cd "$(dirname "$0")/../../.."
root=$PWD
ds=taxi2023_v1
snapshot=chicago_20261118_taxi2023
cfg=research/chicago/configs
mkdir -p logs variants data/chicago/reports/chicago_research
touch logs/artifacts.txt
export PYTHONUNBUFFERED=1
failed=0

step() {
    local name=$1 rc=0 log
    shift
    log="logs/$name.log"
    printf 'STEP_START %s %s\n' "$name" "$(date -u +%FT%TZ)"
    "$@" >"$log" 2>&1 || rc=$?
    if grep -Eq '^(FAIL |FOLLOWUP_DONE status=[1-9])' "$log"; then rc=1; fi
    if ((rc == 0)); then
        printf 'STEP_DONE %s %s\n' "$name" "$(date -u +%FT%TZ)"
    else
        printf 'STEP_FAIL %s rc=%s\n' "$name" "$rc"
        tail -8 "$log"
        failed=1
    fi
    return "$rc"
}
stage() { step "$@" || true; }
artifacts() { printf '%s\n' "$@" >>logs/artifacts.txt; }
regional() { uv run python -m research.chicago.main train --dataset-version "$ds" --window 28 "$@"; }
script() { bash "$cfg/$1.sh" "$ds"; }

preflight() {
    uv run python - <<'PY'
import torch
from pathlib import Path
from pipelines.chicago.versions import validate_snapshot, digest
assert torch.cuda.is_available()
print(torch.cuda.get_device_name())
p=Path('data/chicago'); version='chicago_20261118_taxi2023'
s=validate_snapshot(p/'versions/silver'/version)
g=validate_snapshot(p/'versions/gold'/version)
assert g['silver_version']==version
assert s['inputs']['bronze/trips/taxi-2023.json']==digest(p/'bronze/trips/taxi-2023.json')
PY
    uv run python -m research.chicago.datasets.h3 --verify
    uv run python -m research.chicago.h3_h2b --check-inputs
    uv run python -m research.chicago.h3_h2c --check-inputs
}

step 00_preflight uv run python -m unittest discover -s tests
export -f preflight
step 01_pinned_inputs bash -e -c preflight
step A_build uv run python -m research.chicago.main build --dataset-version "$ds" --silver-version "$snapshot" --gold-version "$snapshot"
step A_check uv run python -m research.chicago.main check --dataset-version "$ds"
stage A_gru regional --model gru --experiment-id gru_L28
stage A_tcn regional --model tcn --experiment-id tcn_L28
stage B_screen script stage_b_screening
stage B_finals_historical_configs script stage_b_finals
stage B_gwnet_corrected script stage_b_gwnet_corrected
stage BC_holdout script stage_bc_followup
stage C_screen script stage_c_screening
stage C_finals script stage_c_finals
stage C_hagen_plain regional --model hagen --target categories --experiment-id chi_hagen_plain_final --kwargs '{"supports":["adj"],"use_adaptive":false,"homophily_weight":0,"category_head":false}'
stage C_hagen_interaction regional --model hagen --target categories --experiment-id chi_hagen_interact_final --kwargs '{"supports":["adj"],"use_adaptive":false,"homophily_weight":0,"category_head":true}'
stage C_static regional --model static --target categories --experiment-id chi_static_categories
stage C_stshn script stage_c_stshn
stage C_sthsl_mist script stage_c2_screening
stage C_hetero_temporal regional --model hetero_temporal --target categories --experiment-id chi_ht_final --kwargs '{"n_categories":26}'
stage C_deepcrime script stage_c_deepcrime_screening
multiview() {
    local view
    for view in gru_L28 chi_hagen_interact_final chi_ht_final; do
        compgen -G "data/chicago/results/chicago_research/$view/*/manifest.json" >/dev/null || return 1
    done
    uv run python -m research.chicago.multiview --dataset-version "$ds"
}
if step D_multiview multiview; then artifacts data/chicago/reports/chicago_research/stage_d_multiview.json; fi
stage D_hafusion script stage_d_hafusion_mp
if step D_aggregate script stage_d_aggregate; then
    ref=$(sed -n 's/^run directory: //p' logs/A_gru.log | tail -1)
    if [[ -n "$ref" && -f "$ref/manifest.json" ]]; then
        report=data/chicago/reports/chicago_research/stage_d_aggregate.md
        if uv run python -m research.chicago.stage_d_report logs/D_aggregate.log "$ref" --version "$ds" >"$report.tmp"; then
            mv "$report.tmp" "$report"
            artifacts "$report"
        else
            echo 'STEP_FAIL D_aggregate_report'; failed=1
        fi
    else
        echo 'STEP_FAIL D_aggregate_report missing A_gru'; failed=1
    fi
fi

h3() {
    local name=$1 module=$2 path
    bash "$cfg/stage_d_h3_$name.sh" || return
    path=$(sed -n 's/^run directory: //p' "logs/H3_$name.log" | head -1)
    case "$path" in "$root"/data/chicago/results/geo_h3_*/*) ;; *) return 1;; esac
    uv run python -m "research.chicago.$module" --verify "$path" || return
    printf 'VERIFIED_ARTIFACT %s\n' "${path#"$root/"}"
}
stage H3_spatial h3 spatial h3_spatial
stage H3_h1 h3 h1 h3_h1
stage H3_h1b h3 h1b h3_h1b
stage H3_h2 h3 h2 h3_h2
stage H3_h2b h3 h2b h3_h2b
stage H3_h2c h3 h2c h3_h2c
stage H3_categories h3 categories h3_categories
stage H3_category_graph h3 category_graph h3_category_graph
if grep -q '^VERIFIED_ARTIFACT ' logs/H3_categories.log; then
    export CHICAGO_CATEGORY_SEED0=$(sed -n 's/^VERIFIED_ARTIFACT data\/chicago\///p' logs/H3_categories.log)
    stage H3_category_seeds h3 category_seeds h3_category_seeds
else
    echo 'STEP_FAIL H3_category_seeds missing verified seed 0'; failed=1
fi

variant() {
    local name=$1 module=$2 path
    shift 2
    path="variants/$name"
    mkdir -p "$path/bronze" "$path/versions/"{silver,gold} || return
    ln -s "$root/data/chicago/versions/silver/$snapshot" "$path/versions/silver/$snapshot" || return
    ln -s "$root/data/chicago/versions/gold/$snapshot" "$path/versions/gold/$snapshot" || return
    ln -s "versions/silver/$snapshot/data" "$path/silver" || return
    ln -s "versions/gold/$snapshot/data" "$path/gold" || return
    ln -s "$root/data/chicago/bronze/boundaries" "$path/bronze/boundaries" || return
    ln -s "$root/data/chicago/bronze/osm" "$path/bronze/osm" || return
    uv run python -m "research.chicago.$module" --out "$path" --stage all "$@"
}
if step E_street variant street street; then artifacts variants/street/reports/ variants/street/results/; fi
if step legacy_relational_minimal variant relational_minimal graph; then artifacts variants/relational_minimal/reports/ variants/relational_minimal/results/; fi
if step legacy_relational_od variant relational_od graph --with-od; then artifacts variants/relational_od/reports/ variants/relational_od/results/; fi
if step legacy_geo variant geo geo; then artifacts variants/geo/reports/ variants/geo/results/; fi
printf '%s\n' 'NOT_RUN: F/G; unimplemented full E; H3 DCRNN/HAGEN/ST-SHN/H2b-SSL; H2c C3/C4.'
if ((failed)); then echo CHICAGO_REPLAY_PARTIAL; exit 1; fi
echo CHICAGO_REPLAY_DONE
