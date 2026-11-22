#!/usr/bin/env bash
# Prespecified regional Stage D screening (seed 0, full, total, L28).
set -euo pipefail
cd "$(dirname "$0")/../../.."
ds="${1:-v1}"
epochs=100
suffix=""
if [[ "${2:-}" == "smoke" ]]; then
    epochs=1
    suffix="_cpu_smoke"
elif [[ "${2:-}" != "local" ]]; then
    uv run python -c 'import torch; assert torch.cuda.is_available(), "CUDA required"; print(torch.cuda.get_device_name())'
fi

arm() {
    local family="$1" mode="$2" id="chi_${1}_${2}${suffix}"
    echo "START ${id}"
    uv run research/chicago/main.py train --model "$family" --dataset-version "$ds" \
        --window 28 --seeds 0 --epochs "$epochs" --patience 15 --experiment-id "$id" \
        --kwargs "{\"representation_mode\":\"${mode}\"}"
    echo "OK ${id}"
}

arm region_context_control none
for mode in learned fixed no_contrast random no_poi no_mobility; do arm autost_day "$mode"; done
for mode in full no_adv no_cross random no_poi no_mobility; do arm graphst_day "$mode"; done
for mode in shared_unique shared unique concat poi mobility random; do arm cookie_pm "$mode"; done
echo STAGE_D_AGGREGATE_DONE
