#!/usr/bin/env bash
# Exploratory follow-up on pinned research v1. No test-based model selection.
set -euo pipefail
cd "$(dirname "$0")/../../.."
DS="${1:-v1}"
uv run python -c 'import torch; assert torch.cuda.is_available(), "CUDA required"; print(torch.cuda.get_device_name())'

failed=0
run() {
    local exp="$1" model="$2"
    shift 2
    echo "START $exp"
    if uv run research/chicago/main.py train --model "$model" --dataset-version "$DS" \
        --window 28 --experiment-id "$exp" "$@"; then
        echo "OK $exp"
    else
        echo "FAIL $exp"
        failed=1
    fi
}

# Holdout uses the already frozen v1 citywide train vocabulary, so the two
# category runs are fixed-vocabulary, transductive diagnostics, not strict cold start.
run gru_L28_holdout_followup gru --protocol spatial_holdout --seeds 0 1 2
run chi_mcgru_holdout_followup mc_gru --protocol spatial_holdout --target categories --seeds 0 1 2
run chi_hagen_holdout_followup hagen --protocol spatial_holdout --target categories --seeds 0 1 2 \
    --kwargs '{"supports":["adj"],"use_adaptive":false,"homophily_weight":0,"category_head":true}'

# Keep the original adaptive-only graph fixed and isolate the learning rate.
# Decide whether to run three-seed finals only after inspecting validation results.
run chi_gwnet_adp_lr1e3_screen gwnet --lr 0.001 --seeds 0 --kwargs '{"supports":[],"adaptive":true}'
run chi_gwnet_adp_lr3e4_screen gwnet --lr 0.0003 --seeds 0 --kwargs '{"supports":[],"adaptive":true}'

echo "FOLLOWUP_DONE status=$failed"
exit "$failed"
