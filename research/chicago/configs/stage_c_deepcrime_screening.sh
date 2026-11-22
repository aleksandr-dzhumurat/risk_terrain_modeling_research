#!/usr/bin/env bash
# Predeclared seed-0 screening; advancement is decided on validation, not test.
set -euo pipefail
cd "$(dirname "$0")/../../.."
DS="${1:-v1}"
uv run python -c 'import torch; assert torch.cuda.is_available(), "CUDA required for screening"; print(torch.cuda.get_device_name())'

run() {
    uv run research/chicago/main.py train --model deepcrime_crime_only --target categories \
        --dataset-version "$DS" --window 28 --experiment-id "$1" --kwargs "$2" \
        --seeds 0 --batch-days 8 --epochs 100 --patience 15
}

run chi_deepcrime_crime_only '{}'
run chi_deepcrime_no_attention '{"use_attention":false}'
run chi_deepcrime_no_coupling '{"category_coupling":false}'
echo DEEPCRIME_SCREENING_DONE
