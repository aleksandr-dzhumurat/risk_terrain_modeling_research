#!/usr/bin/env bash
# Fixed four-arm Stage-D pilot; no search or selection on test.
set -euo pipefail
cd "$(dirname "$0")/../../.."
DS="${1:-v1}"
uv run python -c 'import torch; assert torch.cuda.is_available(), "CUDA required"; print(torch.cuda.get_device_name())'

for mode in poi mobility concat attention; do
    echo "START chi_hafusion_mp_${mode}"
    uv run research/chicago/main.py train --model hafusion_mp --dataset-version "$DS" \
        --window 28 --seeds 0 --epochs 100 --patience 15 \
        --experiment-id "chi_hafusion_mp_${mode}" --kwargs "{\"fusion_mode\":\"${mode}\"}"
    echo "OK chi_hafusion_mp_${mode}"
done
echo HAFUSION_MP_SCREENING_DONE
