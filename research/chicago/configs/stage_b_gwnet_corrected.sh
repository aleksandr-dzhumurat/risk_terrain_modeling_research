#!/usr/bin/env bash
# Rerun the original screen plus the two existing LR diagnostics, changing
# only the graph contraction. No resume or reuse of invalid checkpoints.
set -euo pipefail
cd "$(dirname "$0")/../../.."
DS="${1:-v1}"
uv run python -c 'import torch; assert torch.cuda.is_available(), "CUDA required"; print(torch.cuda.get_device_name())'

run() {
    echo "START $1"
    uv run research/chicago/main.py train --model gwnet --dataset-version "$DS" --window 28 \
        --experiment-id "$1" --lr "$2" --kwargs "$3" --seeds 0 --epochs 100 --patience 15
    echo "OK $1"
}

run chi_gwnet_adj_adp_corrected 0.003 '{"supports":["adj"],"adaptive":true}'
run chi_gwnet_adp_only_corrected 0.003 '{"supports":[],"adaptive":true}'
run chi_gwnet_od_adp_corrected 0.003 '{"supports":["od_rs"],"adaptive":true}'
run chi_gwnet_adp_lr1e3_corrected 0.001 '{"supports":[],"adaptive":true}'
run chi_gwnet_adp_lr3e4_corrected 0.0003 '{"supports":[],"adaptive":true}'
echo GWNET_CORRECTED_DONE
