#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
uv run python -c 'import torch; assert torch.cuda.is_available(), "CUDA required"; print(torch.cuda.get_device_name())'
uv run python -m research.chicago.h3_spatial --device cuda
echo H3_SPATIAL_DONE
