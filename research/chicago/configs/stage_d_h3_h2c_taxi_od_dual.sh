#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
export UV_PROJECT_ENVIRONMENT="$HOME/project/.venv" UV_NO_SYNC=1
uv run python -m research.chicago.h3_h2c_taxi_od --dual --check-inputs
uv run python -m research.chicago.h3_h2c_taxi_od --dual
echo H3_H2C_TAXI_OD_DUAL_DONE
