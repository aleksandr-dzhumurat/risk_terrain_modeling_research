#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
uv run python -m research.chicago.datasets.h3 --verify
uv run python -m research.chicago.h3_h1
echo H3_H1_DONE
