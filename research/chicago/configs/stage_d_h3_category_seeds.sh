#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
uv run python -m research.chicago.h3_category_seeds
echo H3_CATEGORY_SEEDS_DONE
