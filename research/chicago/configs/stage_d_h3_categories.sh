#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
uv run python -m research.chicago.h3_categories
echo H3_CATEGORIES_DONE
