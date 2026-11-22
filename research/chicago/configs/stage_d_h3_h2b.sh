#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
uv run python -m research.chicago.h3_h2b
echo H3_H2B_DONE
