#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
uv run python -m research.chicago.h3_category_graph
echo H3_CATEGORY_GRAPH_DONE
