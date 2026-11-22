#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
log=$1
[[ "$log" =~ ^logs/h3_history_capacity_[0-9]{8}T[0-9]{6}Z\.log$ ]]
trap 'rc=$?; printf "%s\n" "$rc" >"$log.status.tmp"; mv "$log.status.tmp" "$log.status"' EXIT
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
export UV_PROJECT_ENVIRONMENT="$HOME/project/.venv" UV_NO_SYNC=1
uv run python -m research.chicago.h3_history_capacity --check-inputs
uv run python -m research.chicago.h3_history_capacity
echo H3_HISTORY_CAPACITY_DONE
