#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
stamp=$1
[[ "$stamp" =~ ^[0-9]{8}T[0-9]{6}Z$ ]]
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1
export UV_PROJECT_ENVIRONMENT="$HOME/project/.venv" UV_NO_SYNC=1
mkdir -p logs
for experiment in temporal attention; do
    log="logs/h2c_taxi_od_${experiment}_$stamp.log"
    (set -o noclobber; : >"$log")
    (
        set -e
        trap 'rc=$?; printf "%s\n" "$rc" >"$log.status.tmp"; mv "$log.status.tmp" "$log.status"' EXIT
        uv run python -m research.chicago.h3_h2c_taxi_od_learned "$experiment" --check-inputs
        uv run python -m research.chicago.h3_h2c_taxi_od_learned "$experiment"
        case "$experiment" in
            temporal) echo H3_TAXI_OD_TEMPORAL_DONE ;;
            attention) echo H3_TAXI_OD_ATTENTION_DONE ;;
        esac
    ) >>"$log" 2>&1
done
echo H3_TAXI_OD_LEARNED_QUEUE_DONE
