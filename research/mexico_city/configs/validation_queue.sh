#!/usr/bin/env bash
# Run a predeclared list of validation configs, stopping at the first error.
set -euo pipefail
[[ $# -ge 5 ]] || { echo 'usage: validation_queue.sh <root> <dataset> <experiment> <new-log-base> <config.json>...' >&2; exit 2; }
root=$1 dataset=$2 experiment=$3 log=$4
shift 4
(set -o noclobber; : > "$log")
exec >> "$log" 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$log.status.tmp"; mv "$log.status.tmp" "$log.status"' EXIT
uv run --offline -m research.mexico_city.main --root "$root" check --dataset-version "$dataset"
for cfg in "$@"; do
    name=${cfg##*/}
    uv run --offline -m research.mexico_city.main --root "$root" train --dataset-version "$dataset" \
        --config "$cfg" --experiment-id "$experiment" --run-id "${name%.json}"
done
echo CDMX_QUEUE_DONE
