#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
id=$1
[[ "$id" =~ ^e_geo_retry_[0-9]{8}T[0-9]{6}Z$ ]]
snapshot=chicago_20261118_taxi2023
base="$PWD/retries/$id"
mkdir -p "$PWD/retries"
mkdir "$base"
export PYTHONUNBUFFERED=1

prepare() {
    local path=$1 layer
    mkdir -p "$path/versions/"{silver,gold}
    for layer in silver gold; do
        ln -s "$PWD/data/chicago/versions/$layer/$snapshot" "$path/versions/$layer/$snapshot"
        ln -s "versions/$layer/$snapshot/data" "$path/$layer"
    done
}
prepare "$base/street"
prepare "$base/geo_h3"
uv run python - "$base" "$snapshot" <<'PY'
import sys
from pathlib import Path
import torch
from research.chicago.geo import resolve_gold as geo_gold
from research.chicago.street import resolve_gold as street_gold
from pipelines.chicago.versions import validate_snapshot
base, snapshot = Path(sys.argv[1]), sys.argv[2]
assert torch.cuda.is_available()
for name, resolve in [('street', street_gold), ('geo_h3', geo_gold)]:
    root = base / name
    version, _ = resolve(root)
    assert version == snapshot
    s = validate_snapshot(root / 'versions/silver' / snapshot)
    g = validate_snapshot(root / 'versions/gold' / snapshot)
    assert s['version'] == g['silver_version'] == snapshot
print(f'PINNED_INPUTS_OK {snapshot} {torch.cuda.get_device_name()}')
PY
failed=0
for arm in street geo_h3; do
    echo "ARM_START $arm"
    module=geo
    if [[ "$arm" == street ]]; then module=street; fi
    if uv run python -m "research.chicago.$module" --out "$base/$arm" --stage all &&
        [[ -s "$base/$arm/reports/$arm/report.md" && -s "$base/$arm/results/$arm/metrics.json" ]]; then
        echo "ARM_DONE $arm"
    else
        echo "ARM_FAIL $arm"
        failed=1
    fi
done
if ((failed)); then exit 1; fi
echo E_GEO_RETRY_DONE
