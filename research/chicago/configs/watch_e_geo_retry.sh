#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
host=$1 id=$2
[[ "$host" =~ ^ubuntu@[0-9.]+$ && "$id" =~ ^e_geo_retry_[0-9]{8}T[0-9]{6}Z$ ]]
replay=chicago_20261118_taxi_r1
remote="project/reruns/$replay"
base="data/chicago/reruns/$replay/retries/$id"
logs="remote_logs/$replay"
log="$logs/$id.log"
key="ssh -o BatchMode=yes -o ConnectTimeout=8 -i $HOME/.ssh/nebius"
mkdir -p "$base" "$logs"

sync_once() {
    local arm graph dir status=running
    rsync -rt --checksum --timeout=60 -e "$key" "$host:$remote/logs/$id.log" "$log" || return
    if ssh -n -o BatchMode=yes -o ConnectTimeout=8 -i "$HOME/.ssh/nebius" "$host" "test -s $remote/logs/$id.log.status"; then
        rsync -rt --timeout=60 -e "$key" "$host:$remote/logs/$id.log.status" "$log.status" || return
        # Refresh after observing the atomic exit status so terminal markers cannot be missed.
        rsync -rt --checksum --timeout=60 -e "$key" "$host:$remote/logs/$id.log" "$log" || return
        status=$(<"$log.status")
    fi
    for arm in street geo_h3; do
        if grep -Fxq "ARM_DONE $arm" "$log"; then
            graph=graph_street
            if [[ "$arm" == geo_h3 ]]; then graph=graph_geo; fi
            mkdir -p "$base/$arm" || return
            for dir in "$graph" reports results; do
                rsync -rt --timeout=120 -e "$key" \
                    "$host:$remote/retries/$id/$arm/$dir/" "$base/$arm/$dir/" || return
            done
        fi
    done
    uv run --no-sync python - "$base" "$log" "$status" <<'PY' || return
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

from pipelines.chicago.versions import digest

base, log = map(Path, sys.argv[1:3])
status = sys.argv[3]
lines = log.read_text().splitlines()
if status == '0' and not {'ARM_DONE street', 'ARM_DONE geo_h3', 'E_GEO_RETRY_DONE'}.issubset(lines):
    raise ValueError('Successful exit without both completion markers')
body = ['# Chicago E v1 and legacy geo retry', '', f'VM status: `{status}`.', '',
        f'[Exact VM log]({os.path.relpath(log, base)}) · [Previous queue index](../../report.md)', '']
for arm, label, graph, level, key in (
    ('street', 'E v1 street', 'graph_street', 'street', 'gat_ensemble'),
    ('geo_h3', 'Legacy geo', 'graph_geo', 'hex', 'gru_ensemble'),
):
    if f'ARM_DONE {arm}' not in lines:
        state = 'failed' if f'ARM_FAIL {arm}' in lines else 'not completed'
        body.append(f'- {label}: {state}.')
        continue
    root = base / arm
    manifest = json.loads((root / graph / 'manifest.json').read_text())
    assert manifest['gold_version'] == 'chicago_20261118_taxi2023'
    for artifact, sha in manifest.get('artifacts', {}).items():
        assert digest(root / graph / artifact) == sha, artifact
    days = pl.read_parquet(root / graph / 'days.parquet').sort('day_index')
    assert days['day'].dt.year().to_list() == [2023]*365 + [2024]*366 + [2025]*365
    assert days['split'].to_list() == ['train']*365 + ['validation']*366 + ['test']*365
    metrics = json.loads((root / 'results' / arm / 'metrics.json').read_text())[level]
    model, baseline = (metrics[name]['pai@5%'] for name in (key, 'ewm30'))
    assert math.isfinite(model) and math.isfinite(baseline)
    report = root / 'reports' / arm / 'report.md'
    assert report.stat().st_size > 0
    if arm == 'geo_h3':
        x = np.load(root / graph / 'X.npy', mmap_mode='r')
        keys = (days.filter(pl.col('split') == 'test')
                .join(pl.read_parquet(root / graph / 'hex_index.parquet').select('hex_index', 'h3_cell', 'area'), how='cross')
                .sort('day_index', 'hex_index'))
        for name in ['predictions_test', *(f'pred_test_gru_seed{i}' for i in range(3))]:
            p = pl.read_parquet(root / 'results' / arm / f'{name}.parquet').sort('day_index', 'hex_index')
            assert p.select(keys.columns).equals(keys), name
            assert np.array_equal(p['y'].to_numpy(), x[-365:, :, 0].reshape(-1)), name
            assert np.isfinite(p['pred'].to_numpy()).all(), name
    body.append(f'- [{label} report]({report.relative_to(base)}): verified; exploratory test PAI@5% '
                f'`{model:.3f}` vs its own EWM-30 `{baseline:.3f}`.')
body += ['', 'Street and H3 scores use different units and are not directly comparable.']
tmp = base / 'report.md.tmp'
tmp.write_text('\n'.join(body) + '\n')
tmp.replace(base / 'report.md')
PY
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$(tail -1 "$log")"
}

# Check immediately, then every five minutes for up to three hours.
for ((i=0; i<=36; i++)); do
    if sync_once && [[ -s "$log.status" ]]; then
        uv run python -m unittest discover -s tests
        [[ $(<"$log.status") == 0 ]]
        exit
    fi
    if ((i < 36)); then sleep 300; fi
done
echo "Monitoring deadline reached; see $log" >&2
exit 1
