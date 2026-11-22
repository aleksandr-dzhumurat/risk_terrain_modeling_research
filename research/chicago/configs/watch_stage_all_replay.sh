#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
host=$1 id=$2
[[ "$host" =~ ^ubuntu@[0-9.]+$ && "$id" =~ ^chicago_[0-9]{8}_taxi_r[0-9]+$ ]]
remote="project/reruns/$id"
base="data/chicago/reruns/$id"
logs="remote_logs/$id"
key="ssh -o BatchMode=yes -o ConnectTimeout=8 -i $HOME/.ssh/nebius"
mkdir -p "$base" "$logs"

sync_once() {
    rsync -rt --timeout=60 -e "$key" "$host:$remote/logs/" "$logs/" || return
    uv run --no-sync python - "$logs" "$id" >"$logs/pull-list.txt" <<'PY' || return
import re
import sys
from pathlib import Path

logs, name = Path(sys.argv[1]), sys.argv[2]
prefix = f"/home/ubuntu/project/reruns/{name}/"
paths = set()
regional = r"data/chicago/results/chicago_research/[A-Za-z0-9_]+/[0-9]{8}T[0-9]+Z"
h3 = r"data/chicago/results/geo_h3_[a-z0-9_]+/[0-9]{8}T[0-9]+Z"
for log in logs.glob("*.log"):
    lines = log.read_text(errors="replace").splitlines()
    current = None
    for line in lines:
        if line.startswith("run directory: " + prefix):
            rel = line.removeprefix("run directory: " + prefix)
            if re.fullmatch(regional, rel):
                paths.add(rel + "/")
            elif re.fullmatch(h3, rel):
                current = rel
        elif current and line.startswith("ARM_DONE ") and re.fullmatch(r"[a-z0-9_]+", line[9:]):
            paths.add(f"{current}/{line[9:]}/")
        elif line.startswith("VERIFIED_ARTIFACT ") and re.fullmatch(h3, line[18:]):
            paths.add(line[18:] + "/")
index = logs / "artifacts.txt"
if index.exists():
    for rel in index.read_text().splitlines():
        if re.fullmatch(r"(?:variants/[a-z_]+/(?:reports|results)/|data/chicago/reports/chicago_research/[a-z_]+\.(?:md|json))", rel):
            paths.add(rel)
if re.search(r"^STEP_DONE A_check ", (logs / "queue.log").read_text(), re.M):
    paths.add("data/chicago/research/taxi2023_v1/")
print("\n".join(sorted(paths)), end="\n" if paths else "")
PY
    if [[ -s "$logs/pull-list.txt" ]]; then
        rsync -rt --timeout=120 --files-from="$logs/pull-list.txt" -e "$key" "$host:$remote/" "$base/" || return
    fi
}

# Up to 24h; copy only completed artifacts. Do not restart failed training.
for ((i=0; i<=288; i++)); do
    if sync_once; then
        printf '%s %s\n' "$(date -u +%FT%TZ)" "$(grep -E '^STEP_(START|DONE|FAIL)' "$logs/queue.log" | tail -1)"
        if [[ -s "$logs/queue.log.status" ]]; then
            status=$(<"$logs/queue.log.status")
            uv run python -m unittest discover -s tests
            uv run --no-sync python - "$base" "$logs" "$status" <<'PY'
import json
import sys
from pathlib import Path

base, logs = map(Path, sys.argv[1:3]); status = sys.argv[3]
queue = (logs / 'queue.log').read_text()
if status == '0' and 'CHICAGO_REPLAY_DONE' not in queue.splitlines():
    raise SystemExit('missing terminal marker')
def link(file):
    import os
    return '[' + str(file.relative_to(base) if file.is_relative_to(base) else file.name) + '](' + os.path.relpath(file, base) + ')'
reports = sorted(p for p in base.rglob('report.md') if p != base/'report.md')
for run in (base/'data/chicago/results/chicago_research').glob('*/*/report.md'):
    manifest = json.loads(run.with_name('manifest.json').read_text())
    assert manifest['dataset_version'] == 'taxi2023_v1'
    for name in ('predictions_val.parquet', 'predictions_test.parquet'):
        assert run.with_name(name).stat().st_size > 0
for line in (logs/'pull-list.txt').read_text().splitlines():
    assert (base/line).exists(), line
reports.extend(sorted((base/'data/chicago/reports/chicago_research').glob('stage_d_*')))
body = ['# Chicago replay — deployment and artifact index', '', f'VM exit status: `{status}`.', '',
        link(logs/'queue.log'), '', '## Stage status', '```', *queue.splitlines(), '```', '', '## Reports',
        *('- '+link(p) for p in reports), '', 'This is an artifact index, not a cross-model metrics synthesis.']
(base/'report.md').write_text('\n'.join(body)+'\n')
print(base/'report.md')
PY
            [[ "$status" == 0 ]]
            exit
        fi
    fi
    if ((i < 288)); then sleep 300; fi
done
echo "Monitoring deadline reached; see $logs/queue.log" >&2
exit 1
