#!/usr/bin/env bash
# Run locally; preserve completed immutable arms even if the VM is preempted.
set -euo pipefail
cd "$(dirname "$0")/../../.."
host="$1" log="$2" reference="$3"
[[ "$host" =~ ^ubuntu@[0-9.]+$ && "$log" =~ ^stage_d_aggregate_h100_[0-9]{8}T[0-9]{6}Z\.log$ ]]
key="ssh -o BatchMode=yes -o ConnectTimeout=8 -i $HOME/.ssh/nebius"
mkdir -p remote_logs
local_log="remote_logs/$log"
report=data/chicago/reports/chicago_research/stage_d_aggregate.md

for ((check=0; check<37; check++)); do
    printf '%s checking %s\n' "$(date -u +%FT%TZ)" "$host"
    if rsync -t --timeout=30 -e "$key" "$host:project/$log" "$local_log"; then
        synced=true
        while IFS= read -r run; do
            if [[ "$run" =~ ^data/chicago/results/chicago_research/chi_(autost_day|graphst_day|cookie_pm|region_context_control)_[a-z_]+/[0-9]{8}T[0-9]+Z$ ]]; then
                mkdir -p "$run"
                rsync -at --timeout=60 -e "$key" "$host:project/$run/" "$run/" || synced=false
            else
                echo "Unexpected run path in queue: $run" >&2
                exit 1
            fi
        done < <(sed -n 's|^run directory: /home/ubuntu/project/||p' "$local_log")
        printf '%s/20 arms finished on VM\n' "$(grep -c '^OK chi_' "$local_log" || true)"
        if grep -qx STAGE_D_AGGREGATE_DONE "$local_log" && [[ "$synced" == true ]]; then
            uv run python -m unittest discover -s tests
            tmp=$(mktemp "${report}.XXXXXX")
            trap 'rm -f "$tmp"' EXIT
            uv run python -m research.chicago.stage_d_report "$local_log" "$reference" > "$tmp"
            mv "$tmp" "$report"
            echo "Downloaded and verified all runs; report: $report"
            exit 0
        fi
        status=$(ssh -o BatchMode=yes -o ConnectTimeout=8 -i "$HOME/.ssh/nebius" "$host" \
            "cat project/$log.status 2>/dev/null || true" || true)
        if [[ "$status" =~ ^[1-9][0-9]*$ ]]; then
            tail -25 "$local_log"
            echo "VM queue failed with status $status; completed runs were eligible for download" >&2
            exit 1
        fi
    fi
    if ((check < 36)); then sleep 300; fi
done
echo 'Monitoring deadline reached (3 hours)' >&2
exit 1
