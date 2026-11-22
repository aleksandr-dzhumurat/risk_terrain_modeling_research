#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
host=$1 name=$2
[[ "$host" =~ ^ubuntu@[0-9.]+$ && "$name" =~ ^(h2c_taxi(_od(_dual|_temporal|_attention)?)?|h3_history_capacity|h3_event_attention|h3_residual_history)_[0-9]{8}T[0-9]{6}Z\.log$ ]]
track=geo_h3_h2c_taxi
module=research.chicago.h3_h2c_taxi
marker=H3_H2C_TAXI_DONE
arm_pattern='^t[0-3]_seed[0-2]$'
verify_args=()
if [[ "$name" == h3_residual_history_* ]]; then
    track=geo_h3_residual_history
    module=research.chicago.h3_residual_history
    marker=H3_RESIDUAL_HISTORY_DONE
    arm_pattern='^(l28|l56|l112|weekly)_seed[0-2]$'
fi
if [[ "$name" == h3_event_attention_* ]]; then
    track=geo_h3_event_attention
    module=research.chicago.h3_event_attention
    marker=H3_EVENT_ATTENTION_DONE
    arm_pattern='^(mlp|last|lag|attention|attention_half)_seed[0-2]$'
fi
if [[ "$name" == h3_history_capacity_* ]]; then
    track=geo_h3_history_capacity
    module=research.chicago.h3_history_capacity
    marker=H3_HISTORY_CAPACITY_DONE
    arm_pattern='^(l(28|112)_h(32|64)|ewm_residual)_seed[0-2]$'
fi
if [[ "$name" == h2c_taxi_od_* ]]; then
    track+=_od
    module+=_od
    marker=H3_H2C_TAXI_OD_DONE
    arm_pattern='^(no_od|forward|symmetric|reverse)_seed[0-2]$'
fi
if [[ "$name" == h2c_taxi_od_dual_* ]]; then
    track+=_dual
    marker=H3_H2C_TAXI_OD_DUAL_DONE
    arm_pattern='^(no_od|inbound|outbound|dual)_seed[0-2]$'
    verify_args=(--dual)
fi
if [[ "$name" =~ ^h2c_taxi_od_(temporal|attention)_ ]]; then
    experiment=${BASH_REMATCH[1]}
    track+="_$experiment"
    module+=_learned
    case "$experiment" in
        temporal) marker=H3_TAXI_OD_TEMPORAL_DONE ;;
        attention) marker=H3_TAXI_OD_ATTENTION_DONE ;;
    esac
    arm_pattern='^(no_od|t_flat|t_decay|t_gru|t_shuffle|a_fixed|a_edge|a_state)_seed[0-2]$'
    verify_args=("$experiment")
fi
replay=chicago_20261118_taxi_r1
remote="project/reruns/$replay"
key="ssh -o BatchMode=yes -o ConnectTimeout=8 -i $HOME/.ssh/nebius"
log="remote_logs/$replay/$name"
reports=data/chicago/reports/$track
mkdir -p "$(dirname "$log")" "$reports"

sync_once() {
    local status arm run prefix="/home/ubuntu/$remote/"
    rsync -t --checksum --timeout=60 -e "$key" "$host:$remote/logs/$name" "$log" || return 3
    status=$($key -n "$host" "if test -s $remote/logs/$name.status; then cat $remote/logs/$name.status; fi") || return 3
    if [[ -n "$status" ]]; then
        rsync -t --timeout=60 -e "$key" "$host:$remote/logs/$name.status" "$log.status" || return 3
        rsync -t --checksum --timeout=60 -e "$key" "$host:$remote/logs/$name" "$log" || return 3
    fi
    run=$(sed -n "s|^run directory: $prefix||p" "$log")
    if [[ -n "$run" ]]; then
        [[ "$run" =~ ^data/chicago/results/$track/[0-9]{8}T[0-9]+Z$ ]] || return 2
        mkdir -p "$run" || return 2
        while IFS= read -r arm; do
            [[ "$arm" =~ $arm_pattern ]] || return 2
            rsync -rt --timeout=60 -e "$key" "$host:$remote/$run/$arm/" "$run/$arm/" || return 3
        done < <(sed -n 's/^ARM_DONE //p' "$log")
        if grep -Eq '^SEED_DONE [0-2]$' "$log"; then
            rsync -t --timeout=60 -e "$key" "$host:$remote/$run/report.md" "$run/report.md" || return 3
        fi
    fi
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$(tail -1 "$log")"
    if [[ "$status" == 0 ]]; then
        [[ -n "$run" ]] && grep -qx "$marker" "$log" || return 2
        rsync -rt --timeout=120 -e "$key" "$host:$remote/$run/" "$run/" || return 3
        uv run python -m "$module" "${verify_args[@]+${verify_args[@]}}" --verify "$run" || return 2
        uv run python -m unittest discover -s tests || return 2
        cp "$run/report.md" "$reports/${name%.log}.md" || return 2
        printf '\n[Exact VM log](../../../../%s) · [Full run](../../results/%s/%s/)\n' "$log" "$track" "${run##*/}" >>"$reports/${name%.log}.md"
        echo "Verified report: $reports/${name%.log}.md"
        return 0
    elif [[ -n "$status" ]]; then
        tail -20 "$log"
        return 1
    fi
    return 3
}

for ((i=0; i<=36; i++)); do
    rc=0
    sync_once || rc=$?
    if ((rc != 3)); then exit "$rc"; fi
    if ((i < 36)); then sleep 300; fi
done
echo "Monitoring deadline reached; see $log" >&2
exit 1
