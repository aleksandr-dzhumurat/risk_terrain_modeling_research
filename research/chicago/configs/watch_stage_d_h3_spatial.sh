#!/usr/bin/env bash
# Pull finished arms periodically from the preemptible VM without touching the old H3 run.
set -euo pipefail
cd "$(dirname "$0")/../../.."
host="$1" log="$2"
[[ "$host" =~ ^ubuntu@[0-9.]+$ && "$log" =~ ^stage_d_h3_(spatial|h1|h1b|h2|h2b|h2c|categories|category_graph|category_seeds)_[0-9]{8}T[0-9]{6}Z\.log$ ]]
case "$log" in
    stage_d_h3_spatial_*) track=geo_h3_spatial; marker=H3_SPATIAL_DONE; module=research.chicago.h3_spatial; count=10 ;;
    stage_d_h3_h1_*) track=geo_h3_h1; marker=H3_H1_DONE; module=research.chicago.h3_h1; count=9 ;;
    stage_d_h3_h1b_*) track=geo_h3_h1b; marker=H3_H1B_DONE; module=research.chicago.h3_h1b; count=6 ;;
    stage_d_h3_h2_*) track=geo_h3_h2; marker=H3_H2_DONE; module=research.chicago.h3_h2; count=2 ;;
    stage_d_h3_h2b_*) track=geo_h3_h2b; marker=H3_H2B_DONE; module=research.chicago.h3_h2b; count=3 ;;
    stage_d_h3_h2c_*) track=geo_h3_h2c; marker=H3_H2C_DONE; module=research.chicago.h3_h2c; count=4 ;;
    stage_d_h3_categories_*) track=geo_h3_categories; marker=H3_CATEGORIES_DONE; module=research.chicago.h3_categories; count=4 ;;
    stage_d_h3_category_graph_*) track=geo_h3_category_graph; marker=H3_CATEGORY_GRAPH_DONE; module=research.chicago.h3_category_graph; count=3 ;;
    stage_d_h3_category_seeds_*) track=geo_h3_category_seeds; marker=H3_CATEGORY_SEEDS_DONE; module=research.chicago.h3_category_seeds; count=4 ;;
esac
key="ssh -o BatchMode=yes -o ConnectTimeout=8 -i $HOME/.ssh/nebius"
mkdir -p remote_logs "data/chicago/reports/$track"
local_log="remote_logs/$log"
for ((check=0; check<=36; check++)); do
    if rsync -t --timeout=45 -e "$key" "$host:project/$log" "$local_log"; then
        run=$(sed -n 's|^run directory: /home/ubuntu/project/||p' "$local_log")
        if [[ -n "$run" ]]; then
            [[ "$run" =~ ^data/chicago/results/$track/[0-9]{8}T[0-9]+Z$ ]]
            mkdir -p "$run"
            while IFS= read -r arm; do
                [[ "$arm" =~ ^[a-z0-9_]+$ ]]
                mkdir -p "$run/$arm"
                rsync -at --timeout=60 -e "$key" "$host:project/$run/$arm/" "$run/$arm/" || true
            done < <(sed -n 's/^ARM_DONE //p' "$local_log")
            if grep -qx "$marker" "$local_log" && \
                rsync -at --timeout=120 -e "$key" "$host:project/$run/" "$run/"; then
                uv run python -m unittest discover -s tests
                uv run python -m "$module" --verify "$run"
                report="data/chicago/reports/$track/${run##*/}.md"
                cp "$run/report.md" "$report"
                printf 'Verified results: %s\nReport: %s\n' "$run" "$report"
                exit 0
            fi
        fi
        status=$(ssh -o BatchMode=yes -o ConnectTimeout=8 -i "$HOME/.ssh/nebius" "$host" \
            "cat project/$log.status 2>/dev/null || true" || true)
        if [[ "$status" =~ ^[1-9][0-9]*$ ]]; then
            tail -25 "$local_log"
            exit 1
        fi
        printf '%s: %s/%s H3 arms completed on VM\n' "$(date -u +%FT%TZ)" "$(grep -c '^ARM_DONE ' "$local_log" || true)" "$count"
    fi
    if ((check < 36)); then sleep 300; fi
done
echo 'H3 monitoring deadline reached (3 hours)' >&2
exit 1
