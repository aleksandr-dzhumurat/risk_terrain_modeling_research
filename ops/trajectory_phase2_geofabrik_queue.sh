#!/usr/bin/env bash
# Run new v2 experts against the pinned v1 Phase 1 backbones.
set -euo pipefail
umask 077
queue=$(cd -- "$(dirname -- "$0")" && pwd)
id=${queue##*/}
[[ $id =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,40}$ ]]
trap 'rc=$?; printf "%s\n" "$rc" > "$queue/run.status.tmp"; mv "$queue/run.status.tmp" "$queue/run.status"' EXIT
base="$HOME/project/data/trajectories"
exec 9>"$base/.phase2-gpu.lock"
flock -n 9
[[ $# == 2 && $1 =~ ^[a-f0-9]{64}$ && $2 =~ ^[a-f0-9]{64}$ ]]
export PATH="$HOME/.local/bin:$PATH"
export VIRTUAL_ENV="$HOME/project/.venv"

stage() (
    local city=$1 kind=$2 steps=$3 interval=$4 digest=$5
    local run="runs/$id-$city-$kind" checkpoint pids final
    local prev="$base/bundles/$city-roads-v1-native/runs/$city-backbone-20261121"
    checkpoint="$prev/checkpoints/ckpt_step_020000.pt"
    [[ $(cat "$prev/run.status") == 0 ]]
    grep -qx TRAIN_DONE "$prev/train.log"
    printf '%s  %s\n' "$digest" "$checkpoint" | sha256sum --strict --check --quiet
    cd "$base/bundles/$city-roads-v2"
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    if [[ -n $pids ]]; then echo "GPU_BUSY $pids" >&2; exit 1; fi
    mkdir -p runs
    mkdir "$run"
    echo "STAGE_STARTED $city $kind $id-$city-$kind"
    bash ops/run_trajectory_training.sh --worker "$run" v2 2 --region "$city" \
        --backbone "$checkpoint" --steps "$steps" --batch 1 --checkpoint-every "$interval" > "$run/train.log" 2>&1
    [[ $(cat "$run/run.status") == 0 ]]
    grep -qx EXPERT_DONE "$run/train.log"
    grep -q '^EXPERT_START .*device=cuda' "$run/train.log"
    printf -v final '%s/checkpoints/expert_step_%06d.pt' "$run" "$steps"
    test -s "$final"
    sha256sum "$final"
    echo "STAGE_DONE $city $kind $id-$city-$kind"
)

echo "QUEUE_STARTED $id"
stage beijing smoke 5 5 "$1"
stage beijing full 5000 1000 "$1"
if [[ ! -f $base/bundles/porto-roads-v2/SHA256SUMS ]]; then
    echo WAIT_PORTO_BUNDLE
    deadline=$((SECONDS + 2700))
    until [[ -f $base/bundles/porto-roads-v2/SHA256SUMS ]]; do
        if (( SECONDS >= deadline )); then echo PORTO_BUNDLE_TIMEOUT >&2; exit 1; fi
        sleep 20
    done
fi
stage porto smoke 5 5 "$2"
stage porto full 5000 1000 "$2"
echo PHASE2_QUEUE_DONE
