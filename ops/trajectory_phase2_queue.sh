#!/usr/bin/env bash
# Run sequentially on the training VM from an exclusive queue directory.
set -euo pipefail
umask 077
queue_dir=$(cd -- "$(dirname -- "$0")" && pwd)
trap 'rc=$?; printf "%s\n" "$rc" > "$queue_dir/run.status.tmp"; mv "$queue_dir/run.status.tmp" "$queue_dir/run.status"' EXIT
exec 9>"$HOME/project/data/trajectories/.phase2-gpu.lock"
flock -n 9

porto_hash=$1
beijing_hash=$2
queue_id=${queue_dir##*/}
[[ $queue_id =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,40}$ ]]
[[ $porto_hash =~ ^[a-f0-9]{64}$ && $beijing_hash =~ ^[a-f0-9]{64}$ ]]
bundles="$HOME/project/data/trajectories/bundles"
export VIRTUAL_ENV="$HOME/project/.venv"
export PATH="$HOME/.local/bin:$PATH"

verify_backbone() (
    cd "$bundles/$1-roads-v1-native"
    local base="runs/$1-backbone-20261121"
    [[ $(cat "$base/run.status") == 0 ]]
    grep -qx TRAIN_DONE "$base/train.log"
    printf '%s  %s\n' "$2" "$base/checkpoints/ckpt_step_020000.pt" | sha256sum --strict --check --quiet
)

stage() (
    local city=$1 kind=$2 steps=$3 interval=$4
    local id="$queue_id-$city-$kind" path
    path="runs/$id"
    cd "$bundles/$city-roads-v1-native"
    local gpu_pids
    gpu_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    if [[ -n $gpu_pids ]]; then
        echo "GPU_BUSY $gpu_pids" >&2
        exit 1
    fi
    mkdir -p runs
    mkdir "$path"
    printf 'STAGE_STARTED %s %s %s\n' "$city" "$kind" "$id"
    bash ops/run_trajectory_training.sh --worker "$path" v1 2 --region "$city" \
        --backbone "runs/$city-backbone-20261121/checkpoints/ckpt_step_020000.pt" \
        --steps "$steps" --batch 1 --checkpoint-every "$interval" >"$path/train.log" 2>&1
    [[ $(cat "$path/run.status") == 0 ]]
    grep -qx EXPERT_DONE "$path/train.log"
    grep -q 'device=cuda' "$path/train.log"
    printf -v final '%s/checkpoints/expert_step_%06d.pt' "$path" "$steps"
    test -s "$final"
    sha256sum "$final"
    printf 'STAGE_DONE %s %s %s\n' "$city" "$kind" "$id"
)

echo "QUEUE_STARTED $queue_id"
verify_backbone porto "$porto_hash"
verify_backbone beijing "$beijing_hash"
stage porto full 5000 1000
stage beijing smoke 5 5
stage beijing full 5000 1000
echo PHASE2_QUEUE_DONE
