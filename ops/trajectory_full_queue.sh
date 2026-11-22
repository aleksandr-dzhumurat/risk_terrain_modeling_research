#!/usr/bin/env bash
# Run the two native phases end-to-end using the bundled chronological train IDs.
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")/.."
[[ $# == 1 && $1 =~ ^[A-Za-z0-9][A-Za-z0-9_.-]{0,40}$ ]]
id=$1
queue="queues/$id"
mkdir -p queues runs
mkdir "$queue"
trap 'rc=$?; printf "%s\n" "$rc" > "$queue/run.status.tmp"; mv "$queue/run.status.tmp" "$queue/run.status"' EXIT
exec 9>"$HOME/project/data/trajectories/.phase2-gpu.lock"
flock -n 9
export PATH="$HOME/.local/bin:$PATH"
export VIRTUAL_ENV="${VIRTUAL_ENV:-$HOME/project/.venv}"
export OMP_NUM_THREADS=2
split=data/trajectories/holdout/chronological-v1
"$VIRTUAL_ENV/bin/python" -c 'import torch, pyarrow, torch_geometric; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'

stage() {
    local city=$1 kind=$2 phase=$3 steps=$4 batch=$5 interval=$6
    local run="runs/$id-$city-$kind" version=v1 marker=TRAIN_DONE prefix=ckpt extra=() backbone final pids
    pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
    if [[ -n $pids ]]; then echo "GPU_BUSY $pids" >&2; return 1; fi
    if [[ $phase == 2 ]]; then
        version=v2 marker=EXPERT_DONE prefix=expert
        backbone="runs/$id-$city-backbone-full/checkpoints/ckpt_step_020000.pt"
        sha256sum --strict --check --quiet "runs/$id-$city-backbone-full/checkpoint.sha256"
        extra=(--backbone "$backbone")
    fi
    mkdir "$run"
    echo "STAGE_STARTED $city $kind $run"
    bash ops/run_trajectory_training.sh --worker "$run" "$version" "$phase" --region "$city" \
        --steps "$steps" --batch "$batch" --checkpoint-every "$interval" --holdout "$split" \
        "${extra[@]}" > "$run/train.log" 2>&1
    [[ $(cat "$run/run.status") == 0 ]]
    grep -qx "$marker" "$run/train.log"
    grep -q '^\(TRAIN_START\|EXPERT_START\).*device=cuda' "$run/train.log"
    grep -q '^TRAIN_SPLITS\? ' "$run/train.log"
    printf -v final '%s/checkpoints/%s_step_%06d.pt' "$run" "$prefix" "$steps"
    test -s "$final"
    sha256sum "$final" > "$run/checkpoint.sha256"
    echo "STAGE_DONE $city $kind $run"
}

echo "QUEUE_STARTED $id"
for city in porto beijing; do stage "$city" backbone-smoke 1 5 1 5; done
for city in porto beijing; do stage "$city" backbone-full 1 20000 2 5000; done
for city in porto beijing; do stage "$city" expert-smoke 2 5 1 5; done
for city in porto beijing; do stage "$city" expert-full 2 5000 1 1000; done
echo FULL_TRAJECTORY_QUEUE_DONE
