#!/usr/bin/env bash
# Launch one detached, GPU-only training run from a published bundle on the VM.
set -euo pipefail
umask 077
export PATH="$HOME/.local/bin:$PATH"
cd -- "$(dirname -- "$0")/.."

if [[ ${1:-} == --worker ]]; then
    shift
    run=$1 version=$2 phase=$3
    shift 3
    trap 'rc=$?; printf "%s\n" "$rc" > "$run/run.status.tmp"; mv "$run/run.status.tmp" "$run/run.status"' EXIT
    sha256sum --strict --check --quiet SHA256SUMS
    # Run in the explicitly prepared VM environment.
    if [[ $phase == 2 ]]; then
        module=experts
        input=(--road-gold "data/trajectories/versions/$version/road_gold")
    else
        module=train
        input=(--gold "data/trajectories/versions/$version/gold")
    fi
    uv run --no-project --python "$VIRTUAL_ENV/bin/python" python -u -m "pipelines.trajectories.$module" \
        "${input[@]}" --out "$run/checkpoints" "$@"
    exit
fi

if [[ $# -lt 3 ]]; then
    echo "Usage: bash ops/run_trajectory_training.sh VERSION RUN_ID [--phase2] --region porto --steps N [--batch N]" >&2
    exit 2
fi
version=$1 run_id=$2
shift 2
phase=1
if [[ ${1:-} == --phase2 ]]; then
    phase=2
    shift
fi
pattern='^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$'
[[ $version =~ $pattern && $run_id =~ $pattern ]] || { echo 'Invalid version or run ID' >&2; exit 2; }
for arg in "$@"; do
    case "$arg" in
        --cpu|--gold|--gold=*|--road-gold|--road-gold=*|--out|--out=*) echo "Not a launcher argument: $arg" >&2; exit 2 ;;
    esac
done
[[ -f SHA256SUMS && -d data/trajectories/versions/$version/gold ]]
if [[ $phase == 2 ]]; then
    [[ -d data/trajectories/versions/$version/road_gold ]] || { echo 'Bundle lacks road Gold' >&2; exit 2; }
fi
export VIRTUAL_ENV="${VIRTUAL_ENV:-$HOME/project/.venv-trajectory}"
[[ -x $VIRTUAL_ENV/bin/python ]] || { echo "Missing Python environment: $VIRTUAL_ENV" >&2; exit 2; }
export PATH="$VIRTUAL_ENV/bin:$PATH"
command -v uv >/dev/null
mkdir -p runs
run="runs/$run_id"
mkdir "$run"
nohup bash ops/run_trajectory_training.sh --worker "$run" "$version" "$phase" "$@" > "$run/train.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" > "$run/train.pid"
printf 'LAUNCHED pid=%s log=%s/%s/train.log\n' "$pid" "$PWD" "$run"
