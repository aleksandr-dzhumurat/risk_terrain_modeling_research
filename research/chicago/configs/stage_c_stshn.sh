#!/usr/bin/env bash
# chi_stshn seed-0 screening (§6.4/§6.9): paper config + two predeclared
# ablations. GPU strongly recommended (CPU is impractical, see stage notes).
cd "$(dirname "$0")/../../.." || exit 1
DS="${1:-v1}"
run() {
  model="$1"; exp="$2"; kwargs="$3"
  uv run research/chicago/main.py train --model "$model" --dataset-version "$DS" --window 28 \
    --target categories --experiment-id "$exp" --seeds 0 --epochs 100 --patience 15 \
    --batch-days "${BATCH:-32}" --kwargs "$kwargs" && echo "OK $exp" || echo "FAIL $exp"
}
run stshn chi_stshn_paper '{"n_categories": 26, "d": 16, "heads": 4, "n_spatial": 2, "n_temporal": 7, "n_hyper": 128}'
run stshn chi_stshn_nocross '{"n_categories": 26, "d": 16, "heads": 4, "n_temporal": 7, "n_hyper": 128, "cross": false}'
run stshn chi_stshn_nohyper '{"n_categories": 26, "d": 16, "heads": 4, "n_temporal": 7, "n_hyper": 0}'
echo STSHN_DONE
