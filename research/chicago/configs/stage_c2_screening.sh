#!/usr/bin/env bash
# Stage-C models 2/2, seed-0 screening (§6.9): chi_sthsl (local encoder + hypergraph
# + infomax SSL) and chi_mist (context-aware RNN + spatial-categorical attention +
# conclusive RNN), each with predeclared ablations.
cd "$(dirname "$0")/../../.." || exit 1
DS="${1:-v1}"
run() {
  model="$1"; exp="$2"; kwargs="$3"
  uv run research/chicago/main.py train --model "$model" --dataset-version "$DS" --window 28 \
    --target categories --experiment-id "$exp" --seeds 0 --epochs 100 --patience 15 \
    --batch-days "${BATCH:-32}" --kwargs "$kwargs" && echo "OK $exp" || echo "FAIL $exp"
}
run sthsl chi_sthsl_full '{"n_categories": 26, "n_hyper": 64, "ssl_weight": 0.1}'
run sthsl chi_sthsl_nossl '{"n_categories": 26, "n_hyper": 64, "ssl_weight": 0}'
run sthsl chi_sthsl_nohyper '{"n_categories": 26, "n_hyper": 0, "ssl_weight": 0}'
run mist chi_mist_full '{"n_categories": 26, "use_attention": true}'
run mist chi_mist_noatt '{"n_categories": 26, "use_attention": false}'
echo STAGE_C2_DONE
