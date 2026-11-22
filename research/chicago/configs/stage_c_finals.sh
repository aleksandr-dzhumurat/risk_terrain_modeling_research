#!/usr/bin/env bash
# Stage-C v1 finals (§6.9): best validation configuration, 3 seeds.
# chi_hagen_full (adaptive graph + homophily + category dependency head) won the
# seed-0 screening; chi_hagen_fixed_graph kept as the strongest category-MAE family.
cd "$(dirname "$0")/../../.." || exit 1
DS="${1:-v1}"
run() {
  model="$1"; exp="$2"; kwargs="$3"
  uv run research/chicago/main.py train --model "$model" --dataset-version "$DS" --window 28 \
    --target categories --experiment-id "$exp" --seeds 0 1 2 --epochs 100 --patience 15 \
    --kwargs "$kwargs" && echo "OK $exp" || echo "FAIL $exp"
}
run hagen chi_hagen_full_final '{"supports": ["adj"], "use_adaptive": true, "homophily_weight": 0.1}'
run hagen chi_hagen_fixed_final '{"supports": ["adj"], "use_adaptive": false, "homophily_weight": 0}'
echo FINALS_C_DONE
