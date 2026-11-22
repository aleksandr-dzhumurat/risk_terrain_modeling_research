#!/usr/bin/env bash
# Stage-C v1 screening (§6.9): seed 0, four predeclared configurations.
# Research question 3 (§6.1): do crime-type connections help, especially for
# rare categories and cold start? Comparators: single-target GRU (gru_L28),
# sum-of-channel EWM-30 (computed in-run).
cd "$(dirname "$0")/../../.." || exit 1
DS="${1:-v1}"

run() {
  model="$1"; exp="$2"; kwargs="$3"
  uv run research/chicago/main.py train --model "$model" --dataset-version "$DS" --window 28 \
    --target categories --experiment-id "$exp" --seeds 0 --epochs 100 --patience 15 \
    --kwargs "$kwargs" && echo "OK $exp" || echo "FAIL $exp"
}

run mc_gru chi_mcgru '{"n_categories": 26}'
run hagen chi_hagen_full '{"supports": ["adj"], "use_adaptive": true, "homophily_weight": 0.1}'
run hagen chi_hagen_no_homophily '{"supports": ["adj"], "use_adaptive": true, "homophily_weight": 0}'
run hagen chi_hagen_fixed_graph '{"supports": ["adj"], "use_adaptive": false, "homophily_weight": 0}'
echo SCREENING_C_DONE
