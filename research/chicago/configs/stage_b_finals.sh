#!/usr/bin/env bash
# Stage-B finals (§6.9): best validation configuration per family, 3 seeds each.
# Selection was made on validation PAI@5% after the seed-0 screening
# (research/chicago/configs/stage_b_screening.sh); ties resolved to the
# simplest configuration.
cd "$(dirname "$0")/../../.." || exit 1
DS="${1:-v1}"

run() {
  model="$1"; exp="$2"; kwargs="$3"
  uv run research/chicago/main.py train --model "$model" --dataset-version "$DS" --window 28 \
    --experiment-id "$exp" --seeds 0 1 2 --epochs 100 --patience 15 --kwargs "$kwargs" \
    && echo "OK $exp" || echo "FAIL $exp"
}

run dcrnn chi_dcrnn_adj_final '{"supports": ["adj"]}'
run gwnet chi_gwnet_adp_only_final '{"supports": [], "adaptive": true}'
run stgcn chi_stgcn_adj_final '{"stgcn_graph": "adj"}'
run mtgnn chi_mtgnn_nomixhop_final '{"learn_graph": true, "mix_depth": 0}'
run crimeforecaster chi_cf_distance_final '{"cf_graph": "distance"}'
echo FINALS_DONE
