#!/usr/bin/env bash
# Stage-B screening (docs/chicago_graph_research.md §6.9): seed 0, at most three
# predeclared configurations per family, chosen before looking at results.
# Usage: bash research/chicago/configs/stage_b_screening.sh [dataset_version]
cd "$(dirname "$0")/../../.." || exit 1
DS="${1:-v1}"

run() {
  model="$1"; exp="$2"; kwargs="$3"
  uv run research/chicago/main.py train --model "$model" --dataset-version "$DS" --window 28 \
    --experiment-id "$exp" --seeds 0 --epochs 100 --patience 15 --kwargs "$kwargs" \
    && echo "OK $exp" || echo "FAIL $exp"
}

run dcrnn chi_dcrnn_adj '{"supports": ["adj"]}'
run dcrnn chi_dcrnn_od_bidir '{"supports": ["od_rs", "od_rs_rev"]}'
run dcrnn chi_dcrnn_od_fwd '{"supports": ["od_rs"]}'
run gwnet chi_gwnet_adj_adp '{"supports": ["adj"], "adaptive": true}'
run gwnet chi_gwnet_adp_only '{"supports": [], "adaptive": true}'
run gwnet chi_gwnet_od_adp '{"supports": ["od_rs"], "adaptive": true}'
run stgcn chi_stgcn_adj '{"stgcn_graph": "adj"}'
run stgcn chi_stgcn_selfloops '{"stgcn_graph": "identity"}'
run stgcn chi_stgcn_permuted '{"stgcn_graph": "permuted"}'
run mtgnn chi_mtgnn_learned '{"learn_graph": true}'
run mtgnn chi_mtgnn_od_observed '{"learn_graph": false, "supports": ["od_rs"]}'
run mtgnn chi_mtgnn_nomixhop '{"learn_graph": true, "mix_depth": 0}'
run crimeforecaster chi_cf_distance '{"cf_graph": "distance"}'
run crimeforecaster chi_cf_adj '{"cf_graph": "adj"}'
run crimeforecaster chi_cf_temporal '{"cf_graph": "identity"}'
echo SCREENING_DONE
