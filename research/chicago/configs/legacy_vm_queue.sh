#!/usr/bin/env bash
# VM-side queue: waits for any running Lima v1 stage, finishes the Lima chain
# (v1 grid is idempotent via skip markers, then v2, v3), then trains the Chicago
# relational graph and the geo layer (H3 res9, research.chicago.geo; the geo results get
# a dedicated section in reports/hetero_graph/report.md).
# Restarts are safe: every stage skips completed work. Requires the project repo
# and data on the VM (make deploy-code / deploy-data).
# Start:  nohup bash research/chicago/configs/legacy_vm_queue.sh > chicago_queue.log 2>&1 &
# Log:    ~/project/chicago_queue.log
cd "$HOME/project" || exit 1
export PATH="$HOME/.local/bin:$PATH"
export GNN_DEVICE=cuda
export STSHN_DEVICE=cuda

log() { echo "=== $1 $(date -Is)"; }

log "queue start"
# Wait for the Lima chain driver and any stray stage process, so this queue never
# races lima_all.sh's own v2/v3 launches; afterwards the idempotent re-runs below
# only finish whatever the chain left undone.
if pgrep -f lima_all.sh >/dev/null; then
  log "waiting for the running Lima chain (lima_all.sh)"
  while pgrep -f lima_all.sh >/dev/null; do sleep 300; done
fi
if pgrep -f "crime_h3" >/dev/null; then
  log "waiting for stray Lima stage processes"
  while pgrep -f "crime_h3" >/dev/null; do sleep 300; done
fi

log "[1/5] Lima ST-SHN v1 grid (idempotent; finishes remaining variants)"
H3_RES=8 STSHN_VARIANTS=a0_paper,a1_offset,a1_offset_holdout,a2_poi_node,a3_poi_sim,a4_poi_hyper,a4_poi_hyper_frozen,a5_all_poi,a2_poi_node_holdout,a3_poi_sim_holdout,a4_poi_hyper_holdout,a5_all_poi_holdout \
  uv run -m crime_h3.run --stage stshn || echo "STAGE stshn_v1 FAILED"

log "[2/5] Lima ST-SHN v2"
H3_RES=8 uv run -m crime_h3.run --stage stshn_v2 || echo "STAGE stshn_v2 FAILED"

log "[3/5] Lima ST-SHN v3 phase2 (10 configs x 9 folds + ablations)"
H3_RES=8 STSHN_V3_FOLDS=orig,roll_1,roll_2,roll_3,geo_1,geo_2,geo_3,geo_4,geo_5 STSHN_V3_ABLATIONS=1 \
  uv run -m crime_h3.stshn.v3.train || echo "STAGE stshn_v3 FAILED"

log "[4/5] Chicago relational graph (--with-od)"
uv run python -m research.chicago.graph --stage all --with-od --out data/chicago || echo "chicago_graph FAILED"

log "[5/5] Chicago geo layer (H3 res9 point events)"
uv run python -m research.chicago.geo --stage all --out data/chicago || echo "chicago_geo FAILED"

log "QUEUE DONE"
