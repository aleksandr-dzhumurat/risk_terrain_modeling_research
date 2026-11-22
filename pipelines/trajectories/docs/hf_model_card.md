# Native taxi trajectory models — research model card

This card describes the checkpoints produced by this repository, not the original Serverless
weights. It is a local model card, not a claim that native checkpoints are hosted on Hugging Face.

| Component | Training and inputs |
| --- | --- |
| Phase 1 backbone | Transformer (12 layers, 12 heads, width 768 by default) trained with causal next-token and masked-token objectives. H3 resolution 9, 30,000 hash buckets plus four special tokens, max sequence length 512. |
| Phase 2 road expert | A city-specific road graph attention adapter trained with causal next-token loss and a frozen Phase 1 backbone. It requires Road Gold pinned to the training graph and the exact Phase 1 checkpoint. |

## Data and completed runs

The inputs are [Porto Taxi](https://archive.ics.uci.edu/dataset/339) and the
[Beijing T-Drive sample](https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/).
Native Phase 1 runs completed 20,000 steps per city on H100; the Geofabrik `v2` Phase 2 runs
completed 5,000 steps per city after smoke tests. See the [run history](../../../docs/trajectory_migration.md)
for snapshot lineage, checksums, and the retained logs. Road matching coverage describes how many
GPS points were matched, not whether an anomaly was correctly detected.

## Intended use and limitations

Use the checkpoints for trajectory representation and research on next-token surprise. The
[`infer` workflow](../README.md#train-and-score) reports negative log likelihood in nats for
spatial tokens and separately for EOS. Scores are uncalibrated and are not anomaly labels.
Use matching Silver if rendering a route. The default model truncates longer trips to its token
limit; a score on the retained prefix does not describe the rest of the trip.

The historical runs summarized above did not enforce the chronological train IDs. Do not report
independent holdout results from those checkpoints. For split-trained runs, verify the recorded
split hashes for both phases, fit thresholds on calibration only, and freeze them for test. No anomaly labels are
available for measuring precision or recall. The splits separate time periods and trip IDs, not
necessarily taxis or routes.

See [export, Hub publishing, and release checks](huggingface_guide.md) before sharing any files.
