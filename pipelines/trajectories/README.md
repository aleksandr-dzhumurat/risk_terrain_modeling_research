# Geospatial Trajectory Foundation Model — Porto and Beijing

This is the native implementation of [road_graph_moe](https://github.com/aleksandr-dzhumurat/road_graph_moe).
It converts GPS trips into H3 cell sequences, pretrains a Transformer with two self-supervised
objectives, and trains a separate road graph expert for each city. It runs without importing the
reference project. Run the commands below from the repository root with `uv`.

## What the model does

| Objective | Attention | Task |
| --- | --- | --- |
| Masked trajectory modeling (MTM) | Bidirectional | Reconstruct masked H3 tokens from surrounding context. |
| Autoregressive prediction (AR) | Causal | Predict the next H3 token; its negative log likelihood measures how surprising that step is to the model. |

The illustration below comes from the original `road_graph_moe` inference demo for a Porto route
(Boavista → Praça da Liberdade). The hexagons are H3 resolution 9 cells. The demo shows both
next-cell prediction after the first eight cells and reconstruction of a masked cell. This is an
upstream example, not the `route.png` produced by the native scorer below.

![Original Porto inference demo showing H3 hexagons, next-cell prediction, and masked-cell reconstruction](docs/img/inference_trajectory.png)

## Architecture

- **Phase 1 — H3 backbone** ([`backbone.py`](backbone.py), [`train.py`](train.py)): the default
  Transformer has 12 layers, 12 attention heads, and a hidden width of 768. It combines hashed H3
  tokens with time-gap buckets, minute of day, day of week, and position embeddings. AR and MTM share
  the trunk and tie their output projection weights.
- **Phase 2 — geographic road experts** ([`experts.py`](experts.py)): a city-specific graph attention
  network encodes road features and fuses them with the frozen backbone's hidden states. It predicts
  in the same H3 vocabulary. The native scorer uses an explicitly selected city and its matching expert.

## Pipeline at a glance

| Step | Modules (under `pipelines.trajectories`) | Output |
| --- | --- | --- |
| Prepare trips | `etl`, `sources`, `records` | Source-preserving Bronze, cleaned Silver, and H3-tokenized Gold Parquet |
| Add road context | `road_graph`, `road_gold` | Pinned GraphML and separate road-enhanced Gold |
| Train | `train`, `backbone`, `experts` | Phase 1 AR/MTM backbone and Phase 2 road expert checkpoints |
| Score and inspect | `infer`, `train_tools` | Per-token scores, optional offline route map, diagnostics, and local weight exports |
| Release weights | `hf_model_upload` | Offline release preview or explicit upload to a new private Hub model repository |
| Publish split IDs | `holdout` | Chronological train/calibration/test ID lists for future runs |

## Prepare data and roads

Supply a local [Porto Taxi archive](https://archive.ics.uci.edu/dataset/339) or
[Beijing T-Drive sample](https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/).
T-Drive accepts a ZIP or a directory of numbered text files. Use `--url` instead of `--source`
only to explicitly download a public HTTPS ZIP.

```bash
uv run -m pipelines.trajectories.etl --stage all --region porto --version v1 --source /path/to/porto.zip
uv run -m pipelines.trajectories.etl --stage all --region beijing --version v1 --source /path/to/tdrive.zip
```

Published layers live at `data/trajectories/versions/<version>/<stage>/<region>/` with manifests
and checksums; reruns do not replace them. Gold uses H3 resolution 9, 30,000 hash buckets plus
four special tokens, UTC calendar features, and a 512-token limit including BOS/EOS.

Road Gold can reuse an earlier Silver/Gold version without rewriting it. The primary source for
both cities is a dated **Geofabrik** PBF, built with `pyrosm`. Use the pinned URLs and hashes in
the [road graph build notes](../../docs/trajectory_migration.md#сборка-дорожных-графов).

```bash
uv run -m pipelines.trajectories.road_graph --version v2 --region porto \
  --pbf "$PBF" --source-url "$SOURCE_URL" --pbf-sha256 "$PBF_SHA256"
uv run -m pipelines.trajectories.road_gold --version v2 --input-version v1 --region porto
```

Use an unpublished version when building new layers. OSMnx is an explicit, separately versioned
fallback (`--provider osmnx` with `uv run --with 'osmnx==2.1.0'`); a bad PBF or checksum does not
trigger it. Road Gold matches retained points to nodes on nearby roads within 75 m by default
and uses ID `0` for unmatched points and special tokens. Road IDs are graph-specific.

## Train and score

- **Phase 1** (`train`): H3 autoregressive next-token prediction and masked trajectory modeling
  on Gold; it does not use a road graph.
- **Phase 2** (`experts`): freeze a verified Phase 1 backbone and train one road GAT expert per
  city on Road Gold. A new graph requires a new expert, not a resume from the old graph.

See the [VM runbook](docs/nebius_cli.md) for checksummed bundle deployment, GPU smoke runs, and
training. The verified chronological H100 run completed 20,000 backbone steps and 5,000 road expert
steps per city. It used only train IDs in both phases; calibration and test evaluation were not run.
The [model card](docs/hf_model_card.md) describes the native checkpoints and limits.

Score a trip from a local checkpoint. `--snapshot` points to a **single city** directory;
if `--trajectory-id` is omitted, the first trip is used.

```bash
uv run -m pipelines.trajectories.infer --region porto \
  --snapshot data/trajectories/versions/v1/gold/porto \
  --silver data/trajectories/versions/v1/silver/porto \
  --backbone /path/to/ckpt_step_020000.pt \
  --out data/trajectories/inference/porto-example
```

For Phase 2, use the per-city `road_gold` snapshot and add `--expert /path/to/expert_step_005000.pt`.
The expert must match the city, Road Gold manifest, and exact backbone SHA-256. The command writes
`scores.json` in a new directory and an optional `route.png` with matching Silver, without map tiles
or network access. For plots, capacity estimates, and exports, run `uv run -m pipelines.trajectories.train_tools --help`.

```bash
uv run -m pipelines.trajectories.train_tools audit-road-gold \
  --snapshot data/trajectories/versions/v2/road_gold/porto --region porto
uv run -m pipelines.trajectories.train_tools capacity \
  --gold data/trajectories/versions/v1/gold --region porto --batch 2
uv run -m pipelines.trajectories.train_tools plot /path/to/train.log /path/to/new-plot.png
```

The audit verifies manifest hashes and graph tensors, scans each shard for token and road-ID
alignment, and reports unmatched GPS tokens excluding BOS/EOS. Capacity reports token-length
percentiles and padding in **stored row order**, not the actual shuffled training batches.
Plots use one run log at a time and show the metrics present, including measured steps and
non-padding input tokens per second in new training logs.

**Scores are not anomaly labels.** Both trainers accept `--holdout` to use only the published
train IDs and record the split hashes. The [full VM queue](../../docs/nebius_cli.md#porto-and-beijing-trajectory-training-on-an-existing-vm)
requires that split for both phases. Older checkpoints trained without `--holdout` cannot
support independent calibration or test claims. Choose thresholds on calibration only and
freeze them for test. The source data lack anomaly labels; loss and road-match coverage do not
measure detection quality.

## Original Serverless workflow and weights

For the original container-based training, see the [upstream project](https://github.com/aleksandr-dzhumurat/road_graph_moe),
the [archived Serverless README](docs/archive/README.md), and the [Nebius Serverless/S3 runbook](../../docs/nebius_cli.md#serverless-ai-jobs-and-s3-reference-workflow).
The [original training curves](docs/archive/img/train_curves.png) and [upstream Hugging Face model](https://huggingface.co/aleksandr-dzhumurat/geospatial-trajectory-transformer)
belong to that workflow; they are not metrics or published weights from the native chronological runs.
The native VM workflow uses private VM disk, not Serverless or S3.

Further reading: [native run history and snapshot provenance](../../docs/trajectory_migration.md)
and [native weight exports and Hub releases](docs/huggingface_guide.md).
