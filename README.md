# crime_data_order

Навигация по актуальной документации и историческим планам: [docs/README.md](docs/README.md).

This repository contains three workflows: crime forecasting in **Lima** from SIDPOL and OpenStreetMap,
crime forecasting in **Chicago** from public crime, mobility, and POI data, and taxi trajectory modeling
for **Porto and Beijing**, independent of the crime datasets.

## Repository structure

```text
crime_data_order/
├── pipelines/
│   ├── chicago/       # Public-data ETL, Socrata reloads, versioned Silver/Gold snapshots
│   ├── lima/          # SIDPOL ETL, OSM context, and map generation
│   ├── mexico_city/   # Offline-first FGJ ingest, audit, geography, and feature building
│   └── trajectories/  # Porto/Beijing ETL, road graphs and matching, training, inference
├── research/          # Chicago and Mexico City experiment runners, models, and evaluation
├── crime_h3/          # Lima H3 panels and graphs, LightGBM, ST-GNN, and ST-SHN models
├── ops/               # VM setup, data and bundle deployment, and trajectory training queues
├── tools/             # Standalone utilities (PDF-to-Markdown conversion)
├── tests/             # Unit and integration tests
├── docs/              # Runbooks, research notes, literature (md/), and archived plans
├── articles/          # Manuscripts and their figures and supporting materials
├── references/        # External repositories for research, not production entry points
├── data/              # Input snapshots, derived layers, and workflow-specific artifacts
├── remote_logs/       # Logs pulled from VM runs
├── results/           # Historical experiment outputs; current outputs live under data/
├── Makefile           # Deployment and log helpers
├── pyproject.toml     # Python project and dependencies
└── uv.lock            # Locked Python environment
```

### Where data and results live

| Path | Contents |
| --- | --- |
| `data/lima/` | SIDPOL and OSM `bronze/`, `silver/`, and `gold/` layers; H3 model artifacts in `h3/` |
| `data/chicago/` | Crime, mobility, and POI snapshots; pinned Silver/Gold under `versions/`, experiment outputs under `results/` and `reports/` |
| `data/mexico_city/` | CDMX FGJ snapshots, audited Silver/Gold and research versions, results and reports (created on first run) |
| `data/trajectories/` | Porto and Beijing layers under `versions/`, chronological split manifests and ID lists under `holdout/`, plus runs, inference outputs, and pulled logs |

Lima's `pipelines/lima/` prepares data and maps; `crime_h3/` handles feature building, training, and
evaluation. Chicago's `pipelines/chicago/` publishes data snapshots; `research/chicago/` runs experiments
against pinned versions. Chicago's territorial coverage budget is separate from Lima's fixed fraction
of H3 cells. Older Lima docs may refer to `data/bronze`, `data/silver`, `data/gold`, or `data/h3`; those
paths now sit under `data/lima/`.

### Canonical entry points

Run these from the repository root. The former root wrappers are no longer supported.

| Task | Command |
| --- | --- |
| Build, reload, or inspect Chicago data | `uv run -m pipelines.chicago.etl`, `uv run -m pipelines.chicago.reload_crimes`, `uv run -m pipelines.chicago.versions` |
| Run Chicago experiments | `uv run -m research.chicago.main` (also `research.chicago.graph`, `research.chicago.geo`, and `research.chicago.street`) |
| Build Lima data or generate a map | `uv run -m pipelines.lima.sidpol`, `uv run -m pipelines.lima.map` |
| Run Lima H3 experiments | `uv run -m crime_h3.run` |
| Audit, build, or benchmark Mexico City data | `uv run -m pipelines.mexico_city.etl`, `uv run -m research.mexico_city.main` (see the [CDMX offline runbook](pipelines/mexico_city/README.md); no real data downloaded) |
| Build or model taxi trajectories | `uv run -m pipelines.trajectories.etl` (see the [trajectory package guide](pipelines/trajectories/README.md) and [migration and run history](docs/trajectory_migration.md)) |
| Manage VM runs or deploy data | `uv run -m ops.setup_cloud`, `uv run -m ops.deploy_data`, `uv run -m ops.deploy_trajectories`, or the Makefile targets |
| Convert a PDF to Markdown | `uv run tools/pdf_to_md.py` |
| Run tests | `uv run python -m unittest discover -s tests` |

Existing Chicago snapshots and manifests do not need to be rebuilt after the code move. The VM smoke
test used the earlier isolated Chicago layout release (`~/project/releases/chicago-layout-20261121T100717Z`);
the wrapper-free checkout has not been deployed.

## Core Architecture: pipelines vs crime_h3 vs research vs ops

The codebase coordinates three distinct data domains (**Chicago crime**, **Lima crime**, and **Porto/Beijing taxi trajectories**) across a four-stage engineering and scientific lifecycle. The four primary code directories—`pipelines/`, `crime_h3/`, `research/`, and `ops/`—divide responsibilities with explicit operational boundaries, data contracts, and hardware targets:

```mermaid
flowchart TD
    subgraph S1["1. Data Engineering & Ingestion Layer"]
        P_CHI["pipelines/chicago<br/>(Socrata, Trips, OSM)"]
        P_LIM["pipelines/lima<br/>(SIDPOL, OSM)"]
        P_TRJ["pipelines/trajectories<br/>(Porto/Beijing GPS)"]
    end

    subgraph S2["2. Immutable Data Store (data/)"]
        D_CHI["data/chicago/versions/<br/>(Bronze → Silver → Gold)"]
        D_LIM["data/lima/<br/>(Bronze → Silver)"]
        D_TRJ["data/trajectories/versions/<br/>(Bronze → Silver → Gold)"]
    end

    subgraph S3["3. Spatio-Temporal Modeling & Research"]
        CH3["crime_h3/<br/>Lima H3 Hexagonal Modeling<br/>(LightGBM, GNN, ST-SHN v1/v2/v3)"]
        RES["research/chicago/<br/>Chicago Graph & Multi-View Research<br/>(STGCN, GWNet, DCRNN, MTGNN, Stages A–E)"]
        P_TRJ_M["pipelines/trajectories<br/>(H3 Transformer + Road Graph Experts)"]
    end

    subgraph S4["4. MLOps & Cloud Orchestration"]
        OPS["ops/<br/>VM Setup, Hash-Verified Deployment,<br/>Nohup Queues, Checkpoint Watchers"]
        VM["Preemptible Nebius H100 Cloud VM"]
    end

    P_CHI --> D_CHI
    P_LIM --> D_LIM
    P_TRJ --> D_TRJ

    D_LIM --> CH3
    D_CHI --> RES
    D_TRJ --> P_TRJ_M

    D_CHI -.->|Deploy Data via rsync| OPS
    D_LIM -.->|Deploy Data via rsync| OPS
    D_TRJ -.->|Deploy Bundles| OPS
    RES -.->|Configs / Scripts| OPS

    OPS -->|Provision & Launch| VM
    VM -->|Watch & Sync Results| D_CHI
    VM -->|Watch & Sync Results| D_LIM
```

### Module Responsibilities

#### 1. `pipelines/` — Data Engineering & Immutable Medallion ETL
* **Role**: Ingestion, schema cleaning, geographic joins, medallion transformations (**Bronze → Silver → Gold**), and cryptographic version pinning.
* **Key Submodules**:
  * `pipelines/chicago/`: Socrata API clients (`socrata.py`, `reload_crimes.py`), spatial boundaries for Chicago's 77 community areas and H3 res 9 hexes (`geography.py`, `constants.py`), ETL (`etl.py`), and snapshot/manifest version manager (`versions.py`).
  * `pipelines/lima/`: Scraping/downloading Peruvian SIDPOL complaints (`sidpol.py`), OpenStreetMap POI/road extraction in UTM (`osm.py`), and interactive Folium sanity maps (`map.py`).
  * `pipelines/trajectories/`: End-to-end foundation model pipeline for Porto and Beijing GPS trips (`etl.py`, `sources.py`, `records.py`, `road_graph.py`, `road_gold.py`, `backbone.py`, `experts.py`).
* **Contract**: Pure data engineering. Does not perform research sweeps, hyperparameter searches, or cloud provisioning. Generates immutable snapshots with SHA-256 digests in `manifest.json`.

#### 2. `crime_h3/` — Lima Domain-Specific H3 Spatio-Temporal Modeling
* **Role**: Specialized feature engineering, spatial panel construction, and machine learning engine for **Lima, Peru**, based on **Uber H3 hexagonal grid cells** (res 8 and res 9).
* **Key Submodules & Stages** (`crime_h3/run.py`):
  * Grid & features: Discretizes Lima boundaries into H3 cells (`build_cells.py`), extracts OSM POI densities per hexagon (`osm_features.py`), and maps SIDPOL crimes to cells and 6-hour slots (`prep_crimes.py`).
  * Graphs & panels: Builds 1-ring and 2-ring topological adjacency matrices (`build_graph.py`) and space-time panels (`build_panel.py`).
  * Model families: Classical baselines and LightGBM boosting (`baselines.py`), PyTorch Geometric spatio-temporal GNNs (`gnn/`), and Spatio-Temporal Hypergraph Networks (`stshn/` v1, v2, v3) with SSL pretraining and spatial footprints.
* **Contract**: Consumes Lima Silver data from `pipelines/lima/`, builds hexagonal panels, and writes model checkpoints and metrics to `data/lima/h3/res<R>/`.

#### 3. `research/` — Chicago Spatio-Temporal Graph Research Framework
* **Role**: Scientific research and benchmarking framework for **Chicago crime forecasting** across pre-registered experimental tracks (Stages A through E: community area vs. H3 res 9, mobility OD graphs, heterogeneous graphs, multi-view fusion).
* **Key Submodules**:
  * Experiment runner (`main.py`, `runner.py`, `evaluation.py`): Immutable run directories (`data/chicago/results/<track>/<experiment_id>/<run_id>/`), multi-seed ensembling (seeds 0, 1, 2), and PAI@k% / PEI evaluation under surveillance budget constraints.
  * Temporal windowing (`datasets/windows.py`, `datasets/build.py`, `datasets/h3.py`): Enforces strict zero-leakage causal windows (`[t-L, t)` history to predict `t`, warmup $= L$, train-only normalization).
  * Model zoo (`models/`): STGCN, Graph WaveNet (`gwnet.py`), DCRNN, MTGNN, ST-SHN, DeepCrime, HaFusion, Stage C (crime categories), Stage D (multi-view / H3 res 9), GRU, and TCN.
  * Cloud sweep configs (`configs/*.sh`): Pre-registered bash scripts for automated execution on cloud GPUs.
* **Contract**: Strictly scientific. Reads pinned data snapshots from `data/chicago/versions/` (recording pipeline SHA-256 hashes for data provenance) and writes outputs exclusively to `results/` and `reports/`.

#### 4. `ops/` — MLOps, Cloud Infrastructure & Remote Queues
* **Role**: Cloud VM provisioning, verified remote data staging, bundle deployment, and resilient background job tracking for compute-heavy training on **Nebius H100 cloud GPUs**.
* **Key Submodules**:
  * Cloud VM management (`setup_cloud.py`): Provisions preemptible H100 instances via Nebius CLI, verifies SSH keys, and records runtime state.
  * Atomic data sync (`deploy_data.py`): Pushes local data via `rsync`, stages remote Gold layers, verifies remote checksums, and atomically replaces active versions.
  * Bundle deployment (`deploy_trajectories.py`): Packages and verifies immutable trajectory bundles.
  * Resilient queue watchers (`watch_trajectory_queue.py`, `watch_stage_d_aggregate.sh`): Monitors background `nohup` jobs, tracks GPU/memory health, detects completion markers, and downloads completed runs to `remote_logs/` and `data/` without corrupting active runs.
* **Contract**: Infrastructure orchestration and failure recovery. Protects against preemptible VM terminations, ensures zero data corruption on remote hosts, and automates result retrieval.

### Comparison Matrix

| Dimension | `pipelines/` | `crime_h3/` | `research/` | `ops/` |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Responsibility** | Ingestion, cleaning, and versioned releases | Hexagonal feature engineering & Lima model training | Spatio-temporal graph research & comparative benchmarking | Cloud VM provisioning, atomic data deployment & job monitoring |
| **Geographic Scope** | Multi-city (Chicago, Lima, Porto, Beijing) | Lima, Peru exclusively | Chicago, IL exclusively (Community Areas & H3 res 9) | Cloud infrastructure (Nebius H100 GPU) |
| **Spatial Unit** | Points, 77 Community Areas, GPS trajectories | H3 Hexagons (res 8 and res 9) | 77 Community Areas + H3 res 9 + Mobility OD links | Remote filesystem paths & VM instances |
| **Primary Inputs** | Raw APIs (Socrata, SIDPOL), OSM PBF, GPS CSVs | Lima Silver crime data & OSM extracts | Pinned Chicago Silver/Gold snapshots (`data/chicago/versions/`) | Local data trees, SSH keys, training configs |
| **Primary Outputs** | Versioned Bronze, Silver, Gold parquet + manifests | H3 cells, space-time panels, LightGBM/GNN/ST-SHN weights | Experiment runs (`results/`), metrics, ablation reports | Live VMs, deployed remote data, pulled logs & artifacts |
| **Key Technologies** | Polars, PyArrow, Requests, PyWavelets, Shapely | H3-py, SciPy sparse, LightGBM, PyTorch Geometric | PyTorch, PyTorch Geometric, NetworkX, Polars | Bash, SSH, Rsync, Nebius CLI, Python subprocess |
| **Execution Target** | Local machine or CI | Local machine or Remote VM | Local (smoke test) / Cloud GPU VM (training) | Local control machine driving remote cloud instances |

## Taxi trajectories: Bronze → Silver → Gold

This pipeline is independent of Chicago and Lima. Supply the original
[Porto training archive](https://archive.ics.uci.edu/dataset/339) (`train.csv`, `train.csv.zip`,
or its enclosing ZIP), or the [Beijing T-Drive sample](https://www.microsoft.com/en-us/research/publication/t-drive-trajectory-data-sample/)
(ZIP or extracted directory containing numbered taxi `.txt` files). Use `--url` instead of
`--source` to stream a public HTTPS ZIP. No downloads happen without an explicit URL.

```bash
uv run python -m pipelines.trajectories.etl \
  --stage all --region porto --version v1 --source /path/to/porto.zip
uv run python -m pipelines.trajectories.etl \
  --stage all --region beijing --version v1 --source /path/to/tdrive.zip
```

- **Bronze** keeps the original CSV/text bytes. **Silver** filters invalid points and impossible
  speeds, and splits Beijing trajectories at gaps over 30 minutes. Beijing source times are
  interpreted as UTC+8; Silver timestamps are Unix seconds. Porto uses the source timestamp
  and 15-second sampling. Porto trajectory IDs include the source row number to remain unique.
- **Gold** writes `shard_*.parquet` with the reference backbone's columns, H3 resolution 9,
  30,000 hash buckets, and a 512-token cap including BOS/EOS. Calendar features use UTC.
  Gold has no taxi ID column, road graph, anomaly labels, or train/validation/test assignments.

Each layer is published under `data/trajectories/versions/<version>/<stage>/<region>/` (override
the root with `--out`). The manifest records file hashes, cleaning counts, settings, and the
parent manifest hash. Published layers are not overwritten. If `all` stops after publishing a
layer, rerun the failed stage and then the next one with the same version, without `--source`.

### VM: deploy a snapshot and pretrain the H3 backbone

From the repository root, with the VM's SSH host key already verified in `known_hosts`:

```bash
uv run python -m unittest discover -s tests
uv run python -m ops.deploy_trajectories --version v1 --bundle porto-v1 --region porto
uv run python -m ops.deploy_trajectories --version v1 --bundle porto-v1 --region porto --apply
```

By default the bundle includes Gold, the road graph, and the training code. Add `--all-layers`
to both deploy commands if Bronze and Silver are also needed. `--host` defaults to
`ubuntu@89.169.127.219`, `--identity` to `~/.ssh/nebius`. The VM needs `rsync`, GNU coreutils,
`uv`, a working CUDA driver, and enough disk for the bundle and checkpoints. The default bundle
name in the example must be unused: staging is checksum-verified before publication, and a
published bundle cannot be overwritten. To check both cities and then publish them in one new
bundle (or use `--region beijing` for Beijing only):

```bash
uv run python -m ops.deploy_trajectories --bundle porto-beijing-v1 --region all
uv run python -m ops.deploy_trajectories --bundle porto-beijing-v1 --region all \
  --tdrive-transfer-authorized --apply
```

Use `--tdrive-transfer-authorized` **only if your permission covers this VM and the transferred
data, including derived layers**. The flag does not grant permission. The offline plan does not
transfer data or require the flag.

On the VM, create the environment once. Install a CUDA build of PyTorch compatible with the VM's
driver; the example checks CUDA before training:

```bash
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 "$HOME/project/.venv-trajectory"
uv pip install --python "$HOME/project/.venv-trajectory/bin/python" torch pyarrow
uv run --no-project --python "$HOME/project/.venv-trajectory/bin/python" python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
cd ~/project/data/trajectories/bundles/porto-v1
bash ops/run_trajectory_training.sh v1 smoke-1 --region porto --steps 5 --batch 1
tail -f runs/smoke-1/train.log
```

After `TRAIN_DONE` and `run.status` = `0`, start a longer run, e.g.:

```bash
bash ops/run_trajectory_training.sh v1 backbone-1 --region porto --steps 20000 --batch 2
```

The launcher detaches, keeps logs and atomic checkpoints under `runs/<run-id>/`, and does not
overwrite runs. Copy checkpoints off preemptible VMs during training if the disk is ephemeral.
Training reads Gold one shard at a time. This is Phase 1 AR/MTM pretraining, not an anomaly
detector or an evaluation run: it does not use road edges, hold out test trajectories, or produce
validation metrics. To train on both cities, run from `~/project/data/trajectories/bundles/porto-beijing-v1`
and pass `--region porto --region beijing` to the launcher.

### Phase 2: road features and regional experts

For new road graphs, use a pinned Geofabrik PBF for either city; OSMnx is an explicit fallback.
See [Building road graphs](docs/trajectory_migration.md#сборка-дорожных-графов) for source URLs,
hashes and commands. Build `road_gold/<region>` from pinned Silver, Gold and GraphML. It maps each
retained GPS point to a node on the nearest road (within 75 metres by default), reserves ID `0`
for unmatched points and special tokens, and leaves the original Gold untouched.

```bash
uv run python -m pipelines.trajectories.road_gold --version v2 --input-version v1 --region porto
uv run python -m ops.deploy_trajectories --version v2 --bundle porto-roads-v2 --road-gold
uv run python -m ops.deploy_trajectories --version v2 --bundle porto-roads-v2 --road-gold --apply
```

On the VM install `torch-geometric` in the same environment as Torch for Phase 2. Run one expert
per city using a verified Phase 1 checkpoint. Example from the new bundle directory:

```bash
bash ops/run_trajectory_training.sh v2 porto-expert-1 --phase2 --region porto \
  --backbone /path/to/verified/ckpt_step_020000.pt --steps 5000 --batch 1
```

Do not resume a `v1` expert on `v2` road data; train a new expert with the verified Phase 1
backbone. Resume Phase 2 with a new run ID, `--resume /path/to/expert_step_XXXXXX.pt`, and the same pinned
data, backbone, seed and batch size. Its next-token loss is a research score, not a calibrated
anomaly label. See [`docs/trajectory_migration.md`](docs/trajectory_migration.md) for migration
status and `uv run python -m pipelines.trajectories.train_tools --help` for diagnostics.

### Offline trajectory scoring

Score one trajectory from a pinned snapshot with a local checkpoint (no network or map tiles):

```bash
uv run python -m pipelines.trajectories.infer --region porto \
  --snapshot data/trajectories/versions/v1/gold/porto \
  --backbone /path/to/verified/ckpt_step_020000.pt \
  --silver data/trajectories/versions/v1/silver/porto --out /path/to/new-demo-dir
```

Without `--trajectory-id`, the command selects the first trajectory in the snapshot. It writes
`scores.json` with spatial next-token negative log likelihood in nats, a separate EOS score,
and input hashes. With matching `--silver` data, [`pipelines/trajectories/infer.py`](pipelines/trajectories/infer.py)
also writes `route.png` using only GPS points retained in Gold. This is separate from the [Lima maps](#lima-maps).
For Phase 2, use the `road_gold/<region>` snapshot and add `--expert /path/to/expert_step.pt`;
the expert must match the backbone, region, and road Gold used for training. Scores have no
anomaly threshold and are not an evaluation on a holdout set.

## Chicago dataset (docs/chicago_dataset_plan.md)

`pipelines.chicago.etl` builds the Chicago dataset **locally** into `data/chicago/` (bronze JSON snapshots →
silver/gold Parquet, plan §4 structure) and trains the B0–B5 models (EWM-30 baseline vs LightGBM +
calendar / rideshare / taxi / OD flows / POI; PAI@k% with a territorial budget, plan §7):

```bash
uv run -m pipelines.chicago.etl                      # full window 2023-01-01..2026-01-01, all stages
uv run -m pipelines.chicago.etl --stage silver       # one stage; --skip-osm skips the Overpass POI pull
uv run -m pipelines.chicago.etl --start 2024-01-01 --end 2024-02-01 --skip-osm
```

Sources: Chicago Data Portal (Socrata) — crimes `ijzp-q8t2`, rideshare `n26f-ihde`/`6dvr-xwnh`,
taxi `ajtu-isnz` (2024+, no 2023 source → taxi features are NULL for 2023), community areas
`igwz-8jzy`; OSM POI via Overpass. Optional `SOCRATA_APP_TOKEN` in `.env` raises throttling
limits. Splits: 2023 train / 2024 validation / 2025 test. Lima's data is preserved in
`data/lima/` (snapshot copy); collect Chicago only locally, then train on the cloud VM:

```bash
uv run -m ops.setup_cloud --run --run-module pipelines.chicago.etl \
    --run-args "--stage model --out data/chicago" --data-path data/chicago \
    --pull --pull-results --results-path data/chicago
```

`--data-path` deploys just that data subpath to `VM:~/project/data/chicago/` (instead of all of
`./data`, which now also contains the Lima snapshot); results land in `data/chicago/results/`.
Quality gates and reports (G0–G4): `data/chicago/reports/{data_audit,etl_quality,poi_coverage,model_comparison}.md`.

### Reload Chicago Crimes with coordinates and all public fields

`pipelines.chicago.reload_crimes` re-downloads **only** dataset `ijzp-q8t2` into the existing
`data/chicago/bronze/crimes/YYYY-MM.json` layout. It selects all public source fields,
including latitude/longitude, block, IUCR, location description and the original timestamp.
Missing values are retained as published; no spatial imputation is performed.

```bash
uv run -m pipelines.chicago.reload_crimes --dry-run  # local plan; no downloads or file changes
uv run -m pipelines.chicago.reload_crimes            # reload all 36 months of 2023–2025

# One complete month first; end is exclusive, both dates must be month boundaries
uv run -m pipelines.chicago.reload_crimes --start 2023-01-01 --end 2023-02-01

# Resume an interrupted run; copy RUN_ID from the log (the original window is reused)
uv run -m pipelines.chicago.reload_crimes --resume RUN_ID
```

`SOCRATA_APP_TOKEN` is optional and is loaded from the environment or the project `.env`.
Existing months are archived under `bronze/crimes_archive/RUN_ID/` before atomic replacement;
a failed month leaves its original file intact. ID-cursor pagination and source counts
before/after download detect incomplete or changing months. Checksums, source schema,
coordinate coverage and per-month completion status are saved in
`metadata/crimes_reload/RUN_ID/manifest.json`. This is a retrospective download, not an atomic
snapshot of the live source. Resume verifies the checksums of completed months.

This command updates Bronze only. Existing Silver/Gold/models are not rebuilt automatically.
Silver now preserves coordinates, original local datetime/string, block, IUCR, location
description, case number and other spatial/context fields (see versioned rebuild below).
Use this command for subsequent full-field crime reloads: `pipelines.chicago.etl --refresh`
still selects its smaller legacy field set. Rebuilding downstream graph inputs will require
rebuilding their provenance manifests as well.

### Versioned Silver and Gold

After the Bronze reload has completed successfully, build each layer. These commands do not
download data or train models. Choose a new version name for each subsequent rebuild:

```bash
uv run -m pipelines.chicago.etl --stage silver --version chicago_20261117_v1
uv run -m pipelines.chicago.etl --stage gold --version chicago_20261117_v1 --silver-version chicago_20261117_v1

# Inspect saved/active versions
uv run -m pipelines.chicago.versions list

# Switch to a saved version; repeat for Gold to select a matching pair
uv run -m pipelines.chicago.versions activate --layer silver --version chicago_20261117_v1
uv run -m pipelines.chicago.versions activate --layer gold --version chicago_20261117_v1
```

Without `--version`, a UTC timestamp is generated. Gold defaults to the active Silver version;
`--silver-version` pins it explicitly. Existing version names cannot be overwritten. The layout is:

```text
data/chicago/
  silver -> versions/silver/<active-version>/data
  gold   -> versions/gold/<active-version>/data
  versions/
    silver/<version>/{data/*.parquet, reports/, manifest.json, build_details.json}
    gold/<version>/{data/*.parquet, reports/, manifest.json, build_details.json}
```

The first successful publication preserves existing real Silver/Gold directories in
`legacy-<timestamp>` versions, then installs relative symlinks at the familiar paths. Consumers
can continue reading `silver/*.parquet` and `gold/*.parquet`. Deploy the whole Chicago subtree
(including `versions/`). VM deployment keeps only the active Gold snapshot and removes old
remote Gold versions; local history is preserved. Other directory links (including Silver)
are materialized by the incremental rsync so deployment also works over legacy VM directories.

Each build runs in isolation, records SHA-256 inputs/outputs and ETL code hashes, and publishes
only after successful completion and verification that its inputs did not change during the
build. Gold records its exact Silver version. Previous snapshots remain untouched; checksums
are verified before activation. The latest standalone crime reload must be complete and its
completed months must match their recorded hashes before Silver can be built. If Bronze changes
during a build, the new version is not published.

`--stage poi` also creates a new Silver version by copying the active snapshot and replacing its
POI tables. An existing Silver layer is required. Gold is not silently rebuilt or switched when
Silver changes: `uv run -m pipelines.chicago.versions list` identifies mismatched versioned Gold/Silver pairs.
Archived reports live inside each version; `reports/*.md` retains the usual active report paths.
Legacy snapshot lineage is marked unknown.

New Silver crime columns include `event_datetime` (naive local Chicago source time), `source_date`
(the original timestamp string), `latitude`, `longitude`, `x_coordinate`, `y_coordinate`,
`coordinates_available`, `block`, `iucr`, `location_description`, `case_number`, `beat`, `district`,
`ward`, `fbi_code`, and `updated_on`. IUCR is retained as a string, including leading zeros.
Older Bronze files remain readable with null optional fields. Gold remains the area/day panel;
street-segment mapping and street-level Gold are separate work.

After changing layer inputs, rebuild the graph before training it:

```bash
uv run -m research.chicago.graph --stage build --with-od
```

This rebuild changes the graph artifacts; older prediction reports retain their original input
hashes and must not be described as results trained on the new layer versions.

### Chicago relational graph

[`research.chicago.graph`](research/chicago/graph.py) implements §4 of `docs/chicago_graph_research.md`: 77 area nodes,
five POI-category nodes, shared-boundary adjacency, and optional source-specific OD relations.
All dynamic inputs precede the forecast day. No passenger, driver, vehicle or individual ride IDs
are created. Graph, node-only MLP and LightGBM use the same causal feature table.

```bash
# Local rebuild from existing Bronze snapshots; no network requests
uv run -m pipelines.chicago.etl --stage poi       # corrected polygon-based POI assignment
uv run -m pipelines.chicago.etl --stage gold
uv run -m research.chicago.graph --stage all     # recommended minimal area/POI graph + evaluation

# Optional OD extension: build and evaluate causal 7/28-day mobility edges
uv run -m research.chicago.graph --stage all --with-od

# Build or train separately (model uses the currently built graph, including its OD setting)
uv run -m pipelines.chicago.etl --stage graph
uv run -m pipelines.chicago.etl --stage graph-model
uv run python -m unittest discover -s tests -v
```

Graph contracts, indices, features, separate labels and SHA-256 provenance are in
`data/chicago/graph/`. Checkpoints and raw predictions are in `data/chicago/results/hetero_graph/`;
the report is `data/chicago/reports/hetero_graph/report.md`. Evaluation includes an EWM-30 baseline,
matched LightGBM, three-seed neural ensembles, removal of POI edges/adjacency/OD, degree-preserving
OD rewiring, a node-only control, and a separate evaluation without POI inputs or edges.
A fixed 16-area holdout excludes all heldout crime history and training/validation labels;
geometry, POI and observed mobility remain available (transductive setting).

POI assignment was corrected on 2026-11-16: 55,329 objects fall in actual community-area polygons.
Earlier B5 results used invalid POI assignments and are not a valid comparator for this graph.
OSM remains a current snapshot and taxi is unavailable in the 2023 training year; these limits
are documented in the report. Whole-area selection can overshoot the nominal 5% budget, so
PAI uses and reports the actual selected area share. Comparisons use paired day bootstrap and
are exploratory. The first minimal-graph run is archived under `hetero_graph_minimal/` in both
`results/` and `reports/`.

### Research experiments (Stages A-C, docs/chicago_graph_research.md §6.2-6.4)

[Chicago research summary: stages A–G, H3 results, and decisions](docs/chicago_graph_research.md#chicago-research-summary).

H2c-taxi completed eight runs on H100 and was verified locally. District taxi features did not show a reproducible improvement over the matched controls. [Protocol and conclusions](docs/chicago_graph_research.md#h3-area-taxi) · [H100 queue log](remote_logs/chicago_20261118_taxi_r1/h2c_taxi_20261118T124237Z.log) · [Verified report](data/chicago/reports/geo_h3_h2c_taxi/h2c_taxi_20261118T124237Z.md).

The separate [H2c-taxi-OD screening](docs/chicago_graph_research.md#h3-area-taxi-od) completed and was verified locally. Forward taxi OD did not pass the validation gate against no-OD and symmetric controls; no additional seeds were run. [Verified report](data/chicago/reports/geo_h3_h2c_taxi_od/h2c_taxi_od_20261118T131002Z.md) · [H100 queue log](remote_logs/chicago_20261118_taxi_r1/h2c_taxi_od_20261118T131002Z.log).

[H2c-taxi-OD-dual](docs/chicago_graph_research.md#h3-area-taxi-od-dual) completed four matched runs. Separate inbound and outbound channels improved exploratory test PAI on seed 0, but did not beat either single-channel control on validation, so no additional seeds were run. [Verified report](data/chicago/reports/geo_h3_h2c_taxi_od_dual/h2c_taxi_od_dual_20261118T131720Z.md) · [H100 queue log](remote_logs/chicago_20261118_taxi_r1/h2c_taxi_od_dual_20261118T131720Z.log).

[OD-Temporal → OD-Attention](docs/chicago_graph_research.md#h3-area-taxi-od-learned) completed on H100 (`20261118T133026Z`, exit 0); all nine seed-0 runs were verified locally. Neither learned temporal weights nor neighborhood attention passed the validation gate. State attention improved exploratory test PAI@5% over fixed weights (3.672 vs 3.659), but not on validation; no additional seeds ran.

| Experiment | Verified report | Exact H100 log |
|---|---|---|
| OD-Temporal | [Report](data/chicago/reports/geo_h3_h2c_taxi_od_temporal/h2c_taxi_od_temporal_20261118T133026Z.md) | [Log](remote_logs/chicago_20261118_taxi_r1/h2c_taxi_od_temporal_20261118T133026Z.log) |
| OD-Attention | [Report](data/chicago/reports/geo_h3_h2c_taxi_od_attention/h2c_taxi_od_attention_20261118T133026Z.md) | [Log](remote_logs/chicago_20261118_taxi_r1/h2c_taxi_od_attention_20261118T133026Z.log) |

[Queue log](remote_logs/chicago_20261118_taxi_r1/h2c_taxi_od_learned_20261118T133026Z.log) · [Exit status](remote_logs/chicago_20261118_taxi_r1/h2c_taxi_od_learned_20261118T133026Z.log.status).

[H3 history × GRU width](docs/chicago_graph_research.md#h3-history-capacity) completed on H100 (`20261118T134744Z`, 11 verified runs). Neither longer windows nor wider direct GRUs passed the validation gate. The EWM residual improved validation PAI@5% over full-history EWM‑30 on all three seeds, but the exploratory test interval excluded zero on only one seed and MAE was worse. [Verified report](data/chicago/reports/geo_h3_history_capacity/h3_history_capacity_20261118T134744Z.md) · [Exact H100 log](remote_logs/chicago_20261118_taxi_r1/h3_history_capacity_20261118T134744Z.log) · [Exit status](remote_logs/chicago_20261118_taxi_r1/h3_history_capacity_20261118T134744Z.log.status).

[H3 event-day attention](docs/chicago_graph_research.md#h3-event-attention) completed on H100 (`20261118T142409Z`, three verified seeds). EWM‑30 corrections improved validation ranking, but content attention did not beat lag-only pooling on validation. Half-strength attention beat EWM on the exploratory test on all three seeds, but did not establish an advantage over full-strength attention. [Verified report](data/chicago/reports/geo_h3_event_attention/h3_event_attention_20261118T142409Z.md) · [Exact H100 log](remote_logs/chicago_20261118_taxi_r1/h3_event_attention_20261118T142409Z.log) · [Exit status](remote_logs/chicago_20261118_taxi_r1/h3_event_attention_20261118T142409Z.log.status).

[H3 residual history](docs/chicago_graph_research.md#h3-residual-history) completed on H100 (`20261118T143658Z`, four verified seed-0 runs). The 28-day GRU correction had the best validation PAI@5% (3.631); neither 56/112 daily steps nor 28 recent days plus older weekly averages passed the gate for additional seeds. [Verified report](data/chicago/reports/geo_h3_residual_history/h3_residual_history_20261118T143658Z.md) · [Exact H100 log](remote_logs/chicago_20261118_taxi_r1/h3_residual_history_20261118T143658Z.log) · [Exit status](remote_logs/chicago_20261118_taxi_r1/h3_residual_history_20261118T143658Z.log.status).

The H100 replay with the rebuilt taxi-2023 snapshot (`chicago_20261118_taxi_r1`)
completed A–D, H3, and the two regional graph controls. The street and legacy geo
runs stopped before training because their isolated directories lacked the pinned
Gold manifest. See the [VM queue log](remote_logs/chicago_20261118_taxi_r1/queue.log)
and [local report index](data/chicago/reruns/chicago_20261118_taxi_r1/report.md).
The [sequential replay script](research/chicago/configs/stage_all_replay.sh) keeps
the original H3 inputs pinned and does not overwrite prior results.

Both results from the separate retry `e_geo_retry_20261118T121343Z` are verified locally:
[E v1 street](data/chicago/reruns/chicago_20261118_taxi_r1/retries/e_geo_retry_20261118T121343Z/street/reports/street/report.md)
([VM log](remote_logs/chicago_20261118_taxi_r1/e_geo_retry_20261118T121343Z.log#L2-L24)) and
[legacy geo](data/chicago/reruns/chicago_20261118_taxi_r1/retries/e_geo_retry_20261118T121343Z/geo_h3/reports/geo_h3/report.md)
([VM log](remote_logs/chicago_20261118_taxi_r1/e_geo_retry_20261118T121343Z.log#L25-L33)).
The VM queue exited `1` because the street summary write failed after training;
the saved metrics were used to regenerate it without retraining. See the [retry index](data/chicago/reruns/chicago_20261118_taxi_r1/retries/e_geo_retry_20261118T121343Z/report.md).

`research/chicago/` implements the versioned research track: pinned Silver/Gold tensors,
train-only category vocabulary, observation masks, causal OD supports and a common runner
with immutable resumable runs. GRU and TCN are the matched temporal baselines required before
any graph model is credited (Gate B); EWM-30 is the reference (total and per-channel).

```bash
uv run research/chicago/main.py build --dataset-version v1 \
    --silver-version chicago_20261117_v1 --gold-version chicago_20261117_v1

# 2. Gate A self-checks (hashes, EWM-30 vs Gold, totals, splits); also tests/test_chicago_research.py
uv run research/chicago/main.py check --dataset-version v1

# 3. Matched temporal baselines (same window, head and inputs; window in {7,28,56})
uv run research/chicago/main.py train --model gru --dataset-version v1 --window 28 --experiment-id gru_L28
uv run research/chicago/main.py train --model tcn --dataset-version v1 --window 28 --experiment-id tcn_L28

# 4. Stage-B graph models (DCRNN, Graph WaveNet, STGCN, MTGNN, CrimeForecaster)
uv run research/chicago/main.py train --model dcrnn --dataset-version v1 --window 28 \
    --experiment-id chi_dcrnn_adj --kwargs '{"supports": ["adj"]}'
# gwnet: {"supports": [...], "adaptive": true}; stgcn: {"stgcn_graph": "adj|identity|permuted"};
# mtgnn: {"learn_graph": true|false, "supports": [...], "mix_depth": n};
# crimeforecaster: {"cf_graph": "adj|distance|identity"}
# ... --protocol spatial_holdout (16 hidden areas, seed 42) | --resume <run-dir> | --config research/chicago/configs/<...>.json

uv run research/chicago/main.py list
```

```bash
# 5. Stage-C category models (--target categories over the 26-channel train-only
#    vocabulary; ensemble = mean raw predictions, per-channel forecasts saved)
uv run research/chicago/main.py train --model hagen --dataset-version v1 --window 28 \
    --target categories --kwargs '{"category_head": true, "use_adaptive": false}'
# mc_gru (plain per-channel head), static (static+calendar-only control),
# stshn (ST-SHN port; GPU strongly recommended — CPU is impractical)
```

DeepCrime crime-only (paper #7 adaptation, next-day counts, no 311 or mobility inputs):
`uv run bash research/chicago/configs/stage_c_deepcrime_screening.sh v1` on a CUDA VM.
The queue runs the model and controls without temporal attention and category coupling.

Batch scripts (predeclared screening/finals, §6.9): `research/chicago/configs/
stage_b_screening.sh`, `stage_b_finals.sh`, `stage_c_screening.sh`, `stage_c_finals.sh`,
`stage_c_stshn.sh` (run the last on the VM GPU; inline JSON over ssh breaks on quoting —
always use script files).

Stage reports (`data/chicago/reports/chicago_research/`):
- `stage_a_baseline.md` — matched temporal baselines: GRU 2.447 / TCN 2.416 vs EWM-30 2.076 (PAI@5%, test 2025).
- `stage_b_screening.md` — four valid graph-model families tie the matched GRU on test PAI@5%;
  the original GWNet results are invalid due to an incorrect graph contraction.
- `stage_b_gwnet_corrected.md` — corrected GWNet seed-0 screening; ranking gains vary by
  configuration, and count calibration remains poor.
- `stage_c_v1.md` — revised after review: HAGEN category head +0.205 PAI vs GRU
  (test 2.652, CI [+0.176, +0.234]); **mechanism not established** — backbone neutral
  (plain head = exact GRU parity), static-only control = parity, and the territorial
  selection is static across all 365 test days (top-3 overlap 100%). Per-channel EWM-30
  keeps the best macro-MAE (0.284).
- `stage_bc_followup.md` — spatial holdout: HAGEN ties GRU on hidden-area PAI@5%; old
  Graph WaveNet learning-rate runs are invalid and retained for audit only.
- `stage_c_deepcrime.md` — all three DeepCrime crime-only screening runs completed;
  none beat GRU on test PAI@5%. No three-seed final was launched.

### Stage D: HAFusion MP pilot

Run on a CUDA VM: `uv run bash research/chicago/configs/stage_d_hafusion_mp.sh v1`.
The four arms are POI-only, rideshare-only, concatenation, and attentive fusion.
Each feeds a frozen region embedding into the same GRU; there are no raw POI or
mobility inputs to that GRU. Pretraining uses pinned train-period rideshare OD
and a retrospective POI snapshot, with no crime labels or validation/test mobility.
All four H100 runs completed; attentive fusion did not improve test PAI@5% over
concatenation. [Report](data/chicago/reports/chicago_research/stage_d_hafusion_mp.md) ·
[VM log](remote_logs/stage_d_hafusion_mp_20261118T061012Z.log).

### Stage D: AutoST-day, GraphST-day and CooKIE PM

Run the 20-arm regional screen with `uv run bash research/chicago/configs/stage_d_aggregate.sh v1`
on CUDA, or append `local` for the same budget without the CUDA requirement.
The frozen aggregate adaptations use a matched GRU L28 and fixed `v1` inputs;
see §6.5 for the train-only protocol and differences from the papers.
The queue prints `STAGE_D_AGGREGATE_DONE` after all arms; pass the log and the
existing full-input GRU run directory to `uv run python -m research.chicago.stage_d_report`.
All 20 H100 runs completed and were downloaded and verified. See the
[aggregate report](data/chicago/reports/chicago_research/stage_d_aggregate.md)
for the ablations and the near-static territorial selection of the top PAI arms.
[H100 queue log](remote_logs/stage_d_aggregate_h100_20261118T062619Z.log).

### Stage D: H3 spatial screening

`uv run bash research/chicago/configs/stage_d_h3_spatial.sh` runs §6.5.1 queue 1 on
the pinned Chicago H3 res9 grid. It compares L28 spatial EWM, Poisson LightGBM,
and GRU + GraphSAGE with matched controls, without POI or mobility. New artifacts
are written to `data/chicago/results/geo_h3_spatial/`; the prior H3 run is unchanged.
All 10 H100 runs completed and were verified. The [H3 report](data/chicago/reports/geo_h3_spatial/20261118T063619159719Z.md)
shows no clear test PAI gain from true H3 neighbors. The validation gate for DCRNN did not pass.
[VM log](remote_logs/stage_d_h3_spatial_20261118T063616Z.log).

Each **VM log** links to the exact queue that produced the adjacent report. The
timestamp in the log filename is the queue launch time; use `run directory:`
inside the log to find the result path and run ID. For H3 queues, `ARM_DONE`
marks a finished variant and the final `H3_*_DONE` line marks queue completion;
the watcher then downloads and verifies the artifacts locally.

The nine-run [H1 architecture matrix](data/chicago/reports/geo_h3_h1/20261118T065533244249Z.md)
also completed on H100. True adjacency did not improve test PAI over the matched
no-message controls for STGCN, fixed Graph WaveNet, or CrimeForecaster.
[VM log](remote_logs/stage_d_h3_h1_20261118T065528Z.log).

The six-run [H1b matrix](data/chicago/reports/geo_h3_h1b/20261118T070618688247Z.md)
found no clear PAI gain from learned top-k edges over fixed H3 or no-message
controls in Graph WaveNet or MTGNN, with L28 held constant within each family.
[VM log](remote_logs/stage_d_h3_h1b_20261118T070614Z.log).

Both [H2 local POI runs](data/chicago/reports/geo_h3_h2/20261118T071458600634Z.md)
completed on H100 and were verified. Adding retrospective OSM POI to the matched
GRU L28 slightly reduced MAE but showed no clear PAI@5% gain. The validation
criterion for a multi-seed repeat was not met.
[VM log](remote_logs/stage_d_h3_h2_20261118T071455Z.log).

The three [H2b regional-context runs](data/chicago/reports/geo_h3_h2b/20261118T072300778043Z.md)
also completed and were verified. Correctly aligned frozen HAFusion context
did not improve validation PAI@5% over either the zero or shuffled control.
[VM log](remote_logs/stage_d_h3_h2b_20261118T072258Z.log).

The [H3 category screening](data/chicago/reports/geo_h3_categories/20261118T073601642667Z.md)
was downloaded and verified. Category history raised validation macro PAI@5%
to 4.060 from 3.575 for the matched total-history GRU and 3.365 for category
EWM-30 L28. Summing category forecasts did not beat the direct total GRU.
[VM log](remote_logs/stage_d_h3_categories_20261118T073558Z.log).

The [category graph ablation](data/chicago/reports/geo_h3_category_graph/20261118T075324989336Z.md)
was downloaded and verified. True H3 adjacency beat degree-preserving rewiring
on validation macro PAI@5%, but did not beat the matched no-message control.
[VM log](remote_logs/stage_d_h3_category_graph_20261118T075321Z.log).

The [category-history seed repeat](data/chicago/reports/geo_h3_category_seeds/20261118T082233827729Z.md)
confirmed the validation gain over the matched total-history GRU on all three
seeds (mean +0.461 macro PAI@5%).
[VM log](remote_logs/stage_d_h3_category_seeds_20261118T082230Z.log).

### Stage D: H2c district membership and rideshare intensity

The matched C0/C1/C2/C5 screen is complete and locally verified:
[report](data/chicago/reports/geo_h3_h2c/20261118T085708181457Z.md) ·
[VM log](remote_logs/stage_d_h3_h2c_20261118T085706Z.log) ·
[data audit](docs/chicago_h2c_data_audit.md).
On validation 2024 (seed 0), the local C0 GRU led all four variants (3.592
PAI@5%). District exchange without rideshare reduced PAI by 0.018
(95% CI [−0.025, −0.011]); neither rideshare contrast showed a clear gain.
The screen did not test OD edges or operational availability of trip data.

Artifacts: `data/chicago/research/<dataset_version>/` (X, Y_counts, masks, static features,
adjacency/POI-similarity, train-only fixed OD and causal rolling OD 7/28; dense npz for the
latter — documented deviation from the parquet sketch) and
`results/chicago_research/<experiment_id>/<run_id>/` (config, manifest, checkpoints,
training_log.csv, per-seed and ensemble predictions, metrics, paired comparisons, report).
Windows are strictly `[t-L, t)`; the first L days are warmup for every model at the same L.
Normalization, vocabularies and thresholds are train-only; unobserved mobility stays masked,
never zero. Taxi has no 2023 source, so rideshare is the primary mobility check. Test 2025 is
exploratory (seen by earlier experiments). Models implemented so far: GRU/TCN baselines;
stage B: chi_dcrnn, chi_gwnet, chi_stgcn, chi_mtgnn, chi_crimeforecaster (reference ports:
DCRNN@602afd9, MTGNN@f811746, CrimeForecaster@694c06d); stage C: mc_gru, chi_hagen,
static control, chi_stshn (port of the Lima implementation, validated against
akaxlh/ST-SHN). Open: ST-HSL, MiST, chi_hetero_temporal, stage D-F models.

### Geo layer training (H3 res9 point events)

`research.chicago.geo` trains on the point-event Gold table `crime_events_geo.parquet`
(`data/chicago/reports/geo_events.md`): H3 res9 hexes x days, matched EWM-30/GRU temporal
baselines on hex counts, territorial PAI by actual hex area, and a broadcast control that
aggregates hex predictions to community areas and compares them with the area-level models
on identical targets. Registry-absent hex-days are true zeros; mobility stays area-level
and is never assigned to hexes. Results: `results/geo_h3/`, `reports/geo_h3/`, plus an
idempotent section in the final report `reports/hetero_graph/report.md`.

```bash
uv run -m research.chicago.geo --stage all --out data/chicago      # build + model + report
uv run python -m unittest tests.test_chicago_geo
```


## Python environment (uv)

The project is managed with [uv](https://docs.astral.sh/uv/). Dependencies are declared in `pyproject.toml` and pinned
in `uv.lock`; there is no `requirements.txt`.

**1. Install uv** (once per machine):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh     # or: brew install uv
```

**2. Create the environment** from the lock file:

```bash
cd crime_data_order
uv sync                 # creates .venv/ with the exact versions from uv.lock (Python ≥ 3.12)
```

uv downloads a suitable Python itself if none is installed. To pick a version explicitly:
`uv python install 3.13 && uv sync --python 3.13`.

**3. Run code** inside the environment. `uv run` syncs `.venv` first if it is out of date:

```bash
uv run -m pipelines.lima.sidpol     # or activate .venv and run python -m pipelines.lima.sidpol
```

**Managing dependencies:**

```bash
uv add <package>          # add to pyproject.toml + uv.lock and install
uv remove <package>
uv lock --upgrade         # bump all pins within pyproject.toml constraints
uv export --no-hashes -o requirements.txt   # only if some tool needs a requirements.txt
```

Commit both `pyproject.toml` and `uv.lock`; `.venv/` is local and should not be committed.

**Extra system tools:**

- `osmium` (for the `osm` stage, OSM extract by bbox): `brew install osmium-tool`
- Google Chrome (only for Lima map PNG screenshots): expected at `/Applications/Google Chrome.app`
- `tools/pdf_to_md.py` declares its own dependencies (docling, pypdf) inline; `uv run tools/pdf_to_md.py <file.pdf>` installs
  them in a separate cached environment, they are not part of `.venv`.

**Apple Silicon:** the default `torch` wheel from PyPI already supports the Metal (MPS) backend; check with
`uv run python -c "import torch; print(torch.backends.mps.is_available())"`.

## Usage

```bash
uv run -m pipelines.lima.sidpol            # all stages: SIDPOL bronze/silver, OSM extract, POIs, gold
uv run -m pipelines.lima.sidpol --stage silver
uv run -m crime_h3.run                     # H3 panel, OSM features, graph, baselines, GNN → data/lima/h3/res9/
uv run tools/pdf_to_md.py docs/<paper>.pdf # PDF → Markdown with images
```

### Lima maps

[`pipelines/lima/map.py`](pipelines/lima/map.py) reads Lima crime reports from the Silver layer, builds an interactive HTML map with Folium, and uses headless Chrome to capture a PNG of that map. Run from the repository root:

```bash
uv run -m pipelines.lima.map                              # map.html and map.png
uv run -m pipelines.lima.map --poi policia --out map_policia  # map_policia.html and map_policia.png
```

`--poi policia` adds a police-station overlay. `--out` sets the filename stem for both outputs.

## Cloud GPU (Nebius)

Run the pipeline on a preemptible H100 VM in Nebius (eu-north1). Everything is driven by
`ops.setup_cloud`; [`docs/nebius_cli.md`](docs/nebius_cli.md) documents the underlying CLI commands and gotchas.

**1. Configure** — `.env` holds the SSH key used for both the script and the Makefile targets:

```ini
SSH_KEY=~/.ssh/nebius1
```

**2. Create the VM and set it up:**

```bash
uv run -m ops.setup_cloud --setup-remote
```

`--setup-remote` first ensures a VM exists (create → wait for public IP → wait for SSH, saving
the IP to `cloud_setup.log`), then runs the remote setup. What `setup_remote` does on the VM:

1. Installs **uv** (`curl -LsSf https://astral.sh/uv/install.sh | sh`) if not present
2. Rsyncs `pyproject.toml` / `uv.lock` (and `requirements.txt` / `.python-version` if they exist)
   to `VM:~/project/`
3. Creates the Python env — `uv sync` from the lockfile (or `uv venv --python 3.12 &&
   uv pip install -r requirements.txt` if a `requirements.txt` is present instead)
4. Deploys `./data/` to `VM:~/project/data/` if the remote dataset is missing. If it already
   exists, refreshes only Gold. Gold is always replaced with the active local snapshot after
   upload/checksum verification, removing old remote Gold versions. Other newer VM-written
   outputs retain incremental `--update` protection; absent local data creates an empty directory.
5. Installs `osmium-tool` via apt (required by the OSM stage)

The VM is **reused** on later runs (the IP is read back from `cloud_setup.log`); it is recreated
only if it no longer exists (spot VMs can be preempted and removed entirely), is unreachable, or
its boot image no longer matches `GPU_IMAGE_ID` in the script. SSH connections are multiplexed
(ControlMaster), so a passphrase-protected key prompts at most once per run — or never, after
`ssh-add ~/.ssh/nebius1`.

**3. Deploy, run, and collect results:**

```bash
# run on the VM (reuses or creates the VM, auto-installs env if missing)
uv run -m ops.setup_cloud --run                                # default: pipelines.lima.sidpol
uv run -m ops.setup_cloud --run --run-args "--stage silver"
uv run -m ops.setup_cloud --run --run-module crime_h3.run       # H3/GNN training on the GPU
uv run -m ops.setup_cloud --run --run-module crime_h3.run --run-args "--stage gnn"

# collect from the VM
uv run -m ops.setup_cloud --pull                                # run logs → ./remote_logs/
uv run -m ops.setup_cloud --pull-results                        # training results → ./data/lima/h3/
uv run -m ops.setup_cloud --pull-results --results-path data/lima/silver

# full cycle in one command: train, fetch the fresh log, fetch the results
uv run -m ops.setup_cloud --run --run-module crime_h3.run --pull --pull-results
```

`--run-module` selects what executes: a module (`pipelines.lima.sidpol` by default) or a script file
(`crime_h3.run` → `uv run -m crime_h3.run`); `--run-args` is forwarded either way. Output is
live-streamed to the terminal **and** appended to `~/project/<module>.log` on the VM — useful
when a spot preemption kills the SSH stream mid-run. `--pull-results` rsyncs a remote project
subpath (default `data/lima/h3/`) into the same location locally, incrementally and without deleting.

`--run`/`--pull`/`--pull-results` call the same Makefile targets used for deployment, which can
also be used directly:

```bash
make deploy-code     # rsync code to VM:~/project/ (excludes .venv/, data/, references/)
make deploy-data     # rsync ./data/ to VM:~/project/data/
make deploy          # both
```

Both `make deploy-data` and `ops.setup_cloud` use `ops.deploy_data`. For each city in the selected
data subtree, Gold is excluded from the ordinary incremental transfer. Its active snapshot is
uploaded to a temporary VM directory and verified against SHA-256 hashes. Only then are the
remote `gold` path and `versions/gold` history removed and the selected snapshot installed.
Gold is replaced even when remote files have newer modification times. Version selection follows
the active local `gold` pointer, so an intentional local rollback is also deployed. No historical
Gold versions or local Bronze reload archives are uploaded. Local Gold/history are not deleted.

```bash
# Deploy Chicago; replace its remote Gold with the active local version
make deploy-data DATA_SRC=./data/chicago/ REMOTE_DATA_DEST=project/data/chicago/

# Preview source/version/destination selection without SSH or file changes
uv run -m ops.deploy_data --source data/chicago --destination project/data/chicago \
    --host ubuntu@VM_IP --dry-run
```

Full `make deploy-data` applies this policy to Chicago and Lima. Selecting `data/chicago`
affects Chicago only. Logs, checkpoints and other VM training results continue to use the
existing incremental policy; deletion is limited to the selected Gold paths and their history.

The VM host is resolved automatically from the latest `is up: id= ip=` record in
`cloud_setup.log`. Verify the GPU on the VM:
`ssh -i ~/.ssh/nebius1 ubuntu@<ip> 'cd project && uv run python -c "import torch; print(torch.cuda.is_available())"'`.

Note: spot VMs can disappear entirely on preemption — anything on the VM is lost unless pulled
back with `--pull-results` (or written to S3). The script transparently recreates the VM on the
next run.

## How this repo is operated (agent mechanics)

Long jobs never block the session — the agent (Kilo) runs them as tracked background
processes and checks on a schedule:

- **Background processes** — data collection and training run as background processes with
  live log tails, never as blocking shell commands. A failure surfaces in the log and the job
  restarts from its resume point, not from scratch.
- **Scheduled wakeups, not polling** — long jobs (VM training, multi-hour fetches) are
  checked via scheduled self-wakeups (~25–55 min): check state, pull partial results,
  reschedule or finish. No busy-waiting, no manual babysitting.
- **Resumable by design** — Chicago bronze keeps monthly part files
  (`bronze/trips/.parts/`, per-key Overpass caches in `bronze/osm/.parts/`); Socrata queries
  page with a day-cursor and bisect the window on server timeouts. Lima trainers checkpoint
  mid-run and skip finished runs, so a preempted VM loses minutes, not hours.
- **Pilot first** — every new pipeline is validated on a 1-month window (plan §5) before the
  full 3-year collection runs.
- **Quality gates at every layer** — G0–G4 reports (`data/chicago/reports/`) are read and
  verified after each stage before the next one starts; assertion failures stop the pipeline.
- **VM orchestration** — `uv run -m ops.setup_cloud --data-path data/<city>` deploys exactly one city's
  subtree; training chains run under `nohup` on the VM (survive SSH disconnects) as small
  shell scripts with log markers (`ALL DONE`, `CHICAGO GRAPH DONE`) — e.g. `lima_all.sh`
  (ST-GNN → ST-SHN v1/v2/v3) chained into `research/chicago/configs/legacy_vm_queue.sh` (waits for Lima, then trains
  the Chicago graph). Results return via `--pull-results` (incremental rsync `--update`:
  never deletes, VM-newer files win).
- **Concurrent-edit awareness** — when files change underneath a running plan (e.g. the POI
  correction on 2026-11-16), stale VM copies are re-pushed and locally produced results that
  the queue would overwrite are archived first.
- **Cost awareness** — the preemptible H100 bills ~$2.15/h; the VM stays up only while work
  is queued, and teardown is manual (see `docs/nebius_cli.md`).

## External reference repos

Read-only copies of other repos for the agent to look at (never installed or run):

```bash
make setup                                        # creates references/ and references/MANIFEST.tsv
make clone REPO_PATH=LightChaser666/RegionDCL     # or a full URL; shallow clone → references/RegionDCL
```

Each clone is recorded in `references/MANIFEST.tsv` (name, url, commit, date) so the set can be rebuilt.

Docs: `docs/archive/crime_h3_gnn_plan.md` (plan), `docs/lima_research.md` (what was built and results),
`osm_implementation.md` (OSM integration).
