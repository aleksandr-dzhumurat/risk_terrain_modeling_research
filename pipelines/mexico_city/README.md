# Mexico City (CDMX) offline runbook

See the [implementation plan](../../docs/mexico_city_implementation_plan.md) for the research design.
The implemented target counts **public FGJ records** by the local day an investigation opened.
It does not estimate unique crimes, victims, or what was publicly visible on any historical day.
No FGJ, boundaries, or OSM data have been downloaded or validated for this implementation.

## First live build attempt

The [January 2025 source plan](fgj_2025_01_source_plan.json) selects the official cumulative FGJ
CSV and the INEGI 2020 alcaldía GeoJSON. It excludes the separate 2024 CSV, which the catalog
describes as ending in July. Coverage through January 31, 2025 is a catalog claim, not an audited
date range. The first live attempt stopped before publication: the CKAN metadata request and
direct checks on the CSV and GeoJSON hosts timed out from the build machine. No Bronze snapshot
was published, so the audit, Silver and Gold were not started.

The [2026-11-23 connectivity check and recovery procedure](../../docs/mexico_city_bronze_blocker.md)
confirmed connect timeouts outside the sandbox for the official metadata, CSV, and boundary
URLs, including the `www` metadata host. This establishes a connectivity blocker from the
tested environment, not a proven worldwide outage. The downloader already retries file
requests; increasing read timeouts alone does not resolve a connection that never opens.

Once the official hosts are reachable, rerun the same intake:

```bash
uv run --offline --no-sync -m pipelines.mexico_city.etl --stage bronze \
  --snapshot-id fgj_2025_01 --plan pipelines/mexico_city/fgj_2025_01_source_plan.json --allow-download
```

If you already have official copies, use `path` entries in a separate acquisition plan and record
their original URLs and checksums. Continue with the audit before approving Silver or declaring
coverage for Gold.
For a fully local plan, remove active `url`/`ckan`/`datastore` entries, keep the original URL
as `source_url`, and use `path` plus the file's `sha256`; retaining `ckan` still triggers a
metadata request even for a local file. Preserve the original plan separately.

## Before downloading

Commands run from the repository root. `--dry-run` never accesses the network; both CKAN
discovery and remote Bronze ingestion refuse to run without `--allow-download`. An approved
network run should first confirm the catalog's canonical files, available metadata/dictionaries,
boundary version, and expected transfer size. This workflow does not implicitly download data,
install dependencies, deploy to a VM, or activate mutable versions.

```bash
uv run --offline --no-sync python -m unittest discover -s tests -p test_mexico_city.py
uv run --offline --no-sync -m pipelines.mexico_city.etl --help
```

## Inputs and gates

1. **Source plan** (`--plan` for `bronze`): JSON with `resources`. Every resource has `id`,
   `role`, and one of `path` (relative to the plan), `url` (HTTPS plus `sha256` or `ckan.base`),
   or `datastore` (`base`, optional `page_size`). Collections can include `dictionary`,
   `catalog`, a `boundaries` GeoJSON, and `comparison` CSVs alongside the canonical `crime`
   resources. Select either one `cumulative` file or `annual` files with distinct integer
   `year`s. Set each CSV's `encoding`, `delimiter`, `date_formats` (`open` and `event`),
   and optional `time_format`, `fields` overrides, `components`, and `expected_rows`. Use
   `compare_fields` for a multiset comparison and `compare_resource_ids` to restrict it to
   overlapping canonical files. Retain license, source year/state, and catalog notices in the plan.
2. **Source audit**: `--stage audit --bronze-snapshot ID` writes a versioned report, monthly QC,
   and duplicate/point distributions. Pass a plan with a `boundary` object to enable point QC.
   It does not infer coverage from observed records. Bronze retains raw bytes and parse failures;
   unresolved parse errors and expected row-count mismatches block Silver.
3. **P0 approval** (`--plan` for `silver`): set `approved_bronze_sha256` to the Bronze manifest's
   SHA-256, `approved_row_unit` to `public_fgj_record`, and add an `approval_note`. `boundary`
   needs `crs`, `code_field`, `name_field`, and optionally `aliases` (stable code → list of names).
   The real build requires 16 districts. Set `crime_mapping` (raw `delito` → category or `null`
   to exclude), `unmapped` (`other` or `exclude`), `[start, end)` dates, `train_end`,
   `coverage_evidence`, and `covered_intervals` (pairs of ISO dates, exclusive end). Set
   `calendar` with `version`, `source` and `holidays` (explicit Mexican/CDMX dates). After
   reviewing coordinate support, record per-resolution approval in `approved_h3` (`h3_8`, `h3_9`).
4. **Gold**: build `--support alcaldia` for a history-only smoke run. There is no fallback from
   source district to catalog district or the point join. To add OSM, pass `--osm-snapshot ID`
   with `osm/ID/pois.geojson` and `manifest.json` under the CDMX root. The manifest declares
   `format: "osm_poi_geojson"`, `crs: "EPSG:4326"`, `buffer_m` (at least 1000), `sha256`,
   `source_url`, `license: "ODbL-1.0"`, `attribution`, `state_date`, and `mode` (`historical`
   or `latest_retrospective`). Each feature has `osm_type`, `osm_id` and `tags` in `properties`.
   The POI loader is offline. Preparing the Geofabrik PBF extract and demonstrating its
   historical coverage are separate tasks, not performed by this implementation.
5. **Benchmark**: copy the [draft protocol](../../research/mexico_city/configs/protocol_v1.json),
   freeze it with the Gold hash, geography, approved date cuts, and note, then `build`, `check`,
   and `train` using `research.mexico_city.main`. `train` scores validation by default. Test
   requires `--confirm-test` with the original model config hash in the frozen allowlist.
   `compare` requires the same dataset and dates and produces paired 7/28-day block intervals.

The [implementation plan's command examples](../../docs/mexico_city_implementation_plan.md#10-порядок-реализации-и-definition-of-done)
show the complete order. `research/mexico_city/configs/validation_queue.sh` runs a predeclared
set of validation configs, stops on the first failure, and records an exit status.

## Implemented vs. pending

- Implemented model arms: `static`, `weekday`, `ewm`, `gru`, `tcn`, environment-only `poisson`,
  and `lightgbm`. Neural arms can enable OSM, shuffle OSM, or use physical, self-only, relabeled,
  or dense graph controls. Model selection and matched configuration budgets are research protocol
  decisions, not automatic sweeps.
- Synthetic end-to-end evidence: Bronze parse/audit, Silver geography, district and H3 Gold,
  OSM feature construction, CPU GRU+OSM+graph and EWM validation, territorial metrics and paired
  intervals. No real source coverage, CUDA performance, or model effectiveness is claimed.
- Pending: real source/coordinate/coverage review, PBF-to-POI preparation, occurrence-day benchmark
  and maturity calibration (the as-of ledger and causal history helper exist), final multi-seed
  summaries, checkpoint resume, and a CDMX-specific VM watcher. Roads, hierarchy, and Phase D
  are deferred until the preceding comparisons justify them.
