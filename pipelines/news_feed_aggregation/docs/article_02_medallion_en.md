# Medallion Architecture for an LLM News Pipeline in Mexico City

[Read the first article in the series on LinkedIn](https://www.linkedin.com/pulse/collecting-news-geocoding-events-when-open-crime-data-dzhumurat-9b5af/)

![Three layers of news processing in Mexico City: newspaper clippings, extracted incident records, and a street map.](img/medallion-mexico-city-cover.png)

**Medallion Architecture is a classic approach to building data lakes.** We adapted it for an LLM pipeline that processes news from Mexico City. Bronze stores the search results, Silver stores validated event mentions, and Gold stores geocoding results. When the prompt, validation rules, or geocoding service changes, we can rerun the pipeline from the affected layer.

Using a report about Calzada Ermita, we’ll look at what a record contains at each layer and which keys trace a geocoding result back to the original search result. The same structure makes reruns easier to compare. To test two geocoders on the same mentions, we pin the Silver batch and rerun Gold. That saves a second round of search and LLM calls.

Production pipelines often use tools such as [dlt](https://dlthub.com/docs/intro) to load and normalize data and [Dagster](https://dagster.io/docs) to orchestrate runs and dependencies. At our scale, a Python implementation with file snapshots and manifests is enough.

## Bronze: collecting search results within a defined window

```mermaid
flowchart LR
    subgraph INPUT["Inputs"]
        CFG["City configuration and query list"]
        WINDOW["Collection window"]
        OPTIONS["Search provider and result limit"]
    end
    CFG --> SEARCH["Bronze: run queries and save the results"]
    WINDOW --> SEARCH
    OPTIONS --> SEARCH
    subgraph OUTPUT["Outputs from one collection run"]
        RAW["Raw provider responses"]
        RESULTS["results.jsonl: results and ranks by query"]
        INDEX["url_index.jsonl: URL index"]
        MANIFEST["manifest.json: run parameters and status"]
    end
    SEARCH --> RAW
    SEARCH --> RESULTS
    SEARCH --> INDEX
    SEARCH --> MANIFEST
```

We use [Tavily Search](https://docs.tavily.com/documentation/api-reference/endpoint/search) by default. Bronze keeps the results of each query, including repeated appearances of the same URL.

**The original URL is the starting point for tracing a record.** The key `(city, run_id, query_id, rank)` identifies a specific search result in Bronze. Silver uses the original URL to derive `page_id`.

Here is a row from `homicide/results.jsonl` for the report about Calzada Ermita. The example omits some fields and shortens the redirect URL. In the next section, Silver refers back to this file and rank `8`.

```json
{
  "run_id": "20261126T054047968083Z_6baa7564",
  "query_id": "homicide",
  "rank": 8,
  "result": {
    "url": "https://www.google.com/url?…",
    "title": "¿Qué se sabe de Andreus Mario González, el exreo asesinado en Ermita Iztapalapa señalado por extorsiones?",
    "published_date": null
  }
}
```

The backfill stores one snapshot per week. If the collection parameters match a completed run, it reuses that snapshot.

## Silver: the validated mention contract

Silver reads pinned Bronze snapshots. Before calling the LLM, it groups identical URLs and keeps references to every appearance. It extracts an event type, date, and location description linked to supporting excerpts from the article. Accepted mentions go to `mentions.jsonl` for Gold. Validation outcomes and rejection reasons stay in Silver artifacts. The response schema for [Azure OpenAI](https://azure.microsoft.com/en-us/products/ai-foundry/models/openai/) is defined in [`extraction_schema.py`](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research).

The Calzada Ermita example shows how two Silver artifacts fit together. Both excerpts below are shortened records from the saved run.

**The page record, `<page_id>.json`,** stores the extraction status and references to Bronze search results.

```json
{
  "page_id": "c99feb10cd408707befcdb9fe35f79ad393b6e75d3e5708915c510ae12022f4a",
  "status": "extracted",
  "bronze_references": [
    {
      "file": "homicide/results.jsonl",
      "rank": 8
    }
  ]
}
```

**A row in `mentions.jsonl`** stores one accepted mention. The same page has a separate `homicide` row with a different `mention_index`.

```json
{
  "page_id": "c99feb10cd408707befcdb9fe35f79ad393b6e75d3e5708915c510ae12022f4a",
  "mention_index": 0,
  "event_type": "shooting",
  "event_date": "2026-10-23",
  "place_text": "Calzada Ermita"
}
```

## Gold: geographic enrichment

Gold reads the accepted mentions from `mentions.jsonl` in the selected Silver run. For each mention, it writes the geocoding candidates, review status, and, when a candidate is accepted, coordinates and precision to `places.jsonl`. The Gold manifest records which Silver run supplied the input.

The map exporter reads the `places.jsonl` files specified by the selected Gold manifest and keeps the records eligible for display.

## Data schemas and keys across layers

Run IDs and row references let us trace a Gold result back to the original Bronze search results. There is no shared `event_id` for grouping coverage of the same incident across publications yet.

| Layer | What one row represents | Key fields |
|---|---|---|
| Bronze · `results.jsonl` | One appearance of a URL in search results | `run_id`, `query_id`, `rank`, `ingested_at`, and `result` with the URL and provider fields |
| Silver · `mentions.jsonl` | One accepted event mention | `page_id`, `mention_index`, `url`, `bronze_url`, `event_type`, `event_date`, `place_text`, `quote`, `geo_entity`, prompt version, and model |
| Gold · `places.jsonl` | The geocoding outcome for one Silver mention | Mention fields, `source_row_index`, `status`, `review_reasons`, `candidates`, `selected` when a candidate is accepted, and `local_map_eligible` |

```mermaid
flowchart TD
    G["Gold: record in places.jsonl"]
    S["Silver: mention in mentions.jsonl"]
    P["Silver: page record in page_id.json"]
    B["Bronze: one or more search results in results.jsonl"]

    G -->|"input.source_run from the Gold manifest and source_row_index from the record"| S
    S -->|"page_id within the same Silver run"| P
    P -->|"bronze_run_id from the Silver manifest plus file and rank from bronze_references"| B
```

- **Gold → Silver.** The Gold manifest’s `input.source_run` identifies the Silver run. The Gold record’s `source_row_index` points to the zero-based row in `mentions.jsonl`. Gold also carries `page_id` and `mention_index`.
- **Silver → Bronze.** `page_id` is the SHA-256 hash of the original Bronze URL. It links the mention to `<page_id>.json`, where `bronze_references` stores result files and ranks. The Silver manifest’s `bronze_run_id` identifies the run containing those files. `mention_index` distinguishes mentions on one page within a Silver run and can change if extraction is repeated.
- **In Neon.** `news_ops.runs` identifies a run by `(city, layer, run_id)`. `news_ops.lineage` records its input run. The primary key in `bronze.publications` is `(city, run_id, query_id, rank)`. In `silver.mentions` and `gold.places`, it is `(city, run_id, row_index)`. The Gold import checks that `source_row_index` exists in the specified Silver run.

For the Calzada Ermita shooting record, Gold stores `source_row_index: 6`. Read `input.source_run` from the Gold manifest, then open the seventh row of that run’s `mentions.jsonl`. Follow its `page_id` to the page record. Its `bronze_references` points to rank 8 in `homicide/results.jsonl`. The chain is available even when a record has no coordinates suitable for the map.

## The funnel for one Mexico City batch

We count publications by their original URL within each Bronze snapshot. A publication with several mentions counts once in Silver or Gold if at least one mention passes that stage’s checks.

```mermaid
flowchart TD
    A["666 search results"] -->|"289 repeat URL appearances merged"| B["Bronze: 377 publications"]
    B -->|"284 publications with no accepted mention"| S["Silver: 93 publications"]
    S -->|"65 publications with no accepted geocoding result"| G["Gold: 28 publications with accepted geocoding"]
```

All **93 Silver publications** went into Gold, for a total of **163 mentions**. Geocoding checks accepted **41 mentions from 28 publications**. Gold retains the remaining results with their review statuses.

## Rerunning individual layers

### Why pin the inputs?

Selecting the latest directories can pick up test runs or collections made with different settings. A batch manifest pins the input snapshots and their file checksums. Silver verifies the Bronze snapshots, and Gold verifies the input files of the selected Silver batch.

![Three rerun paths showing how a new prompt, updated validation rules, or changed geocoding rules affect the pipeline.](img/medallion-rerun-en.png)

[Mermaid source for this diagram](img/medallion-rerun-en.mmd).

When only local validation changes, `--revalidate-only` checks saved responses against the same source texts. Changing the prompt or model requires fresh LLM responses. If the updated Silver output changes the set of mentions, we rebuild Gold and the map from the new batch. [Commands and stage handoffs](README.md#команды-и-передача-между-этапами).

Before running Gold, `--dry-run` shows which Silver runs will be used and how many mentions they contain.

[Project code on GitHub](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research).
