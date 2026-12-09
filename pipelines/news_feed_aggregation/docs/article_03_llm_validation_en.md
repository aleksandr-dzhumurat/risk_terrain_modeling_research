# Validating LLM-Extracted Events and Locations

[Read the first article in the series on LinkedIn](https://www.linkedin.com/pulse/collecting-news-geocoding-events-when-open-crime-data-dzhumurat-9b5af/)

![Highlighted excerpts connect a news report to the event type, date, and location in a structured record.](img/llm-validation-mexico-city-cover.png)

A single news report can mention the site of an attack, the address of a police station, and the date of an arrest. In **Silver**, the LLM links the event type, date, and location to the right incident and selects supporting quotes. A local validator checks the response against the source text. Without that check, schema-valid JSON can send the geocoder to the wrong place. Accepted mentions pass to Gold through `mentions.jsonl`.

```mermaid
flowchart TD
    T["News article text"] --> N
    subgraph SILVER["Silver: extraction and validation"]
        N["Prepare source text"] --> L["LLM: event type, date, location, and supporting quotes"]
        L --> V{"Validate against the source text"}
        N -.->|Same text| V
        V -->|Mention accepted| M["mentions.jsonl: validated mention"]
        V -->|Mention rejected| X["Silver artifacts: rejection reason"]
    end
    M --> Q
    subgraph GOLD["Gold: geocoding"]
        Q["Build query from place name, type, and address context"] --> G["Geocoder returns candidates"]
        G --> C["Validate candidates"]
        C --> O["places.jsonl: status, candidates, and coordinates with precision when accepted"]
    end
```

## The Silver extraction contract

### Model request

In the Azure OpenAI request, the `system` message contains the Mexico City extraction rules. The `user` message contains serialized JSON with the source text and metadata. The example below shows the payload passed in `user`. The system prompt lives in `prompts/mexico_city.txt`. [Request assembly in `extract.py`](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/blob/main/pipelines/news_feed_aggregation/extract.py).

```json
{
  "url": "https://example.org/noticia",
  "title": "Agresión en el Parque México",
  "published_date": "2026-11-19T16:00:00Z",
  "source_text_kind": "raw_content",
  "source_content_kind": "article_or_caption",
  "publication_day_local": "2026-11-19",
  "collection_reference_date": "2026-11-20",
  "city_timezone": "America/Mexico_City",
  "source_text": "El 18 de noviembre de 2026, dos personas fueron agredidas a golpes en el Parque México, en Ciudad de México."
}
```

### What the system prompt specifies

Excerpts from the Mexico City system prompt:

```text
Extract urban event mentions in Mexico City from the supplied news text.

The quote must explicitly support the event type: gunfire for shooting and detention
for arrest. Disappearance or discovery of bodies is not evidence of shooting.

location_evidence is a continuous verbatim passage from source_text, containing the
place name and any administrative context for THIS event, not another event or the publisher.
```

`place_text` contains the place name as written in the article. `geo_entity.location_evidence` preserves a continuous excerpt with the geographic context, and `date_evidence` supports the event date. [Prompt and validation rules](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research).

### Response schema and extraction example

We pass `SCHEMA` to `/chat/completions` through `response_format` with `strict: true`. The root object and each mention disallow extra keys. Every declared field is required, including nullable fields. In the request below, `request_data` is the object shown above and `prompt` is the full system prompt. [Response schema in `extraction_schema.py`](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/blob/main/pipelines/news_feed_aggregation/extraction_schema.py).

```python
import json

payload = {
    "model": model,
    "messages": [
        {"role": "system", "content": prompt},
        {"role": "user", "content": json.dumps(request_data, ensure_ascii=False)},
    ],
    "stream": False,
    "response_format": {
        "type": "json_schema",
        "json_schema": {
            "name": "urban_news_mentions",
            "strict": True,
            "schema": SCHEMA,
        },
    },
}
```

This excerpt shows field constraints for one item in `mentions`. The API receives the full schema.

```json
{
  "event_date": {"type": ["string", "null"]},
  "event_month": {"type": ["integer", "null"], "minimum": 1, "maximum": 12},
  "place_text": {"type": "string"},
  "quote": {"type": "string"},
  "date_evidence": {"type": ["string", "null"]}
}
```

| Status | What the model reports |
|---|---|
| `extracted` | The source supports one or more event mentions |
| `not_relevant` | The page is out of scope, with a reason in `relevance_reason` |
| `insufficient_evidence` | The text provides insufficient evidence, with a reason in `insufficient_evidence_reason` |

Response for the Parque México example:

```json
{
  "status": "extracted",
  "relevance_reason": null,
  "insufficient_evidence_reason": null,
  "mentions": [
    {
      "event_type": "assault",
      "event_date": "2026-11-18",
      "event_year": 2026,
      "event_month": 11,
      "event_day": 18,
      "date_precision": "day",
      "started_at": null,
      "ongoing": null,
      "place_text": "Parque México",
      "quote": "El 18 de noviembre de 2026, dos personas fueron agredidas a golpes en el Parque México, en Ciudad de México.",
      "date_evidence": "El 18 de noviembre de 2026",
      "time_evidence": null,
      "geo_entity": {
        "place_name": "Parque México",
        "address_text": null,
        "city": "Ciudad de México",
        "state": null,
        "district": null,
        "place_type": "park",
        "location_evidence": "en el Parque México, en Ciudad de México",
        "location_relation": "at"
      }
    }
  ]
}
```

`location_relation` distinguishes events at a place (`at`), near it (`near`), or along a route (`route`).

### Source text and artifacts

From the pinned Bronze snapshot, we read the search snippet in `result.content`. Tavily Search returned this snippet about Calzada Ermita at rank eight for the `homicide` query:

> El hombre asesinado en Calzada Ermita había salido recientemente del Reclusorio Norte, donde fue señalado por presuntas extorsiones.

The snippet names the street. The event date became available after enrichment with Tavily Extract. The model and validator use the same normalized text, saved as `<page_id>.source.txt`. We also retain the LLM response and rejection reasons for auditing.

### How the validator checks location evidence

The validator checks that `location_evidence` appears in the source text and supports the structured location components. In the Parque México example, the quote contains the park’s name. In the Calzada Ermita run, the model returned `district: "Iztapalapa"`, although the location quote did not contain that name. The validator set `district: null`, retained the street name, and added `unsupported_geo_district_removed`. [Location validation in `geo_entities.py`](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/blob/main/pipelines/news_feed_aggregation/geo_entities.py).

### What changed after the Silver audit

- **Incomplete input.** In an early audit, only a search snippet was available for 239 of 340 pages.
- **Different inputs for extraction and validation.** The model quoted visible text, while the validator searched the Markdown markup. Normalizing both inputs to plain text fixed the mismatch.
- **Revalidation.** Rerunning the validator on the same saved responses raised the number of accepted mentions from 47 to 50 without API calls. In the Ermita case, the validator recovered the verbatim place name by checking it against the source. The comparison held the model responses fixed. [Silver audit materials](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research).

### When the GPT API blocks extraction

Azure OpenAI blocked three requests involving reports of violence with `content_filter`. We record the `error` status and provider code, then continue processing the other pages. In separate extraction runs, we used **Microsoft Decision** with the same Silver validator.

### Classification and dates

The search category determines how pages are collected in Bronze. Silver assigns event types from supporting quotes. A single report about a fatal shooting can yield both `shooting` and `homicide` mentions. For Mexico City, we filter `mass_event` at the mention level, so other accepted mentions from the same page are retained.

We store `published_date` as metadata and populate `event_date` from `date_evidence`. For partial dates, we keep the known components and `date_precision`. In the Mexico City profile, a mention with a supported location can proceed to Gold with `event_date: null`.

### Statuses in the Silver report

For `not_relevant` responses, we record `relevance_reason`. The Silver report groups pages by their original search categories.

| Column | Meaning |
|---|---|
| `pages` | Pages checked |
| `extracted` | Pages with an accepted mention of the target type |
| `not confirmed` | The target type was not accepted and no specific validation issue was flagged |
| `unresolved` | The target type was not accepted because of an error, rejection, or source-text issue |

The same URL can appear in several search categories or weekly snapshots.

## Tracing and model comparison

In LangSmith, we use traces to identify whether a failure occurred during source preparation, extraction, or local validation. We tag related runs with `comparison_id` and `model_variant`. [Observability setup](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research).

For pairwise comparisons, we hold Bronze, the prepared source texts, and the validator fixed. The comparison script matches results by page and reports differences in extracted fields and acceptance decisions. It reports unmatched pages and technical failures separately. We plan to measure extraction recall and accuracy for event types, dates, and locations on an independently annotated sample. [Model comparison in `compare_models.py`](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/blob/main/pipelines/news_feed_aggregation/compare_models.py).

## Human annotation and a classifier

Spanish-speaking annotators will label article relevance, event classes, and excerpts supporting dates and locations. The pilot will include accepted and rejected pages, snippets, and ambiguous locations. We will have two annotators independently label a subset and review disagreements. We keep articles about the same incident in one split and hold out a later period for testing.

We plan to train a classifier on these labels to screen articles from RSS and publisher feeds before extraction. Before moving away from Tavily, we will compare source coverage, missed articles, and processing costs.

[Project code on GitHub](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research).
