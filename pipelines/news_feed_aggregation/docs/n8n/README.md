# Daily Mexico City Bronze

Import `bronze_mexico_city_daily.json` into n8n. Rebuild the export with:

```bash
uv run -m pipelines.news_feed_aggregation.n8n.build_workflow
uv run --extra postgres -m pipelines.news_feed_aggregation.postgres init
```

Select a Neon Postgres credential with TLS in both database nodes and a Header Auth credential in Tavily Search (`Authorization: Bearer <TAVILY_API_KEY>`). Secrets are excluded from the export.

The schedule is 10:00 Europe/Belgrade, including daylight saving changes. Each execution requests the previous completed calendar day in America/Mexico_City using seven configured queries, up to 20 results per query.

A database lease prevents concurrent collection of the same period. A completed period with the same configuration is skipped before Tavily calls. Partial runs can be retried once their lease is released or expires. Publication of run metadata, article occurrences and response artifacts is atomic in Neon. SQL migration 004 adds the lease table and publication function.

Run once manually and verify the final Postgres output before publishing. Importing the export alone does not activate the schedule.
# Silver extraction from Postgres

Run from the repository root with `NEWS_DATABASE_URL` and the existing OpenAI
client settings configured in the root `.env`:

```bash
uv run --extra postgres -m pipelines.news_feed_aggregation.llm --city mexico_city --latest-postgres
```

The command selects the latest complete Bronze run and reads its publications in
one Postgres query. It sends the deduplicated article text to the configured
OpenAI endpoint using the existing extraction schema and saves validated Silver
artifacts under `data/news_feed_aggregation/silver/mexico_city/`.

# GitHub Actions deployment

The [Bronze workflow](../../../../.github/workflows/bronze-n8n.yml) checks the
news-feed tests and verifies that the checked-in n8n export matches the generator.
After changing the Bronze sources, regenerate the export from the repository root:

```bash
uv run python -m pipelines.news_feed_aggregation.n8n.build_workflow
```

Set the following repository settings under **Settings → Secrets and variables → Actions**.

| Kind | Name | Value |
| --- | --- | --- |
| Variable | `N8N_URL` | `https://35.212.232.34.sslip.io` |
| Variable | `N8N_BRONZE_WORKFLOW_ID` | `19a3z9bXv6wyECI5` |
| Secret | `N8N_API_KEY` | n8n API key with workflow read, update and activate access |

From the default branch, use **Actions → Mexico City Bronze n8n → Run workflow**.
Leave **publish** unchecked for verification only. With **publish** checked, the
job updates the existing Bronze workflow, preserves its Tavily and Postgres
credential references, and verifies that the saved version is live. The job
publishes the definition without invoking the Bronze data collection.

