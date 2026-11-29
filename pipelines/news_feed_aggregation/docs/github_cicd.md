# GitHub CI/CD for Mexico City Bronze in n8n

The [Mexico City Bronze n8n workflow](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/actions/workflows/bronze-n8n.yml) verifies the news-feed pipeline and can publish the checked-in Bronze definition to the existing n8n workflow. The deployment is limited to Mexico City Bronze.

## From pull request to active workflow

```mermaid
flowchart TD
    PR["Pull request with matching paths"] --> Verify
    Manual["Manual dispatch"] --> Verify
    Verify["verify · install locked dependencies, run tests, compare export"] --> Passed{"Checks passed?"}
    Passed -->|No| Failed["Run fails"]
    Passed -->|Yes| Eligible{"Manual dispatch on the default branch with publish enabled?"}
    Eligible -->|No| Checked["Verification complete"]
    Eligible -->|Yes| Read["Read the existing workflow and preserve credential references"]
    Read --> Changed{"Definition changed?"}
    Changed -->|Yes| Save["Save the definition in n8n"]
    Changed -->|No| Active
    Save --> Active{"Saved version already active?"}
    Active -->|No| Activate["Activate the saved version"]
    Active -->|Yes| Confirm
    Activate --> Confirm["Read back the workflow and confirm the active version"]
```

## Continuous integration

GitHub runs the `verify` job for pull requests that touch the workflow, the news-feed pipeline, its tests, or the Python dependency files. It also runs this job on every manual dispatch. The runner installs the locked Python dependencies with uv, runs the `test_news_feed_*.py` suite, regenerates the Bronze JSON, and fails if the result differs from the checked-in export.

After changing the generator or its inputs, regenerate the export from the repository root and include it with your changes.

```bash
uv run python -m pipelines.news_feed_aggregation.n8n.build_workflow
uv run python -m unittest discover -s tests -p 'test_news_feed_*.py'
git diff -- pipelines/news_feed_aggregation/n8n/bronze_mexico_city_daily.json
```

The CI runner uses Ubuntu and Python 3.12. It installs dependencies with `uv sync --locked --python 3.12` and runs the checks with `uv run --no-sync`. The export comparison catches changes to queries, node code, or settings when the generated JSON was left out of the pull request.

## Continuous delivery

1. In GitHub, open **Actions → Mexico City Bronze n8n → Run workflow** and select the default branch.
2. Leave **Publish the generated definition to n8n** unchecked for verification only. Check it to request a live publication after verification passes. Merging a pull request does not deploy.
3. Open the run and check that both `verify` and `publish` succeeded. The publish job prints `Published Bronze version: …` after reading the workflow back from n8n and confirming that the saved version is active.

The publish job is restricted to manual dispatches on the default branch. A concurrency group prevents simultaneous publish jobs. The [deployment script](../n8n/deploy_bronze.py) fetches the existing workflow, checks its name, and preserves node IDs and credential references for matching node names and types. It updates the definition only when it differs, then activates the saved version if needed. Publishing does not invoke Bronze collection. Collection runs on the n8n schedule described in the [Bronze runbook](n8n/README.md).

The script talks to `/api/v1/workflows/<id>` over HTTPS. It sends a GET before any update, uses PUT when the definition differs, and posts to `/activate` when the saved version needs activation. The final GET must return an active workflow whose `activeVersionId` matches the saved `versionId`. A repeat deploy can pass without writing anything when the same definition is already active.

Node names and types determine which n8n credential references carry over. If a change renames a Tavily or Postgres node, review the mapping before running the deploy. The script fails before updating the workflow if a required credential reference is missing.

## Repository configuration

Open **Settings → Secrets and variables → Actions** in GitHub.

| Kind | Name | Purpose |
| --- | --- | --- |
| Variable | `N8N_URL` | HTTPS base URL of the n8n instance |
| Variable | `N8N_BRONZE_WORKFLOW_ID` | ID of the existing Mexico City Bronze workflow |
| Secret | `N8N_API_KEY` | API key permitted to read, update, and activate the workflow |

The existing n8n workflow must already have its Tavily Header Auth credential and Neon Postgres credentials attached. If verification fails, review the test or export-diff step before dispatching again. If publishing fails, open the `Update and publish Bronze` step to identify the failing API request or credential check. An update can succeed before activation fails, so verify the active version in n8n before treating that run as deployed.

## Deployment history

The first run passed verification but received HTTP 401 on the initial n8n GET and stopped before sending any update. If this recurs, confirm that the key is valid for the instance in `N8N_URL`, update the existing repository secret `N8N_API_KEY`, and start a fresh publish dispatch. [First deployment run](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/actions/runs/45868437321)

After the key was replaced, both jobs succeeded on November 26, 2026. The publish job confirmed that version `03b225e5-555b-4c59-9697-793c7b3277e0` was active in n8n. [Successful deployment run](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/actions/runs/45871312157)
