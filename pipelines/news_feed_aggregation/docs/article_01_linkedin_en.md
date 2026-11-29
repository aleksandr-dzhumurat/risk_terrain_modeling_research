# Collecting News and Geocoding Events When Open Crime Data Is Limited — an n8n, Tavily, and Azure PoC

![Newspaper clippings flow into a street map against the backdrop of Mexico City’s Angel of Independence.](img/mexico-city-news-geocoding.png)

In earlier articles on Lima and Chicago, we started with records that already had dates and locations. That let us ask what urban features and graph neural networks could add to forecasts based on event history. [Experiments in Lima and Chicago](https://www.linkedin.com/pulse/what-graph-neural-networks-add-beyond-event-history-lima-dzhumurat-ksxef/).

**How do you build that event history in a city where open crime statistics are unavailable or only published for large areas?** Local news is one possible source. In this proof of concept, we use Mexico City to show how to find coverage, extract reports of incidents, and determine what level of geographic precision the text supports.

[Tavily](https://www.tavily.com/) finds articles and retrieves their text when needed. [Azure OpenAI](https://azure.microsoft.com/en-us/products/ai-foundry/models/openai/) extracts event mentions using a strict JSON schema. [n8n](https://n8n.io/) schedules the daily collection workflow.

Four challenges surfaced early:

- **Finding enough context.** Several searches can return the same URL, and a short search snippet may omit the incident’s date or location.
- **Validating LLM output.** A well-formed JSON response can still assign a police station’s address or an arrest date to the incident itself. We check the extracted fields against the article.
- **Matching the precision of the source.** If an article names only a neighborhood, that is the precision we keep. Similar street names can also lead to competing geocoding candidates.
- **Avoiding unnecessary API calls.** When validation rules change, we can replay stored LLM responses. When geocoding changes, we can reuse validated mentions.

## From search queries to the map

We send **14 thematic queries in Spanish** to Tavily Search. Each starts with `CDMX`, short for *Ciudad de México* (Mexico City). Here are the first three:

- `CDMX (balacera OR disparos OR "ataque armado")` (shootout, gunfire, or armed attack).
- `CDMX (agresión OR ataque OR riña OR pelea OR golpiza OR "lesiones por golpes" OR asalto OR "robo con violencia")` (assault, attack, altercation, fight, beating, injuries from blows, robbery, or violent theft).
- `CDMX ("asalto a peatón" OR "asalto a pasajeros" OR "asalto en transporte público" OR "robo con violencia a transeúnte")` (robbery targeting pedestrians, passengers, or public transport users).

…

At up to 20 results per query, that gives us **at most 280 search results per collection window before deduplication**. An article can appear under both shooting and homicide, for example. The full query set is in [queries_mexico_city.json](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/blob/main/pipelines/news_feed_aggregation/queries_mexico_city.json).

We use **Medallion Architecture** to keep a traceable path from a point on the map back to the original article and to make individual stages rerunnable.

- **Bronze** records every appearance of a URL, along with the query ID and search rank.
- **Silver** groups identical URLs before LLM processing, retains the records of where each URL appeared, and uses the most complete available text. It validates extracted event mentions against the source.
- **Gold** adds geocoding candidates, precision, and review status. The map uses Gold records that pass those checks.

![Architecture diagram in English showing search, Bronze, Silver, Azure OpenAI extraction, Gold geocoding, LangSmith, and map export.](img/pipeline-architecture-en.jpg)

The unit of output is an **event mention in an article**. Multiple outlets can cover the same incident, and some incidents never make it into the search results. What we collect depends on editorial coverage, page availability, and our queries.

## One article through the pipeline: Calzada Ermita

**What went into the model.** Tavily Search returned an article at rank eight for the `homicide` query. After following the redirect, Tavily Extract retrieved the article. The model received the cleaned Spanish text, headline, URL, and metadata. The publication date field was empty. [Original article on Guillermo Ortega](https://guillermoortega.com/pais/que-se-sabe-andreus-mario-gonzalez-el-exreo-asesinado-en-balacera-iztapalapa-senalado-por-extorsiones).

Two excerpts from the input:

> El ataque ocurrió el viernes **23 de octubre de 2026** […].
>
> El **ataque armado** en **Calzada Ermita** […] **Ampliación Ricardo Flores Magón**, cerca de la **estación Atlalilco** […].

The article dates the attack to **October 23, 2026** and places it on **Calzada Ermita**, in **Ampliación Ricardo Flores Magón**, near **Atlalilco Metro station**.

**What Silver retained.** The model extracted two mentions of the same attack, labeled `shooting` and `homicide`. Both kept the date and the street name. The neighborhood and metro station remained in the supporting quotation. The validator cleared the separate city, region, and district values because the location quotation did not support those values.

**What [Google Geocoding](https://developers.google.com/maps/documentation/geocoding/requests-geocoding) returned.** The two street candidates were **Ermita Iztapalapa** and **Privada Ermita Iztapalapa**. Both had a name-token overlap score of `0.5`, and their coordinates represented street centers. In this run, the local landmarks were present in the quotation but absent from the structured location fields. Both records received `needs_review` and were left off the event map. [Ermita Iztapalapa in Google Maps](https://www.google.com/maps/search/?api=1&query=Ermita+Iztapalapa%2C+Ciudad+de+M%C3%A9xico&query_place_id=ChIJk29wgYX90YUReVEZJv7WaIU), [Privada Ermita Iztapalapa in Google Maps](https://www.google.com/maps/search/?api=1&query=Privada+Ermita+Iztapalapa%2C+Ciudad+de+M%C3%A9xico&query_place_id=ChIJJ0wzE-P90YURLEhSnklCzbo).

![English map screenshot showing Calzada Ermita Iztapalapa, Privada Ermita Iztapalapa, and Atlalilco Metro station on an H3 grid.](img/ermita-webapp-screenshot-en.png)

*Segments of the two candidate streets on an H3 grid. The exact location of the incident remains uncertain.* [OpenStreetMap contributors](https://www.openstreetmap.org/copyright).

## Daily collection in n8n

The n8n workflow processes the previous complete calendar day in Mexico City time. It can run on a schedule or be triggered manually. Before sending paid requests, it claims the window in [Neon PostgreSQL](https://neon.com/) to avoid collecting the same period twice. It then runs the Tavily queries, assembles Bronze, and writes the results to Neon. Silver, Gold, and map export run separately.

The **Executions** tab shows which steps completed and how long they took. In the screenshot, Bronze run **#8** completed successfully in **23.3 seconds**.

![n8n execution history and the successful Bronze workflow run #8.](img/n8n-bronze-executions.jpg)

## What comes next

The next three articles will cover the Bronze, Silver, and Gold contracts and geographic enrichment, then validation, [LangSmith](https://www.langchain.com/langsmith/observability) tracing, and human labeling for a future classifier, and finally how we build the map from a saved Gold batch.

Longer term, I’d like to move the full pipeline to the [Nebius](https://nebius.com/) stack, from news collection and fact extraction through geocoding and map export.

[Project code on GitHub](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research).
