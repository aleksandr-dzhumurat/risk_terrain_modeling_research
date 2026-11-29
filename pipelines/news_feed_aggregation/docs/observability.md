# LangSmith: наблюдаемость новостного LLM-пайплайна

Реализовано по архитектуре предоставленного `nebius_workshop/docs/observability.md`,
с адаптацией к локальным Bronze/Silver и Azure HTTP-клиенту. Медиа/FFmpeg и LangGraph
в этом проекте не используются и не добавляются.

## Установка и включение

```bash
uv sync --extra observability
```

В корневой `.env` (пример без секретов — [.env.example](../.env.example)):

```dotenv
LANGSMITH_TRACING=true
LANGSMITH_API_KEY=your-langsmith-key
LANGSMITH_PROJECT=crime-news-cdmx
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_LOG_CONTENT=false
```

`1/true/yes/on` без учёта регистра включают трассировку. По умолчанию она выключена:
LangSmith SDK не импортируется и запросы к нему не выполняются. Включённая трассировка
без ключа/SDK останавливает запуск до LLM-запросов. Само добавление кода не включает
отправку данных: `.env` пользователя автоматически не изменяется.

```bash
# Реальный LLM test + его трасса:
uv run --extra observability -m pipelines.news_feed_aggregation.llm --test
# Реальная обработка одной новости из последнего complete Bronze:
uv run --extra observability -m pipelines.news_feed_aggregation.llm --limit 1
```

Эти команды отправляют запросы и расходуют LLM-токены. При обычном `uv run` без extra
опциональный SDK может быть удалён при синхронизации; используйте `--extra observability`.

## Что трассируется

```text
silver.extract_latest
  extract_page
    chat.completions (llm)
    validate_mentions
```

- Root metadata: `entrypoint`, pipeline, Bronze/Silver run IDs, prompt version,
  requested model. Страницы связываются через хэш URL `page_id`, без экспорта URL metadata.
- LLM: deployment, фактический model ID из ответа, latency по start/end span,
  input/output/total tokens, cached input tokens, finish reason.
- JSON validation: отдельный child span с ошибкой при невалидном результате.
  Caught page errors и partial-run не отображаются успешными root/page spans.
- Root ID записывается в локальный `run.json`, page ID трассы — в page JSON,
  LLM span ID — в `.response.json`. При выключенной трассировке значения `null`.
- CLI перед выходом вызывает flush; реальные ошибки LLM не маскируются успешной трассой.
  Сбой отправки telemetry даёт warning, локальные результаты сохраняются. Это best effort,
  не гарантия доставки при недоступном LangSmith или принудительном завершении процесса.
- Сбор Tavily, геокодирование и отсутствующие Gold-этапы пока не инструментированы.
  Terminal progress остаётся постраничным `N/total: status`, пригодным для лог-файла.

HTTP-клиент остаётся на `requests`. Вместо `wrap_openai` для другого типа клиента
использован официальный `RunTree` API с явной вложенностью и LLM usage metadata.
Не нужно заменять работающую Azure-маршрутизацию или добавлять LangChain.

## Содержимое трасс

По умолчанию inputs/outputs содержат количества, статусы и usage. Полные prompts,
тексты новостей, цитаты и ответы не отправляются. Чтобы разбирать ошибки извлечения
непосредственно в LangSmith, явно задайте `LANGSMITH_LOG_CONTENT=true`: это отправит
сообщения LLM и ответ. Параметры SDK `LANGSMITH_HIDE_INPUTS/OUTPUTS` также доступны.

API keys, Authorization headers, `.env` и адрес Azure endpoint не включаются в
payload трасс. Ошибки логируются по типу исключения без произвольного exception text.
Локальные Silver JSON и Bronze сохраняются независимо от content logging.

## Стоимость

Токены берутся из реального usage, не оцениваются по длине текста. LangSmith может
применить свой каталог цен по фактическому model ID. Он не гарантирует совпадения
с вашим Azure SKU/регионом/контрактом; Azure billing — источник фактических списаний.

Для явного расчёта можно указать `LANGSMITH_MODEL_PRICES_FILE` — локальный JSON,
где ключом является **model ID из ответа**, а значением объект с вашими реальными
USD-ставками за миллион токенов:

- `input_per_million`;
- `output_per_million`;
- необязательный `cached_input_per_million` (иначе обычная input-ставка).

Числа должны быть конечными и неотрицательными. При отсутствии/ошибке цены отправляются
токены без custom cost и warning при указанном невалидном файле. Cached tokens
вычитаются из обычных input tokens, чтобы избежать двойного счёта. Вычисленные
`input_cost/output_cost/total_cost` передаются в usage metadata.
Тарифы Nebius из исходного документа не копируются; цены организации LangSmith
через REST API автоматически не меняются.

## Проверка и dashboard

```bash
uv run --extra observability python -m unittest discover -s tests -p 'test_news_feed_*.py'
```

Тесты используют заглушки SDK/LLM, без внешних запросов: disabled/no import,
конфигурация, parent/child, metadata-only, usage/cached cost, исключения, сохранение
локального Silver. В LangSmith открыть проект `crime-news-cdmx`, отфильтровать по
`metadata.bronze_run_id` или `metadata.silver_run_id`, раскрыть page/LLM/validation spans.
Для реальной проверки доставки нужен запуск с вашими LangSmith credentials;
при реализации такой запуск не выполнялся.

Официальные контракты: [instrumentation](https://docs.langchain.com/langsmith/annotate-code),
[LLM usage](https://docs.langchain.com/langsmith/log-llm-trace),
[masking](https://docs.langchain.com/langsmith/mask-inputs-outputs).

## Детализация Silver (25 November 2026)

Root outputs/metadata: outcome_counts, rejection_counts, n_response_reused,
failure_kind (none/validation_only/technical). Validation-only partial возвращает
exit_code=1, но не красную инфраструктурную ошибку root. Page/span содержит
безопасные provider_code/http_status и reason counters. LLMError сохраняет только
код/HTTP-статус, без сообщения провайдера или текста статьи. Tavily Extract имеет
отдельный span с cache_hit/status; failed extract без доступа/квоты останавливает запуск.
Локальный `events.jsonl` — журнал страниц без исходного текста. При reuse LLM нового
llm-span/usage не создаётся; оригинальный ответ сохраняется с reused_from, а
manifest.new_llm_usage учитывает только реально новые вызовы. Формат полной статьи,
цитаты и произвольные provider messages по умолчанию в LangSmith не передаются.

### Comparison labels

Silver CLI accepts --comparison-id and --model-variant. They are metadata and tags
on the root and nested spans, including failures during enrichment before Silver
run creation. Local immutable outputs carry the same labels; cached responses keep
reused_from provenance. Label context resets between runs, so labels cannot leak
into the next unlabeled execution. No retroactive modification of historical traces.
Use one comparison_id and distinct variants; compare_models supports --comparison-id
with --left-variant / --right-variant to select only these runs.
