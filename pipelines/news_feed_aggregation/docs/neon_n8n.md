# Neon PostgreSQL для новостного пайплайна

Текущая реализация: локальные стадии + импорт finalized-снимков в PostgreSQL.
Это не переключение collector/LLM на прямую запись в БД. n8n workflows ещё не созданы.
Gold — геокодированные упоминания, без сигналов риска и автоматического merge событий.

## Подключение

1. В [Neon Console](https://console.neon.tech/) создайте проект и базу `news_feed`.
   Выберите регион рядом с будущим n8n. Не используйте БД метаданных самого n8n для данных пайплайна.
2. В Connect скопируйте прямое подключение для миграций и импорта.
3. Добавьте в корневой `.env` (не коммитить):

```dotenv
NEWS_DATABASE_URL=postgresql://ROLE:PASSWORD@HOST/news_feed?sslmode=require
```

```bash
uv sync --extra postgres --extra observability
uv run --extra postgres -m pipelines.news_feed_aggregation.postgres init
uv run --extra postgres -m pipelines.news_feed_aggregation.postgres check
uv run --extra postgres -m pipelines.news_feed_aggregation.postgres import-local --city mexico_city
uv run --extra postgres -m pipelines.news_feed_aggregation.postgres import-local --city belgrade
```

`import-local` переносит выбранные после дедупликации finalized-запуски города в порядке
Bronze → Silver → Gold. Каждый снимок записывается одной транзакцией. Повторный импорт
того же SHA256 пропускается, изменённый снимок с прежним ID отвергается.
FK lineage требует наличие источника. Gold source_row_index проверяется по Silver.
Перед импортом учитывайте условия хранения ответов Google; БД не меняет их.
Удаления/TTL для Google-контента пока нет. Не загружайте такие данные в бессрочный архив.

## Экспорт из Neon для локального геокодирования

```bash
uv run --extra postgres -m pipelines.news_feed_aggregation.export_neon --city mexico_city
```

Экспорт читает `NEWS_DATABASE_URL` из `.env` и не меняет БД. Он сохраняет все
завершённые Bronze-запуски выбранного города в отдельный каталог под
`data/news_feed_aggregation/neon_exports/`. Исходные артефакты проверяются по SHA-256;
если n8n не сохранил `results.jsonl`, файл восстанавливается из `bronze.publications`.
Итоговый Bronze batch manifest фиксирует файлы и их контрольные суммы.

Выполните напечатанную команду `llm --bronze-batch-manifest ...`: перед обращением
к LLM она запрашивает Tavily Extract только для статей с поисковым сниппетом без
`raw_content`. Для этого требуется `TAVILY_API_KEY`. Затем
передайте полученный **Silver batch manifest** в геокодер:

```bash
uv run --extra observability -m pipelines.news_feed_aggregation.geocode_batch \
  --city mexico_city --provider geoapify --silver-batch-manifest /path/to/silver/manifest.json
```

Геокодер запускается локально, но делает запросы к Geoapify. Bronze-публикации
нельзя передать ему напрямую: он принимает проверенные упоминания событий из Silver.

## Таблицы

| Таблица | Содержимое |
|---|---|
| `news_ref.city_config` | Профили двух городов |
| `news_ops.runs` | Город, слой, версия запуска, manifest, config, hash |
| `news_ops.lineage` | Связь Silver→Bronze и Gold→Silver в одном городе |
| `bronze.artifacts` | Исходные файлы без изменения байтов |
| `bronze.publications` | Публикации: published_at, ingested_at, source_url/domain/name |
| `news_ops.artifacts` | Артефакты Silver/Gold: ответы, промпты, отказы |
| `silver.mentions` | Принятые упоминания и полный JSON |
| `gold.places` | Геокодированные упоминания, включая ошибки |
| `news_ops.latest_runs`, `gold.latest_places` | Последние finalized-снимки, включая partial |

Для запросов к API не нужно выполнять SQL на каждый артефакт: импорт является backfill.

### Даты и источник публикации

Миграция `sql/002_bronze_publications.sql` добавляет отдельную таблицу публикаций.
`published_at` — время публикации из Tavily; если даты/часового пояса нет, NULL,
исходная строка сохраняется в `published_at_raw`. `ingested_at` — когда пайплайн
получил ответ, `imported_at` — когда запись добавлена в PostgreSQL.
Для прежних снимков ingestion берётся из времени успешного HTTP-ответа или,
если его нет, завершения запуска; `ingested_at_basis` явно отмечает источник даты.
`source_url` — ссылка, `source_domain` — hostname в нижнем регистре без www,
`source_name` — только явно переданное название источника, иначе NULL.
PK сохраняет каждое вхождение статьи в поисковую выдачу, включая повторения URL.

Применение к существующей базе и заполнение из старых снимков:

```bash
uv run --extra postgres -m pipelines.news_feed_aggregation.postgres init
uv run --extra postgres -m pipelines.news_feed_aggregation.postgres import-local --city mexico_city
uv run --extra postgres -m pipelines.news_feed_aggregation.postgres import-local --city belgrade
```

Повторный импорт дополняет `bronze.publications`, не перезаписывая raw-снимки.
Повторите GRANT для n8n, если роль была настроена до появления новой таблицы.
PostGIS не требуется для первого шага — bbox/геометрии остаются в JSON. Пространственные
индексы и таблица gazetteer — следующий этап; не смешивайте эту схему с черновой схемой PoC.

## n8n

Создайте отдельного пользователя БД и Postgres credential с SSL, порт 5432,
проверкой сертификата (Ignore SSL Issues выключено). Для параллельных workflow
можно использовать Neon pooled endpoint с `-pooler` в hostname. Пароль хранится
в n8n credentials, не в экспортированном JSON. Пример прав для заранее созданной роли:

```sql
grant usage on schema news_ref,news_ops,bronze,silver,gold to news_pipeline;
grant select on all tables in schema news_ref,news_ops,bronze,silver,gold to news_pipeline;
grant insert on all tables in schema news_ops,bronze,silver,gold to news_pipeline;
```

В Postgres node выбирайте Execute Query и Query Parameters:

```sql
select config from news_ref.city_config where city = $1;
```

Передавайте city параметром (`mexico_city`/`belgrade`), не SQL-конкатенацией.
Для актуального Gold:

```sql
select payload from gold.latest_places where city = $1;
```

Очередь реализации n8n: импорт существующих снимков → запуск Python-стадий на worker
с единым `--city` → transactional publication → retries и городской lock/cooldown в БД.
Недельный cooldown сейчас локальный: не запускайте collector на нескольких worker,
пока не появится распределённая блокировка. Отрицательные результаты LLM тоже сохраняйте:
отсутствие mentions не должно означать необходимость повторного платного запроса.

Источники: [Neon connections](https://neon.com/docs/connect/connect-from-any-app),
[Neon pooling](https://neon.com/docs/connect/connection-pooling),
[n8n Postgres](https://docs.n8n.io/integrations/builtin/app-nodes/n8n-nodes-base.postgres/).

## Дедупликация импорта Bronze

```bash
uv run --extra postgres -m pipelines.news_feed_aggregation.postgres import-local --city mexico_city --dry-run
```

Сравниваются параметры run.json без run_id, started_at, reference_utc и дублирующего
collection_fingerprint. Для legacy time_range=week сравниваются календарные границы
в часовом поясе города, без времени суток. Порядок query_ids не влияет.
Различающиеся периоды, hash конфигурации, max-results, timeout/attempts остаются отдельными.
Из каждой группы выбирается последний finalized-запуск по started_at из run.json;
он может быть partial. Папки без manifest не участвуют. Silver/Gold от исключённых
источников пропускаются, не перепривязываются к другой выгрузке.
Локальные данные и ранее импортированные в Neon записи не удаляются.

## Сбор и извлечение перед импортом

```bash
# Недельный Bronze backfill, готовые периоды пропускаются.
uv run -m pipelines.news_feed_aggregation.backfill --city mexico_city

# Все complete Bronze → отдельные Silver; готовые complete Silver пропускаются.
uv run --extra observability -m pipelines.news_feed_aggregation.llm --city mexico_city --all-bronze

# План дедупликации и перенос в Neon.
uv run --extra postgres -m pipelines.news_feed_aggregation.postgres import-local --city mexico_city --dry-run
uv run --extra postgres -m pipelines.news_feed_aggregation.postgres import-local --city mexico_city
```

Запускайте этапы отдельно, проверяя partial-результаты. LLM batch может вернуть код 1
из-за отклонённых упоминаний, даже обработав все недели. Ошибка провайдера останавливает
пакет с сохранением partial. Повторный запуск пропустит только complete Silver;
успешные страницы partial переиспользуются, неудачные вызываются повторно и оплачиваются. Не применяйте `--force`
при обычном продолжении — он повторно обработает и завершённые Silver.

Выбор Bronze для LLM и для импорта различается: LLM выбирает последний complete,
импорт — последний finalized, включая partial. Если импорт выбрал более поздний partial
вместо complete, Silver/Gold от исключённого complete пропускаются из-за lineage.
Никакие ссылки на источники автоматически не перепривязываются. Между неделями
дедупликации статей нет. Полная таблица правил — в [README](README.md#дедупликация-и-повторный-запуск).

## История канонических категорий (events_v2)

Миграция 003_event_taxonomy.sql объединяет protest с mass_event через canonical
read views и функцию news_ref.canonical_event_type; исторические данные не обновляются.
Читать старые Silver следует из silver.canonical_mentions, Gold — из
gold.canonical_places или gold.latest_places. Новый импорт нормализует тип и payload.
Справочник news_ref.event_types содержит 9 канонических значений без protest.
Повторный init применяет миграцию; затем выдайте SELECT на новые views роли n8n.

## Текущая таксономия events_v3

`mass_event` объединяет прежние `protest`, `riot`, `strike`, `blockade` и массовые
мероприятия. Другие типы: `shooting`, `attack_on_driver`, `organised_crime`, `looting`,
`arrest`. Миграция 005 обновляет `news_ref.canonical_event_type` и справочник типов;
`silver.canonical_mentions`, `gold.canonical_places`, `gold.latest_places` используют
новое отображение без перезаписи исторических payload. Число строк не меняется:
старые повторные упоминания одного события миграция не объединяет.

## Неполные даты в Silver

Миграция 006: `silver.daily_eligible_mentions` содержит только записи с полным
`event_date`; `silver.partial_date_mentions` — записи с NULL event_date и известным
месяцем. `event_year`, `event_month`, `event_day`, `date_precision` хранятся в payload
Silver/Gold. Типы точности: day, month_day (год неизвестен), month (день неизвестен),
month_only (только месяц). Дневные агрегаты не должны подставлять отсутствующие части.


## Расширение таксономии events_v4

Новые активные типы: shooting, robbery, homicide, rape, organised_crime, looting,
mass_event, arrest. SQL 007 добавляет справочные записи и is_active; исторический
attack_on_driver остаётся без переименования и получает is_active=false.
Новая классификация требует промпта v20, а новые поисковые группы — обновлённой
конфигурации Tavily (9 запросов). Экспорт n8n обновлён локально, облачный workflow
нужно обновить отдельно. Миграции применяются командой postgres init; наличие файла
в репозитории не означает применения к Neon.
