# CDMX: локальная выгрузка Tavily News

Первый шаг [PoC](external_data_pipeline_poc_cdmx.md): однократный поиск новостей
за последнюю неделю по 14 группам испанских запросов из `queries_mexico_city.json`.
Мехико (Мексика) — город по умолчанию.
Локальный конвейер: Bronze (Tavily) → Silver (LLM и валидация) → Gold (Geoapify по умолчанию; Google через `--provider google`).
Для облачного хранения предусмотрен Neon PostgreSQL, для ежедневного Bronze — n8n.
Локальные команды работают с файловыми snapshots; импорт в Neon выполняется отдельно.
FGJ не является источником этого новостного конвейера.

## Категории преступлений (events_v6)

Промпт `city_mentions_v28`, валидатор `city_validation_v27` и structured schema
поддерживают shooting, assault, robbery, homicide, rape, organised_crime, looting,
mass_event и arrest. В CDMX добавлены отдельные запросы на грабежи пешеходов и
пассажиров, автомобилистов и бизнеса, а также на вымогательство (`extortion`) и
похищение людей (`kidnapping`). Поисковые запросы Белграда не изменились. Широкий assault
ищет физические нападения, избиения, обычные драки и насильственные хищения у любых
потерпевших. Хищение и статус водителя не требуются. Словесные споры и спортивные
поединки исключаются. Более конкретный тип имеет приоритет для того же события.

В `cities.json` для CDMX задано `silver_excluded_event_types: ["mass_event"]`.
Bronze по-прежнему собирает новости по всем запросам. Silver исключает упоминания
этого типа из `mentions.jsonl`, но сохраняет другие типы из той же статьи.
Счётчик `excluded_event_type_counts` записывается в манифесты Silver; исходные
ответы модели и уже собранные батчи не меняются.

Для CDMX подтверждённое событие с подтверждённым местом передаётся в Gold даже
без даты. Silver сохраняет известные компоненты, а если не известен даже месяц —
`event_date: null` и `date_precision: "unknown"`. Такие записи не следует считать
событиями за период публикации. Заведомо старые события по-прежнему исключаются.
Явное «в прошлом месяце» (`el mes pasado`) относится к предыдущему календарному
месяцу относительно даты публикации в часовом поясе Мехико. Например, для статьи
от 12 января 2026 года это декабрь 2025 года, без выдуманного дня. Место (как
минимум названный район) и фраза о времени должны относиться к одному событию.

Если вход не содержит текста статьи (например, загрузилась общая лента ESPN),
Silver записывает `invalid_page`, сохраняет причину в `source_quality_reason`
и не вызывает модель. `insufficient_evidence` означает, что модель обработала
страницу, но не смогла подтвердить событие и его место.
Причина ответа `insufficient_evidence` сохраняется в `insufficient_evidence_reason`,
а `insufficient_evidence_reason_counts` в манифестах Silver показывает разбивку.
Если в старом или неполном ответе причины нет, она учитывается как `unspecified`.

**Пример `ambiguous_event_link`:** «Мужчина ограбил магазин в Мехико. Через два
дня полиция задержала подозреваемого на улице Росарио».

- **Ограбление (`robbery`):** улица Росарио — место задержания, а не магазина.
  Без собственного места ограбления (например, квартала или района магазина)
  это упоминание не передаётся на геокодирование.
- **Задержание (`arrest`):** улицу Росарио можно геокодировать как место
  отдельного события. Если оно извлечено, статья в целом получает `extracted`,
  а не `insufficient_evidence`.

Robbery требует хищения с насилием или угрозами; homicide — сообщаемого умышленного
убийства, rape — сообщаемого изнасилования. Попытки не равны завершённым событиям.
Цитата должна поддерживать тип. Задержание подозреваемого не устанавливает дату
самого преступления. Лексические проверки не заменяют семантическую оценку.

Исторический attack_on_driver сохраняется без автоматического переименования:
хищение в нём могло отсутствовать. На карте он обозначен legacy D.
Миграции `sql/007_expanded_crime_taxonomy.sql` и `sql/008_general_assault.sql`
обновляют справочник Neon; автоматически к облачной базе не применяются.
Локальный credential-free экспорт n8n пересобран; опубликованный workflow
не обновляется редактированием локального JSON.

Для нового недельного сбора и извлечения (реальные запросы Tavily/LLM):

```bash
uv run -m pipelines.news_feed_aggregation.collect --city mexico_city --depth 7
uv run --extra observability -m pipelines.news_feed_aggregation.llm --city mexico_city
```

В конце LLM напечатает готовую команду Gold. После смены промпта `--revalidate-only`
не добавит новую классификацию; нужна новая генерация LLM. Для истории новый поиск
потребует backfill с новой конфигурацией; старые результаты могли не содержать
новости новых категорий. Новый config hash не заменяет старые Bronze каталоги;
при объединении разных конфигураций одного периода учитывайте пересечение публикаций.
API-сбор и LLM не запускаются автоматически при изменении кода.

Для локального сбора через Brave News Search добавьте `BRAVE_API_KEY` в
корневой `.env` и передайте `--provider brave`. Тот же аргумент доступен
в `backfill`. По умолчанию оба модуля используют Tavily.

```bash
uv run -m pipelines.news_feed_aggregation.collect --city mexico_city --provider brave --depth 1
```

Brave сохраняет результаты в том же формате Bronze и ведёт отдельный учёт
собранных периодов. Окно `--depth/--date` передаётся как фильтр свежести
Brave. Поле `page_age` может отражать дату изменения страницы, поэтому
оно сохраняется в исходных данных, а `published_date` остаётся пустым.
Для обогащения сниппетов полным текстом применяется Tavily Extract.

## Свежесть событий (prompt / validation v22)

При извлечении и валидации исключаются события старше 12 календарных месяцев
от даты исходного сбора Bronze (`collection_reference_date`). Дата публикации
используется как запасная опора; свежая статья не делает старый эпизод свежим.
Опора закреплена в Bronze: повторная обработка исторического пакета воспроизводима.

Год + месяц достаточны: `event_date=null`, `event_day=null`,
`date_precision=month`. День не выдумывается. Полностью устаревший месяц отклоняется;
граничный месяц, пересекающий порог, допускается с предупреждением
`recency_boundary_month_overlaps_cutoff`. Точная дата порога включается.
Без подтверждённого года свежесть не доказана:
`event_recency_unverifiable_without_year`. Старые события получают
`event_older_than_12_months`. Правила будущих запланированных событий сохранены.

После обновления нужен повторный Silver с тем же Bronze batch manifest;
новый prompt hash создаст новый результат. Bronze повторять не нужно.

## Когда Silver возвращает insufficient_evidence

`insufficient_evidence` — потенциально релевантное событие, для которого нельзя
сформировать проверяемое упоминание. Модель возвращает этот статус с пустым
`mentions`, если не хватает доказательства типа события, связанного с ним места,
подтверждающей цитаты или времени, достаточного для проверки свежести.

- Год + месяц достаточны; день и полная event_date не обязательны. Год нельзя
  выдумывать: без поддержанного года свежесть в пределах 12 месяцев не установлена.
- Района достаточно. Улица, номер дома и координаты для Silver не требуются.
  Но место должно относиться к событию, а не к редакции или постороннему эпизоду.
- Дата публикации/задержания сама по себе не датирует описанное преступление.
- Если на странице есть хотя бы одно подходящее упоминание, нужно вернуть
  extracted с этими mentions; нехватка сведений по другим эпизодам не должна
  обнулять весь ответ.

Такой же статус может выставить пайплайн **без вызова LLM**, когда source_quality
признаёт текст неполным: `llm_skipped=true`, сохраняются reason и
source_quality_reason. Пустой ответ extracted нормализуется в insufficient_evidence;
непустой insufficient_evidence проверяется по отдельным mentions.

Не путать с `not_relevant`: там содержание не подходит по критериям проекта,
здесь не хватает доказательств для подходящего события. Техническая ошибка,
content filter или полное отклонение предложенных mentions валидатором дают
`error`, а не автоматически insufficient_evidence. Причины отклонения сохраняются
в rejected_mentions. В Gold идут только принятые строки mentions.jsonl;
страница с пустым списком не создаёт запросов геокодинга.

## Лимит Tavily и итоговая таблица Silver

`collect` запрашивает до **20 результатов на каждый запрос** по умолчанию;
`--max-results` принимает 1–20. Девять запросов дают до 180 результатов за сбор
до дедупликации URL. Фактически Tavily может вернуть меньше.

После проверки LLM выводится таблица по исходным категориям поиска:
`pages`, `extracted`, `not confirmed`, `unresolved`. Страница считается один раз
в каждой категории на Bronze run. `extracted` означает наличие принятого целевого
типа; для широкого assault подходят также robbery, shooting, homicide и rape.
`not confirmed` — нет принятого целевого типа после проверки; это не доказанное
отсутствие события. Ошибки провайдера, фильтры, отклонённые mentions и проблемы
текста выделены в `unresolved`, если принятого целевого события нет.
Protest_blockade и transport_strike соответствуют mass_event; riot_looting —
mass_event или looting. Категория без результатов имеет нулевую строку.

`category_summary.json` сохраняется рядом с Silver batch manifest, сводка включена
также в manifest. При `--all-bronze` одна таблица объединяет выбранные runs,
включая переиспользованные. Одна публикация может учитываться в нескольких
запросах и неделях: это не число уникальных происшествий.

## Архитектура системы по слоям

```mermaid
flowchart TD
    CFG["Конфигурация города: cities.json, queries, prompt"]
    CLI["CLI collect / weekly backfill"]
    N8N["n8n: ежедневный Bronze, 10:00 Europe/Belgrade"]
    T["Tavily Search: период + поисковые категории"]
    B["Bronze: run.json, manifest.json, results.jsonl, исходные ответы"]
    NP["Neon Bronze: news_ops.runs + bronze.publications + artifacts"]
    SEL["Выбор complete Bronze и дедупликация одинаковых запусков"]
    TEXT["Подготовка текста и проверка качества; Tavily Extract при обогащении"]
    LLM["Azure OpenAI: structured JSON, типы событий и geo_entity"]
    VAL["Локальная валидация: цитаты, типы, даты, места, релевантность"]
    S["Silver: принятые mentions.jsonl; результаты страниц и причины отклонений"]
    SB["Silver batch manifest: закреплённые runs, hashes, category_summary"]
    GEO["Геокодинг Google / Geoapify: поиск кандидатов и проверки соответствия"]
    G["Gold: places.jsonl, кандидаты, координаты, precision и статусы"]
    GB["Gold batch manifest: объединение выбранных Gold runs"]
    MAP["Рендер карты: только geocoded, группировка локаций и маркеры типов"]
    BASE["Подложка: Geofabrik OSM PBF / Mapbox / Overpass"]
    OUT["PNG + SVG + HTML preview + summary.json; либо интерактивная HTML-карта"]
    DB["Neon: silver.mentions, gold.places, lineage и артефакты"]
    OBS["Локальные логи / JSONL; LangSmith при включённой трассировке"]
    CFG --> CLI
    CFG --> N8N
    CFG --> LLM
    CLI --> T
    N8N --> T
    T --> B
    N8N --> NP
    B -->|"import-local"| NP
    B --> BB["Bronze batch manifest: exact runs + SHA-256"]
    BB --> SEL
    NP -->|"--latest-postgres: чтение снимка из БД"| SEL
    SEL --> TEXT --> LLM --> VAL --> S --> SB --> GEO --> G --> GB --> MAP --> OUT
    BASE --> MAP
    S -->|"import-local"| DB
    G -->|"import-local"| DB
    LLM -.-> OBS
    GEO -.-> OBS
```

| Слой | Единица хранения и назначение |
|---|---|
| Конфигурация | Город, язык, часовой пояс, центр/охват карты, поисковые запросы и промпт. Мехико по умолчанию, также Белград. |
| Bronze | Неизменяемый снимок выдачи за период: `bronze/<city>/<run_id>/`. Дедупликация одинаковых запусков учитывает конфигурацию; изменение запросов создаёт новый сбор. |
| Silver | Проверенные упоминания событий и структурированные геосущности. Исходные ответы и отклонения сохраняются для аудита. Это ещё не координаты. |
| Gold | Геокодированные упоминания, provenance и статусы `geocoded`, `needs_review`, `ambiguous`, `not_found`, `error`. Координата улицы/района может быть представительной точкой. |
| Batch manifests | `silver_batches/<city>/<batch_id>/manifest.json` и `gold_batches/...`: точные ссылки на набор runs и контрольные суммы для следующего шага. Данные не сливаются физически в один run. |
| Карты | `maps/<city>/<output>/`: представление закреплённого Gold-пакета; рендер не вызывает LLM или геокодинг. Подложка хранится отдельно в кэше. |
| Neon | `news_ops.runs` — реестр запусков, `bronze.publications` — публикации с run_id, датой публикации, датой загрузки и сайтом; `silver.mentions`, `gold.places`, lineage и artifacts. Полная схема и миграции — [neon_n8n.md](neon_n8n.md), `sql/`. |
| Наблюдаемость | Логи и manifest локально; LangSmith опционально. Метки comparison_id/model_variant помогают сравнить модели; трассы не заменяют snapshots. |

CLI сам по себе не публикует каждый результат в Neon. Для синхронизации используется
`uv run -m pipelines.news_feed_aggregation.postgres import-local --city mexico_city`.
Облачный n8n workflow и локальный JSON-экспорт — отдельные версии: изменение queries
в репозитории требует обновить опубликованный workflow. Полный ежедневный облачный
Silver → Gold → map не следует считать настроенным только по наличию Bronze workflow.

## От исторического Bronze до карты всего пакета

Все команды выполнять из корня репозитория. Сбор уже запущен — дождитесь
`BACKFILL DONE` перед Silver. Следующие шаги используют API LLM и геокодинга.

```bash
# 1. При необходимости: 12 недель с новой конфигурацией поиска.
uv run -m pipelines.news_feed_aggregation.backfill \
  --city mexico_city --since 2026-09-01 --end-date 2026-11-24

# 2. Использовать готовую команду Silver из вывода backfill.
uv run --extra observability -m pipelines.news_feed_aggregation.llm \
  --city mexico_city --bronze-batch-manifest "PATH_TO_NEW_BRONZE_BATCH_MANIFEST"
```

Backfill теперь сохраняет `bronze_batches/<city>/<batch_id>/manifest.json`
с точными путями и SHA-256 файлов всех выбранных недель, включая переиспользованные.
Последняя команда в выводе запускает Silver с `--bronze-batch-manifest`.
Перед обработкой проверяются все snapshots, город и контрольные суммы;
другие исторические конфигурации не включаются в этот набор.

Для уже завершённого backfill создать manifest **без запросов Tavily**:

```bash
uv run -m pipelines.news_feed_aggregation.backfill \
  --city mexico_city --since 2026-09-01 --end-date 2026-11-24 --manifest-only
```

Если хотя бы одной complete недели с текущей конфигурацией нет, `--manifest-only`
завершится ошибкой и не начнёт сбор. `--dry-run` не создаёт manifest.
Правая граница `--end-date` исключительная. Она может быть не позднее
сегодняшней даты по часовому поясу города. Проверка действует и в `--dry-run`.

`--all-bronze` выбирает доступные дедуплицированные complete runs, а не строго
12 последних каталогов. Разные конфигурации поиска одного периода могут остаться
отдельными входами. Проверяйте выбранные Bronze runs в новом Silver batch manifest;
не используйте число каталогов как доказательство отсутствия пересечений.

В конце Silver напечатает готовую команду с **новым** Silver batch manifest.
Выполните её; форма команды:

```bash
uv run --extra observability -m pipelines.news_feed_aggregation.geocode_batch \
  --city mexico_city --provider google \
  --silver-batch-manifest "PATH_TO_NEW_SILVER_BATCH_MANIFEST"
```

Дождитесь `GOLD BATCH DONE` и скопируйте напечатанный `Gold batch manifest`.
Для Мехико при наличии геокодированных записей `geocode_batch` также печатает
команду сборки интерактивной карты San Andreas с английскими описаниями.
Для новых цитат перед сборкой нужно добавить переводы (см. раздел об интерактивной карте).
Для принудительного повторного геокодинга добавьте `--force` (повторяет API-запросы).
Для Geoapify замените провайдера на `--provider geoapify`. Ключи описаны ниже.

Карта в стиле San Andreas с уже скачанным Geofabrik PBF:

```bash
uv run --with osmium==4.3.2 -m pipelines.news_feed_aggregation.webapp.render_news_static \
  --city mexico_city --style san-andreas --vector-provider geofabrik \
  --geofabrik-pbf data/news_feed_aggregation/basemaps/geofabrik/mexico/20261126T052238079708Z/mexico.osm.pbf \
  --batch-manifest "PATH_TO_NEW_GOLD_BATCH_MANIFEST" \
  --out data/news_feed_aggregation/maps/mexico_city/new_gold_san_andreas_v1
```

Если PBF отсутствует, сначала скачайте его командой
`uv run -m pipelines.news_feed_aggregation.webapp.geofabrik_basemap`, затем
передайте напечатанный путь к PBF в `--geofabrik-pbf`.
Текущий загрузчик Geofabrik предназначен для Мексики; для Белграда нельзя
использовать мексиканский PBF. Подложки Mapbox/Overpass выбираются отдельно ниже.

Результат: `map.png`, `map.svg`, `index.html`, `summary.json` в каталоге `--out`.
Откройте PNG или HTML preview в браузере. Повторный рендер требует нового `--out`
(например, `new_gold_san_andreas_v2`): у этого renderer нет `--force`.
Для карты без подложки и сетевых запросов:

```bash
uv run -m pipelines.news_feed_aggregation.webapp.render_news_static \
  --city mexico_city --offline \
  --batch-manifest "PATH_TO_NEW_GOLD_BATCH_MANIFEST" \
  --out data/news_feed_aggregation/maps/mexico_city/new_gold_offline_v1
```

На карту попадают только `geocoded`; остальные статусы видны в счётчиках.
Это не означает, что остальные события не произошли. Подложка OSM не повышает
точность исходных координат. Полые маркеры улиц/территорий и provider extents
не следует интерпретировать как точное место или подтверждённый полигон события.

## Последовательность команд: Мехико

Все команды выполнять из корня репозитория. В `.env` должны быть:

```dotenv
TAVILY_API_KEY=your-tavily-key
OPENAI_API_KEY=your-azure-key
OPENAI_API_BASE=https://your-resource.services.ai.azure.com/openai/v1
AZURE_OPENAI_LOW_RESORCE_DEPLOYMENT=gpt-4.1-mini
GOOGLE_MAPS_API_KEY=your-google-key
GEOAPIFY_TOKEN=your-geoapify-key
MAPBOX_API_TOKEN=your-mapbox-token
```

При необходимости включить LangSmith по [инструкции наблюдаемости](observability.md).
`--extra observability` устанавливает SDK, но не включает отправку трасс без
`LANGSMITH_TRACING=true`. Azure deployment должен существовать. Для `--provider google` включите Google Geocoding API, Places API (New)
и billing. Для провайдера по умолчанию Geoapify нужен GEOAPIFY_TOKEN.
MAPBOX_API_TOKEN нужен только для существующего Mapbox-экспорта карт.

```bash
# 0. Установить зависимости (включая опциональный LangSmith).
uv sync --extra observability

# 1. Bronze: последние 7 завершённых календарных дней; совпадающий период пропускается.
uv run --extra observability -m pipelines.news_feed_aggregation.collect

# 2. Silver: извлечь и проверить упоминания из последнего complete Bronze.
uv run --extra observability -m pipelines.news_feed_aggregation.llm

# 3. Gold (Geoapify): геокодировать принятые упоминания из последнего завершённого Silver.
uv run --extra observability -m pipelines.news_feed_aggregation.geocode

# 4. HTML-карта последнего Gold: красные полигоны охватов мест.
uv run -m pipelines.news_feed_aggregation.generate_map
```

Запускать этапы последовательно, проверяя вывод и `manifest.json` каждого запуска.
Silver может завершиться с `partial` и кодом `1`, например из-за content filter или
отклонённых упоминаний. Если принятые записи пригодны для продолжения, Gold можно
запустить отдельно: он прочитает принятые записи этого partial Silver и сохранит
статус источника. Команды намеренно не соединены через `&&`.

| Этап | Результат |
|---|---|
| Bronze | `data/news_feed_aggregation/bronze/mexico_city/<run_id>/` |
| Silver | `data/news_feed_aggregation/silver/mexico_city/<run_id>/mentions.jsonl` |
| Gold | `data/news_feed_aggregation/gold/mexico_city/<run_id>/places.jsonl` |

Проверка подключения и небольшая проба (реальные запросы к API):

```bash
uv run --extra observability -m pipelines.news_feed_aggregation.llm --test
uv run --extra observability -m pipelines.news_feed_aggregation.llm --limit 1
uv run --extra observability -m pipelines.news_feed_aggregation.geocode --limit 1
```

`--limit 1` создаёт отдельный завершённый или частичный запуск. Gold по умолчанию
выбирает самый новый Silver, включая такой пробный запуск; после пробы выполните
полный Silver перед полным Gold.

Повтор после правок промпта/валидации или геокодинга:

```bash
uv run --extra observability -m pipelines.news_feed_aggregation.llm --force
uv run --extra observability -m pipelines.news_feed_aggregation.geocode --force
```

`--force` создаёт новые каталоги, не перезаписывает историю и повторяет оплачиваемые
API-запросы. Повторная загрузка Tavily для перевалидации не нужна. У `collect` нет
`--force`: уже завершённый идентичный период пропускается.

## Запуск из корня проекта

### Подложка Geofabrik (локальный PBF, без Mapbox)

Geofabrik публикует выгрузку Мексики в OSM PBF. Для текущей карты скачан и проверен
снимок `data/news_feed_aggregation/basemaps/geofabrik/mexico/20261126T052238079708Z/`:
649675904 байт, MD5 `7140e40aaf94d08ebc0551a8880f3d9e`, SHA-256 в `source.json`.
Результат извлечения для охвата карты: 96339 дорожных геометрий, 10247 зелёных
территорий, 536 водных полигонов. Сборка исходного снимка записала 7 ошибок геометрии
площадных объектов; это не полный контроль полноты всей OSM-карты.
Код собирает multipolygons, сохраняет внутренние кольца и обрезает геометрию по
охвату. Географическая подложка не доказывает правильность геокодинга новостей.

```bash
# Скачать и проверить PBF; готовый pinned snapshot переиспользуется.
uv run -m pipelines.news_feed_aggregation.webapp.geofabrik_basemap

# Для первого чтения PBF нужна временная зависимость pyosmium.
uv run --with osmium==4.3.2 -m pipelines.news_feed_aggregation.webapp.render_news_static \
  --city mexico_city --style san-andreas --vector-provider geofabrik \
  --geofabrik-pbf data/news_feed_aggregation/basemaps/geofabrik/mexico/20261126T052238079708Z/mexico.osm.pbf \
  --batch-manifest "PATH_TO_GOLD_BATCH_MANIFEST" --out "NEW_OUTPUT_DIRECTORY"
```

Сначала скачивается весь PBF страны (~620 MiB); затем чтение идёт локально, без
Overpass/Mapbox. `source.json` хранит URL, HTTP metadata, размер, MD5/SHA-256 и время.
Первая обработка собирает геометрию двумя проходами; затем используется JSON-кэш
локального охвата в `maps/basemaps/`. Ключи Mapbox/Google для подложки не нужны.
Старые точки и legacy-категории не становятся новыми преступлениями от смены стиля.
Источник: [Geofabrik Mexico](https://download.geofabrik.de/north-america/mexico/index.html),
лицензия OSM ODbL; маркеры поверх подложки остаются из закреплённого Gold.

### Карта Mapbox

Статичный PNG/SVG в оформлении San Andreas или прежнем тёмном стиле webapp:

По умолчанию статичный рендер теперь использует палитру **San Andreas**: кремовая
земля, светлые дороги с тёмными контурами, зелёные парки и голубая вода.
Для прежней тёмной растровой подложки задайте `--style webapp`.

```bash
uv run -m pipelines.news_feed_aggregation.webapp.render_news_static \
  --city mexico_city --style san-andreas \
  --batch-manifest "PATH_TO_GOLD_BATCH_MANIFEST"
```

San Andreas рендерится локально из векторной геометрии Mapbox Streets (`--vector-provider mapbox`,
до 25 запросов тайлов; нужен MAPBOX_API_TOKEN). Альтернатива — `--vector-provider osm`
для публичного Overpass; доступность сервера не гарантирована. При недоступности OSM
не делается скрытый переход к платному источнику: провайдер выбирается явно/по умолчанию CLI.
Подложки сохраняются в `maps/basemaps/`, повторное оформление того же охвата использует кэш.
San Andreas export: `<batch_id>_san_andreas_static/`; `--out` выбирает новый каталог.
Геокодинг и Silver повторно не запускаются. Полезные спецификации:
[Mapbox Vector Tiles API](https://docs.mapbox.com/api/maps/vector-tiles/),
[MVT 2.1](https://github.com/mapbox/vector-tile-spec/tree/master/2.1).

| Категория | Буква | Форма / цвет |
|---|---|---|
| mass_event | M | Квадрат / охра |
| arrest | A | Круг / синий |
| shooting | S | Треугольник вверх / красный |
| organised_crime | O | Шестиугольник / фиолетовый |
| looting | L | Ромб / коричневый |
| assault | F | Восьмиугольник / оливковый |
| robbery | R | Пятиугольник / оранжевый |
| homicide | H | Звезда / бордовый |
| rape | V | Крест / розовый (Sexual violence) |
| attack_on_driver (история) | D | Треугольник вниз / зелёный, только старые данные |

Несколько категорий у одной локации сохраняются отдельными символами. Чтобы уменьшить
наложение, символы могут смещаться на экране; линия указывает исходную координату,
Gold не изменяется. Полый символ означает представительную точку улицы/территории.
В summary сохраняются категории, исходные anchor и экранные позиции маркеров.
Нулевая категория остаётся в легенде (например, L=0 среди geocoded данного пакета).

Прежний тёмный экспорт с растровой подложкой Mapbox:

```bash
uv run -m pipelines.news_feed_aggregation.webapp.render_news_static \
  --city mexico_city --style webapp --batch-manifest "PATH_TO_GOLD_BATCH_MANIFEST"
```

Тёмная палитра определена в `webapp/news_cartography.py`.
Результат: `maps/<city>/<batch_id>_webapp_static/map.png`, `map.svg`, `index.html`,
`summary.json`. Для тёмного стиля подложки выполняется один Mapbox Static Images запрос с
`MAPBOX_API_TOKEN`; координаты накладываются локально с Web Mercator проекцией.
Точки POI/адресов/перекрёстков закрашены; улицы/территории — пустые маркеры и
пунктирные provider extents, а не подтверждённые полигоны событий. Повторные карточки
группируются по provider_id + representative_point + precision, это не event deduplication.
Легенда на английском содержит счётчики всех статусов и категорий. `--offline`
создаёт координатный вид без дорожной подложки и API; `--out` задаёт новый каталог,
перезапись существующего запрещена. PNG/SVG открываются без токена и сети.

Весь закреплённый Gold-пакет (все его периоды, а не только последний Gold):

```bash
uv run -m pipelines.news_feed_aggregation.generate_map --city mexico_city \
  --batch-manifest "PATH_TO_GOLD_BATCH_MANIFEST"
```

Проверяются город, финальный статус, отсутствие повторных Gold, input fingerprints
и счётчики строк. В summary сохраняются путь и SHA-256 batch manifest. Отображаются
только geocoded; review/ambiguous/not_found остаются в skipped. Одинаковые источник,
дата и геометрия группируются для отображения, это не дедупликация событий.
HTML требует публичный Mapbox token при открытии; токен не записывается в HTML.
`--batch-manifest` не совмещается с `--run`. `--static` применяет существующие
ограничения размера URL Mapbox и может не подойти для большого числа геометрий.

Статичная PNG-карта (после генерации открывается без интернета и токена):

```bash
uv run -m pipelines.news_feed_aggregation.generate_map --static
```

Повторная генерация с новой легендой/стилем, сохраняя предыдущую карту:

```bash
uv run -m pipelines.news_feed_aggregation.generate_map --static --force
```

`--force` создаёт новый каталог с временной меткой, в том числе при заданном `--out`.
При `--static` повторяется платный запрос Mapbox. Границы подключаются автоматически:
сначала `boundaries/<city>/default.geojson`, для Мехико при его отсутствии —
сохранённый `iztapalapa_osm_v1.geojson` (корень: `data/news_feed_aggregation/`).
`--boundaries FILE` переопределяет выбор, `--no-boundaries` отключает границы.
Если локального снимка нет, выводится предупреждение; сетевой загрузки автоматически нет.

Команда читает `MAPBOX_API_TOKEN` из `.env`, вызывает платный Mapbox Static Images API
и сохраняет `map.png` вместе с HTML/GeoJSON/сводкой в отдельный каталог
`data/news_feed_aggregation/maps/mexico_city/<gold_run_id>_static/`.
Красные полигоны — bbox, как в HTML. При отсутствии геометрии сохраняется только
подложка города, а `summary.json` показывает причины пропусков.
Токен в файлы не записывается; Mapbox получает геометрию без текста новостей.
Атрибуция Mapbox сохраняется на изображении. Размер по умолчанию 1280×900;
`--width`/`--height` — от 1 до 1280. При превышении лимита URL 8192 символа
экспорт останавливается без скрытого удаления полигонов — используйте HTML.
Повторный экспорт требует нового `--out`.
Документация: [Mapbox Static Images API](https://docs.mapbox.com/api/maps/static-images/).

`generate_map` сохраняет `index.html`, `locations.geojson` и `summary.json` в
`data/news_feed_aggregation/maps/mexico_city/<gold_run_id>/`. Откройте HTML в браузере
и введите публичный Mapbox-токен (`pk.…`); токен не сохраняется в файлы.
Подложка требует доступа к интернету и обращается к Mapbox. Генератор API не вызывает.

Красной заливкой отображаются **bbox выбранных geocoded-кандидатов**, а не точные
границы районов или зоны риска. Клик показывает место, тип события, дату и ссылку
на статью. Неоднозначные записи, ошибки и места без bbox пропускаются с подсчётом
в сводке. При отсутствии подходящей геометрии карта остаётся пустой.

```bash
# Конкретный Gold; новый каталог нужен при повторной генерации.
uv run -m pipelines.news_feed_aggregation.generate_map \
  --run data/news_feed_aggregation/gold/mexico_city/<run_id> \
  --out data/news_feed_aggregation/maps/custom_run
```

Реализация использует [GeoJSON source и fill layer Mapbox GL JS](https://docs.mapbox.com/mapbox-gl-js/guides/styles/work-with-layers/).

Конфигурация Белграда (Сербия) — `queries_belgrade_serbia.json`, запросы на сербской
латинице и кириллице. Для сбора:

```bash
uv run -m pipelines.news_feed_aggregation.collect \
  --config pipelines/news_feed_aggregation/queries_belgrade_serbia.json
```

Результат автоматически пишется в `data/news_feed_aggregation/bronze/belgrade`;
проверка повторной выгрузки выполняется отдельно для каждого города и периода. `--out` переопределяет
каталог. Для Мехико включён языковой фильтр `es`, для Белграда язык не ограничивается
на уровне API (`language: null`), чтобы не применять испанский фильтр к сербским запросам.
Для всех последующих этапов также указывайте `--city belgrade`; см. раздел «Несколько городов».

Передать ключ через переменную окружения `TAVILY_API_KEY` (например, из менеджера
секретов) либо добавить в `.env` в корне репозитория:

```dotenv
TAVILY_API_KEY=your-key
```

Ключ не указывать аргументом CLI и не коммитить. `.env` загружается автоматически;
уже экспортированная переменная имеет приоритет. Другой файл можно задать через
`--env-file /path/to/file`. Пустой или отсутствующий ключ приводит к понятной ошибке
до создания run-каталога и до сетевых запросов.

```bash
uv run -m pipelines.news_feed_aggregation.collect
```

Период задаётся `--depth DAYS --date YYYY-MM-DD`. Дата — исключительная
правая граница: `--depth 7 --date 2026-05-26` запрашивает публикации с
19 мая до начала 26 мая, то есть 19–25 мая. По умолчанию depth=7,
а date — сегодняшняя дата в часовом поясе города; сегодняшний неполный день не включён.
В Tavily передаются `start_date`/`end_date` вместо `time_range=week`.
Это запрашиваемые границы публикаций, не гарантия полноты выдачи и не даты событий.

```bash
uv run -m pipelines.news_feed_aggregation.collect --city belgrade --depth 7 --date 2026-05-26
```

Глобальный недельный cooldown заменён проверкой уже завершённой выгрузки
того же периода, города, конфигурации запросов, query-id и max-results.
Совпадающий complete пропускается без API; другой период разрешён сразу,
partial можно повторить. Старые снимки без fingerprint не блокируют новую выгрузку.
Локальный `.collect.lock` по-прежнему предотвращает параллельный сбор в один каталог.

Одна группа, меньше результатов и без повторных платных попыток:

```bash
uv run -m pipelines.news_feed_aggregation.collect \
  --query-id shooting --max-results 10 --attempts 1
```

Параметры: `--config FILE`, `--out DIR`, повторяемый `--query-id`, `--max-results 1..20`,
`--attempts 1..3`, `--timeout SECONDS`, `--depth DAYS`, `--date YYYY-MM-DD`. По умолчанию поиск `basic`, `topic=news`,
`--depth 7` с явными границами дат, испанский язык, фильтрация по дате публикации и запрос raw text.
Домены не ограничены, чтобы первый сбор не терял локальные публикации.
Поисковые выражения — запросы к поисковой системе, не гарантированный SQL/Boolean фильтр.

## Подключение LLM

Наблюдаемость: [LangSmith — установка, трассы, токены и стоимость](observability.md).
Включается отдельно через `LANGSMITH_TRACING=true`; по умолчанию отключена.

Клиент `llm.py` использует `OPENAI_API_KEY` и `OPENAI_API_BASE` из корневого `.env`
(экспортированное окружение имеет приоритет). Endpoint должен поддерживать
OpenAI-compatible `POST /chat/completions`. База без пути дополняется `/v1`;
путь явно заданной базы сохраняется. Ключи и URL endpoint в вывод не попадают.
Новостные LLM-пайплайны используют отдельную переменную дешёвого deployment:

```dotenv
AZURE_OPENAI_LOW_RESORCE_DEPLOYMENT=gpt-4.1-mini
```

Написание `RESORCE` сохранено как имя настройки. При её отсутствии остаётся
совместимость с `AZURE_OPENAI_DEPLOYMENT`, `OPENAI_MODEL` и fallback `openai/gpt-6.2-sol`.

Для Azure v1 база имеет вид `https://<resource>.services.ai.azure.com/openai/v1`
или `https://<resource>.openai.azure.com/openai/v1`. Поле `model` — это **deployment name**.
Его можно задать через `AZURE_OPENAI_DEPLOYMENT` в `.env` или `--deployment`;
Приоритет: CLI `--deployment` → CLI `--model` → `AZURE_OPENAI_LOW_RESORCE_DEPLOYMENT`
→ `AZURE_OPENAI_DEPLOYMENT` → `OPENAI_MODEL` → fallback.
Если deployment явно не задан, на Azure из model удаляется префикс `openai/`.
Если deployment назван иначе, нужно указать его реальное имя, а не имя модели из каталога.
На v1 не добавляется `api-version` и не используется legacy deployment URL.

```bash
uv run -m pipelines.news_feed_aggregation.llm --test --deployment gpt-6.2-sol
```

```bash
uv run -m pipelines.news_feed_aggregation.llm --list-models
uv run -m pipelines.news_feed_aggregation.llm --test --model openai/gpt-6.2-sol
```

Вторая команда выполняет реальный короткий запрос «ответь OK», выводит модель,
ответ и usage. Автоматического retry генерации нет.

### Дедупликация и повторный запуск

| Этап | Что считается повтором | Поведение |
|---|---|---|
| Сбор Bronze / backfill | Одинаковые город, start/end date, hash конфигурации, query-id и max-results | Совпадающий complete пропускается до API; partial можно повторить |
| Выбор Bronze для `llm --all-bronze` | Одинаковые параметры run.json без автоматически созданных ID/времени | Выбирается последний **complete** по started_at; partial исключается |
| Обработка Silver | Одинаковые pinned Bronze path и хэши, город, модель, версия и hash промпта, версия валидации, limit и число страниц | Совпадающий complete Silver пропускается без LLM; для partial переиспользуются успешные страницы и повторяются неудачные |
| Импорт Bronze в Neon | Одинаковые параметры run.json без автоматически созданных ID/времени | Выбирается последний finalized по started_at, **включая partial** |
| Повторный импорт того же run_id | Тот же SHA256 снимка | Пропуск; изменение содержимого под прежним ID — ошибка |

При сравнении параметров run.json порядок query_ids не влияет. Для прежних
`time_range=week` используются календарные границы в часовом поясе города.
Разные лимиты, конфигурации, timeout/attempts сохраняются отдельными запусками.
`--force` у LLM отключает только пропуск готовых Silver; выбор одного complete
Bronze из дубликатов в `--all-bronze` сохраняется. История не перезаписывается.

**Границы дедупликации:** внутри Bronze одинаковые URL отправляются LLM один раз.
Между разными неделями или Bronze-запусками URL повторно оплачиваются; общего кэша
по статье и объединения одинаковых фактов между неделями пока нет.
Partial Silver пересобирается в новый immutable run: успешные страницы с тем же хэшем запроса переиспользуются, ошибки и отклонённые упоминания повторяются.
`--limit 1` создаёт тестовый Silver, который не заменяет полный запуск: без limit
конфигурация отличается. Одиночные Gold/карта по умолчанию читают последний Silver/Gold.
Для всех периодов используйте `geocode_batch --silver-batch-manifest ...`;
это не создаёт автоматически сводную карту за три месяца.

### Bronze → Silver: один запуск или весь backfill

Все собранные недели (например, backfill за три месяца):

```bash
uv run --extra observability -m pipelines.news_feed_aggregation.llm --city mexico_city --all-bronze
```

Пакет закрепляет список complete Bronze, исключает дубликаты параметров (последний
complete по started_at), сохраняет отдельный Silver на каждый Bronze. Совпадающие
complete Silver текущей версии пропускаются. Для Partial повторяются только неудачные страницы; успешные ответы с тем же хэшем запроса переиспользуются. Content filter и отклонённые упоминания не
останавливают остальные недели; ошибка доступа/сети/провайдера сохраняет partial
и останавливает пакет. Итоговый код 1 также означает, что были partial-результаты.
`--limit 1 --all-bronze` обрабатывает по одной странице **каждого** Bronze.
URL дедуплицируются внутри одного Bronze; между неделями запросы могут повториться.
`--force --all-bronze` повторяет все вызовы LLM. Для конкретной папки:

```bash
uv run -m pipelines.news_feed_aggregation.llm --city mexico_city --bronze-run data/news_feed_aggregation/bronze/mexico_city/<run_id>
```

```bash
uv run -m pipelines.news_feed_aggregation.llm
# Пробная обработка одной уникальной ссылки:
uv run -m pipelines.news_feed_aggregation.llm --limit 1
# Принудительная повторная обработка текущим кодом валидации:
uv run --extra observability -m pipelines.news_feed_aggregation.llm --force
```

Без `--test`, `--all-bronze` и `--bronze-run` команда выбирает последний complete Bronze по `finished_at` из
`data/news_feed_aggregation/bronze/mexico_city`. Partial/незавершённые каталоги
пропускаются. Выбранный путь и хэши входных файлов фиксируются на весь запуск;
появление новой папки в процессе не меняет вход. При отсутствии complete Bronze — ошибка.
`--bronze-root` позволяет изменить корень, `--out` — выходной каталог.

Результат — новая папка `data/news_feed_aggregation/silver/mexico_city/<UTC_UUID>/`:
`run.json`, `prompt.txt`, JSON ответа LLM и проверенный JSON для каждой страницы,
`mentions.jsonl`, итоговый `manifest.json`. Статусы: `extracted`, `not_relevant`,
`insufficient_evidence`, `error`; пустые результаты тоже сохраняются.
`--limit` фиксируется в manifest: complete относится только к выбранной подвыборке.

Совпадающие URL обрабатываются один раз с сохранением всех Bronze-ссылок. Приоритет
у `raw_content`, иначе используется поисковый `content` с явной отметкой. Tavily Extract включён по умолчанию в CLI Silver для snippet-only страниц и страниц без даты; отключение — `--no-enrich-pages`. Тексты длиннее 60 000 символов разбиваются на фрагменты по 24 000 с перекрытием 1500; исходный текст не обрезается.
LLM извлекает события/даты/места/цитаты, JSON проверяется; место и цитата должны быть
подстроками источника, цитата ≤50 слов. Это механическая проверка, не доказательство
истинности события. Геокодирование, подтверждение и уровни в этом шаге не назначаются.
Без `--force` совпадающий complete Silver пропускается: сравниваются pinned Bronze
path/хэши, город, запрошенная модель, версия и SHA256 промпта, версия валидации
и limit/число страниц. Partial/прерванные запуски не блокируют повтор. Изменение
версии валидации или промпта автоматически делает прежний Silver несовпадающим.
Для принудительного повтора при прежних версиях используйте `--force`: создаётся
новая Silver-версия с повторными LLM-запросами; прежние результаты не перезаписываются.
`--force` не перезапускает Tavily и не обходит валидацию/content filter.
Офлайн-перевалидации сохранённых LLM-ответов и checkpoint resume пока нет.
Команда отправляет тексты новостей настроенному LLM-провайдеру и расходует токены.

При Azure `content_filter` страница сохраняется со статусом `error`, HTTP status и
кодом провайдера; обработка остальных страниц продолжается. Такой запуск имеет
`partial` manifest и exit code `1`. Блокировка фильтром не считается отсутствием
событий и не обходится переформулированием текста. Другие ошибки LLM останавливают
очередь после записи текущей ошибки, чтобы не повторять неисправную конфигурацию.

### Валидация v6

Промпт `cdmx_mentions_v7` требует `date_evidence` и `time_evidence`: дословные
фрагменты редакционного текста о дате и времени события. Поле `date_evidence`
обязательно для принятия упоминания; `time_evidence` и `started_at` могут быть null.
Дата публикации сама по себе не подтверждает дату события. Поддерживаются ISO,
день/месяц/год, испанские названия месяцев и явные hoy/ayer/anteayer с известной
датой публикации. `este + день недели` разрешается как последний такой день не позже
публикации; `pasado/último` — строго раньше, `próximo` — строго позже. Голый день
недели без квалификатора не разрешается. Неоднозначные формулировки отклоняются, а не угадываются.

Каждое упоминание проверяется отдельно. Принятые остаются в `mentions`, отклонённые
пишутся в `rejected_mentions` с исходным индексом, исходным объектом и `reason_codes`.
При смеси статус страницы `extracted`, `validation_status=partial`; manifest всего
запуска остаётся partial/exit 1. При полном отклонении — `error`, а не `not_relevant`.
В лог выводятся конкретные причины. Ошибка envelope/JSON по-прежнему относится ко
всей странице. Слишком длинная цитата сокращается локально до первых 50 слов,
с сохранением `original_quote` и предупреждением `quote_truncated_to_50_words`.
Пересечение проверяется как для оригинала, так и для сохранённого фрагмента: обрезка
не скрывает неподтверждённый хвост. Оплачиваемых repair-вызовов нет.

Неподтверждённое/невалидное время заменяется на null с предупреждением; дата при этом
проверяется независимо. Комментарии после отдельной строки `Comments` и timestamps
`Posted/Published` не принимаются как evidence события. Полного HTML/boilerplate
очистителя пока нет. `temporal_class` отделяет historical (>7 дней назад), recent и
planned относительно времени Bronze; это не подтверждение ongoing/активности.

Проверки устанавливают наличие доказательного фрагмента, но не доказывают истинность
или связь даты с событием: ручная оценка семантики остаётся необходимой. Для offline
диагностики старых v1-ответов `validate_mentions(..., allow_legacy=True)` допускает
поиск буквальной даты в редакционном тексте с флагом обязательной ручной проверки.
Основной pipeline этот режим не включает. Версия validator входит в run/cache key.

Для `quote` используется мешок нормализованных слов: `sum(min(count_quote,
count_source)) / число токенов цитаты`. Порог `QUOTE_MIN_TOKEN_OVERLAP = 0.85`:
не менее 85% вхождений слов цитаты должны присутствовать в редакционном тексте.
Порядок слов и непрерывность не требуются; пунктуация, регистр и типографика
нормализуются. Повторения учитываются, пустая по токенам цитата отклоняется.
Принятый результат содержит `quote_token_overlap`; неточное совпадение отмечается
`quote_matched_by_token_overlap`. Это проверка словарного пересечения, она не
устанавливает сохранение смысла/отрицания и связь всех фрагментов с одним событием.
Проверки места, даты, времени и исключение комментариев остаются прежними.
Промпт допускает объединение фрагментов, требуя опираться на слова источника и не
добавлять факты. Лимит — 50 слов.

## Gold: геокодинг Silver через Geoapify / Google

Этот раздел описывает актуальную реализацию и результаты аудитов 25 ноября 2026.
Исторические разделы ниже сохраняют контекст прежних версий и не заменяют этот контракт.

### Версии и исходники

| Компонент | Текущая версия / источник |
|---|---|
| Промпт извлечения | `city_mentions_v22`; [Mexico City](../prompts/mexico_city.txt), [Belgrade](../prompts/belgrade.txt) |
| Structured Outputs LLM | [extraction_schema.py](../extraction_schema.py), `SCHEMA` |
| Проверка геосущности | [geo_entities.py](../geo_entities.py) |
| Валидатор Silver | `city_validation_v22`; [validation.py](../validation.py) |
| Google Gold | `google_geocoding_gold_v8`; [geocode.py](../geocode.py), [google_api.py](../google_api.py) |
| Geoapify Gold | `geoapify_geocoding_gold_v6`; [geoapify_api.py](../geoapify_api.py) |
| Правила имён/адресов | [place_quality.py](../place_quality.py) |
| Проверка alcaldía по полигонам | [geocode_districts.py](../geocode_districts.py) |
| Пакетные manifest | [silver_batch_manifest.py](../silver_batch_manifest.py), [geocode_batch.py](../geocode_batch.py) |
| Городские параметры | [cities.json](../cities.json): name, country_code, bbox, center, language, timezone |

Gold содержит **упоминания из публикаций**, обогащённые геокодированием, а не уникальные
подтверждённые происшествия. Несколько публикаций и дат могут ссылаться на один POI.
Сумма строк Gold не является количеством независимых событий.

### Команды и передача между этапами

Ключи в корневой `.env`:

```dotenv
GEOAPIFY_TOKEN=your-geoapify-key
GOOGLE_MAPS_API_KEY=your-google-key
```

Geoapify — CLI-провайдер по умолчанию. `--provider google` явно выбирает Google;
для него нужны Geocoding API и Places API (New). Places Text Search — отдельный API/SKU.
Переключения на платного резервного провайдера при ошибке нет. Mapbox используется
отдельным генератором карт, его токен для самого геокодинга не нужен.

Все команды выполняются из корня репозитория. Предпочтительная передача — через
**конкретный Silver batch manifest**, чтобы новые папки не меняли состав обработки.

```bash
# 1. Первый расчёт / новый промпт: извлечение из существующего Bronze.
uv run --extra observability -m pipelines.news_feed_aggregation.llm \
  --city mexico_city --all-bronze

# 1а. Вместо шага 1 после изменения только валидатора: сохранённые ответы, без LLM/Tavily.
uv run --extra observability -m pipelines.news_feed_aggregation.llm \
  --city mexico_city --all-bronze --revalidate-only
```

Одиночный `llm` также создаёт manifest пакета из одного Silver. В конце успешной
обработки печатаются **`Silver batch manifest: /absolute/path/manifest.json` и готовая
команда `uv run --extra observability -m ...geocode_batch --city ... --provider google
--silver-batch-manifest /absolute/path/manifest.json`**. Путь экранируется для shell,
город берётся из запуска. Команда только печатается, автоматически геокодинг не запускается.
У `--test`/`--list-models` такой передачи нет. При незавершённом пакете готовая команда
не предлагается. `partial` отдельного Silver из-за фильтрации не мешает использовать
его принятые записи после завершения обработки всех страниц.

Для проверки и запуска можно скопировать напечатанную команду:

```bash
# 2. Подставьте фактический путь из предыдущего вывода.
uv run --extra observability -m pipelines.news_feed_aggregation.geocode_batch \
  --city mexico_city --provider google \
  --silver-batch-manifest "PATH_FROM_SILVER_BATCH_MANIFEST" --dry-run

# 3. Та же команда без --dry-run выполняет геокодинг.
uv run --extra observability -m pipelines.news_feed_aggregation.geocode_batch \
  --city mexico_city --provider google \
  --silver-batch-manifest "PATH_FROM_SILVER_BATCH_MANIFEST"
```

Для Geoapify замените `--provider google` на `--provider geoapify`.
При перевалидации сохраните ту же модель, endpoint и совместимые настройки `.env`:
если ответа нет в кэше, страница получает `revalidation_response_unavailable`, а не
новый оплачиваемый запрос. Новый промпт/новые поля нельзя получить одной перевалидацией.
`--force` намеренно повторяет запросы и создаёт новые каталоги; при изменении версии
валидатора/геокодера обычно не нужен.

| Что изменилось | Что пересчитать |
|---|---|
| Промпт/новые геополя | Silver с LLM, затем Gold по новому manifest |
| Только валидация, промпт совместим | Silver `--revalidate-only`, затем Gold по новому manifest |
| Сопоставление имён, геокодер, границы | Только Gold по тому же Silver manifest |
| Легенда/визуализация | Только карту |

Bronze не надо перескачивать из-за исправления геокодинга. Построение Gold выполняет
API-запросы, если соответствующего complete результата нет. История не перезаписывается.

Дополнительные режимы:

```bash
# Ровно один Silver; manifest в этой команде не означает пакет.
uv run -m pipelines.news_feed_aggregation.geocode --city mexico_city --provider google \
  --manifest "PATH_TO_ONE_SILVER_MANIFEST"

# Без закреплённого пакета: последние 12 finalized Silver по finished_at.
uv run -m pipelines.news_feed_aggregation.geocode_batch --city mexico_city \
  --provider google --last 12 --silver-prompt-version city_mentions_v19 --dry-run

# Только объединить уже готовые результаты, без геокодирующих API.
uv run -m pipelines.news_feed_aggregation.geocode_batch --city mexico_city --provider google \
  --silver-batch-manifest "PATH_FROM_SILVER_BATCH_MANIFEST" --manifest-only
```

`--silver-batch-manifest` не совмещается с `--last`, `--manifest`, `--silver-root`,
`--silver-prompt-version`. В `geocode_batch --manifest FILE` параметр задаёт верхнюю
временную границу выбора последних N Silver; это **другая семантика**, чем у одиночного `geocode`.
`--limit 1` есть у одиночного `geocode`, не у `geocode_batch`.

### Structured-схема LLM → Silver

Авторитетная JSON Schema — `SCHEMA` в [extraction_schema.py](../extraction_schema.py).
На уровнях корневого ответа, mention и geo_entity задано `additionalProperties: false`;
все перечисленные поля обязательны для нового ответа LLM, nullable-поля передаются как
`null`. Локальный валидатор отдельно поддерживает прежние ответы без `geo_entity`.
Structured Outputs гарантирует форму, но **не достоверность географии**.

Корень ответа: `status` (`extracted/not_relevant/insufficient_evidence`), `mentions`,
`relevance_reason`. Последнее поле — `null` либо для `not_relevant` одно из
`outside_city/aggregate_statistics/non_event_content/other_not_relevant`.

| Поле mention | Тип / назначение |
|---|---|
| `event_type` | `shooting/robbery/homicide/rape/organised_crime/looting/mass_event/arrest` |
| `event_date` | Подтверждённое `YYYY-MM-DD` или `null` |
| `event_year`, `event_month`, `event_day` | Integer или null; месяц 1–12, день 1–31 |
| `date_precision` | `day/month_day/month/month_only` |
| `started_at` | Подтверждённое время с timezone или null |
| `ongoing` | Boolean или null |
| `place_text` | Исходная фраза о месте, дословно из текста |
| `quote` | Подтверждение события; сохранённая цитата максимум 50 слов, token overlap ≥ 0.85 |
| `date_evidence` | Дословное подтверждение календарной даты события |
| `time_evidence` | Дословное подтверждение точного времени или null |
| `geo_entity` | Объект ниже или null при недостатке подтверждённых сведений |

| Поле `geo_entity` | Тип | Что хранить |
|---|---|---|
| `place_name` | String/null | Основное название без городских/районных уточнений |
| `address_text` | String/null | Только явно написанный адрес/улица/перекрёсток |
| `place_type` | Enum | `address/street/intersection/poi/park/museum/stadium/institution/neighbourhood/district/city/unknown` |
| `city`, `state`, `district` | String/null | Только явно подтверждённый контекст этого места |
| `location_evidence` | String | Непрерывный дословный фрагмент источника |
| `location_relation` | Enum | `at/near/route/city_only/unknown` |

Пример **учебного**, а не извлечённого из отчёта объекта `geo_entity`:

```json
{
  "place_name": "Museo Franz Mayer",
  "address_text": "Av. Hidalgo 45",
  "place_type": "museum",
  "city": "CDMX",
  "state": null,
  "district": "Cuauhtémoc",
  "location_evidence": "Museo Franz Mayer, Av. Hidalgo 45, Cuauhtémoc, CDMX",
  "location_relation": "at"
}
```

Цитата `location_evidence` должна присутствовать в исходном тексте после нормализации
регистра/пробелов. Название связано одновременно с `place_text` и с evidence; нельзя
подставлять адрес редакции или место другого события. Текстовые поля должны быть
подстроками evidence. Неподтверждённое **дополнительное** `city/state/district/address_text`
обнуляется с `unsupported_geo_<field>_removed`; исходный объект сохраняется как
`original_geo_entity`. Неверные основное имя, схема или evidence по-прежнему отклоняют
упоминание. Это различие устраняет потерю всего события из-за догаданного города.

LLM не должен вычислять координаты, дополнять район по знаниям или раскрывать
аббревиатуру вместо исходного имени. Модель может ошибиться даже внутри enum:
в аудитах Zócalo был `city`, театр — `stadium`, адрес — `neighbourhood`, перекрёсток —
контекстным районом. Поэтому геокодер дополнительно определяет приоритет явной улицы,
перекрёстка и адреса. Название мероприятия (`Vitae Fest`, отдельное `Desfile Militar`)
и дата (`En noviembre de 2025`) не являются геосущностями. Историческое задержание в
Zapopan/Juchitán не следует превращать в одноимённую улицу Мехико.

Для нескольких мест промпт требует отдельные mentions; для маршрута — явно названные
концы с relation=route. Код пока не гарантирует разделения всех перечислений и не
восстанавливает траекторию. Само название `Desfile Militar` отклоняется; его точки
начала/конца нельзя получить геокодированием названия события.

Фрагмент реальной JSON Schema для `geo_entity` (полная схема корня и mention —
в `extraction_schema.SCHEMA`; ниже не отдельный новый формат):

```json
{
  "type": [
    "object",
    "null"
  ],
  "properties": {
    "place_name": {
      "type": [
        "string",
        "null"
      ]
    },
    "address_text": {
      "type": [
        "string",
        "null"
      ]
    },
    "city": {
      "type": [
        "string",
        "null"
      ]
    },
    "state": {
      "type": [
        "string",
        "null"
      ]
    },
    "district": {
      "type": [
        "string",
        "null"
      ]
    },
    "place_type": {
      "type": "string",
      "enum": [
        "address",
        "street",
        "intersection",
        "poi",
        "park",
        "museum",
        "stadium",
        "institution",
        "neighbourhood",
        "district",
        "city",
        "unknown"
      ]
    },
    "location_relation": {
      "type": "string",
      "enum": [
        "at",
        "near",
        "route",
        "city_only",
        "unknown"
      ]
    },
    "location_evidence": {
      "type": "string"
    }
  },
  "required": [
    "place_name",
    "address_text",
    "city",
    "state",
    "district",
    "place_type",
    "location_evidence",
    "location_relation"
  ],
  "additionalProperties": false
}
```

### Поиск кандидатов и ограничения провайдеров

1. Из `place_text` и `geo_entity` строятся основное имя, тип, поисковая строка и отношение.
2. Явный перекрёсток/адрес имеет приоритет над контекстным районом. Для адресов учитываются
   `número/No./#`, для улиц — именованные префиксы. Это набор эвристик, не полный адресный парсер.
3. Google Places Text Search используется для POI, парков, музеев, стадионов и учреждений;
   Google Geocoding — для адресов, улиц и территорий. Geoapify использует forward search.
4. Сравниваются имя, точность/тип, страна, bbox, доступный штат, адрес и район.
5. Конфликтующие кандидаты исключаются. Если подходящего подтверждения нет, место
   остаётся на проверке; первый результат выдачи не считается доказательством.

Центр Мехико: **`[-99.1332, 19.4326]`**, порядок `[longitude, latitude]`.
Geoapify получает proximity bias вместе с country/bbox filter. Google Places при заданном
центре получает circle bias 35 км, Google Geocoding — country components и bounds bias.
При отсутствии центра Places использует locationRestriction bbox. Bias — предпочтение,
а не доказательство городской принадлежности. Bbox Мехико захватывает соседние территории.
Дополнительно проверяются страна и явный внешний контекст; доступны проверки штата
Mexico/Estado de México/Oaxaca в административных компонентах. Они не заменяют полноценный
городской полигон и не гарантируют, что каждый оставшийся объект принадлежит CDMX.

Провайдер получает поисковую строку места и контекст, **не весь текст новости**.
Внутри одного Gold кэш различает пару нормализованный `place_text` + `geo_entity`:
одинаковая фраза с разным контекстом не должна использовать один результат. Между
разными Gold общего кэша отдельных запросов пока нет.

Geoapify выполняет последовательные запросы с паузой 250 мс и до трёх попыток для
временных HTTP/сетевых сбоев с backoff; confidence < 0.8 или отсутствие confidence
не допускают автоматического принятия. Google не возвращает сопоставимый confidence:
`not_provided` — отсутствие показателя, не высокая уверенность; partial_match даёт low.
Google-адаптеры собственных повторов запросов не делают. 401/403/429 и ограничения
Google OVER_QUERY_LIMIT/OVER_DAILY_LIMIT/REQUEST_DENIED останавливают Gold с partial;
пакет останавливается при незавершённом Gold.

Контракты провайдеров: [Google Places Text Search](https://developers.google.com/maps/documentation/places/web-service/text-search),
[Google Geocoding](https://developers.google.com/maps/documentation/geocoding/requests-geocoding),
[Geoapify Forward Geocoding](https://apidocs.geoapify.com/docs/geocoding/forward-geocoding/).
Тарифы и доступность проверяйте у провайдера; API и режимы хранения не взаимозаменяемы.

### Правила сопоставления и причины needs_review

| Проверка | Реализованное поведение / пример |
|---|---|
| Нормализация | Регистр/диакритика; `Dr./Doctor`, `Calz./Calzada`, `Av./Avenida`, `Nte./Norte`, `P.º/Paseo`, `Kiosko/Kiosco`, `Chinam Pac/Chinampac` |
| Ограниченные аббревиатуры | UAM, IMSS, SNTSS раскрываются для сравнения; исходный текст сохраняется |
| CEAV / CEAVI | Проверяется исходная аббревиатура, одного совпадения раскрытого названия недостаточно |
| Лексическое совпадение | Обычно overlap имени ≥ 0.6; для POI/учреждения identity overlap ≥ 0.8; глобальный порог не снижается |
| Структурированный адрес | При совпадении route и единственного однозначного номера дома может подтвердить адрес вопреки сокращениям display name |
| Google premise/street_address | Сохраняется как address; учреждение может использовать такой Places-кандидат только при совпадении имени, а не по одному адресу |
| Google route | Сохраняется как street, не превращается в POI по желаемому типу запроса |
| Явный перекрёсток | Должен остаться intersection, а не целым районом или отдельной улицей |
| Номер дома | Конфликтующие карточки исключаются; совместимая карточка не блокируется наличием другой конфликтующей |
| Район | Извлечённая alcaldía сравнивается с административными компонентами кандидата; конфликт/отсутствие подтверждения не принимаются |
| Окрестности/подобъекты | `cerca al/de`, `bajo puente`, `costado`, `cancha de`, `explanada`, `a la altura del`, `después de` не превращаются в точку основного здания |
| Несколько мест | Распознанные списки получают multiple_location_entities; полнота обнаружения перечислений не гарантируется |

| Код причины | Что делать |
|---|---|
| `generic_or_relative_location` | Сохранять город/район/маршрут/окрестности с их масштабом; не выдумывать точку события |
| `multiple_location_entities` | Разделить подтверждённые места; не выбрать только первый POI |
| `institution_identity_unconfirmed` | Проверить основное имя, аббревиатуру, филиал и адрес |
| `insufficient_precision_or_match` | Проверить тип/название/структурированный адрес; совпадение только адресного контекста недостаточно |
| `source_district_unconfirmed` | Подтвердить район по компонентам или проверенному полигону |
| `source_provider_district_conflict` | Найти другой кандидат или проверить источник; имя POI может совпадать в другом районе |
| `source_provider_address_conflict` | Проверить дом и улицу; нельзя игнорировать явное расхождение |
| `external_location_context` | Не подбирать местную одноимённую улицу для события из другого города |

Несколько допустимых карточек дают `ambiguous` с `multiple_matches`. Нужны проверенные
алиасы и группировка карточек комплекса/входов, но автоматического merge POI в коде пока
нет. Количество совпадений нельзя повышать ценой принятия первого результата.

### Контракт Gold: строка, кандидат и геометрия

На Gold нет отдельной полной provider JSON Schema, аналогичной LLM Structured Outputs:
структуру формирует [geocode.py](../geocode.py), проверки выполняются кодом и тестами.
Каждая строка `places.jsonl` содержит исходный mention (включая geo_entity, дату, quote,
url), source_row_index/page_id/mention indices, geocoder/version и результат:

| Поле | Значение |
|---|---|
| `status` | `geocoded/needs_review/ambiguous/not_found/error` |
| `selected` | Принятый кандидат, только при geocoded; в остальных случаях обычно отсутствует |
| `candidates` | Сохранённые кандидаты, прошедшие первичные фильтры; rejected по имени/району могут остаться для аудита |
| `review_reasons` | Причины проверки; ключ не обязан присутствовать у всех статусов |
| `local_map_eligible` | Технический допуск к локальной карте, не экспертное подтверждение правильности |
| `administrative_membership` | `verified/unverified`, причина или имя/источник/метод проверки |
| `error`, `http_status` | Безопасные поля для технической ошибки, когда применимы |

`selected`/элемент `candidates` содержит `provider_id`, `name`, `formatted`,
`feature_type`, `precision`, `representative_point`, `point_role`, `bbox`, `extent_role`,
`name_token_overlap`, `identity_name_overlap` (когда рассчитан), `match_code`,
`provider_types`, `address_components`, `partial_match`, `location_accuracy`,
`provider_rank`, `lookup_method`, `datasource`, `attributions`,
`administrative_membership_verified`. При проверке добавляются
`structured_address_match`, `source_district_check`, а при polygon fallback —
`district_check_source`, `district_check_method`. Поля провайдера могут быть null.

Точность: `poi/address/street/intersection/neighbourhood/locality/district/city/region/country/postcode/unknown`.
**`district` от провайдера не равен автоматически alcaldía**: Google может так кодировать
и colonia. `representative_point` — координата представления объекта, не измеренная
координата происшествия; центр целого района нельзя выдавать за точное место события.
`bbox` — прямоугольный охват/viewport, а не полигон района или здания.
`extent_role` сохраняет разницу `bounds/viewport/provider_bbox`.

Геокодирование не дополняет отсутствующий год. При `date_precision=month_day` полная
`event_date` остаётся null. Для дневной аналитики отдельно считайте пересечение
**геокодированных** и **полностью датированных** упоминаний.

Внутри Gold-каталога: `run.json`, `<query_hash>.response.json` (нормализованный безопасный
ответ), `places.jsonl`, `manifest.json`. Raw HTTP URL, токены, произвольные provider
error messages не сохраняются. Нормализованный ответ — не исходный полный Google JSON:
не сохранённые адаптером поля невозможно восстановить из старого snapshot.
LangSmith получает provider/city/query hash/status/число кандидатов; секреты туда не передаются.

### Проверенные полигоны и два разных формата границ

`geocode --boundaries FILE` и `geocode_batch --boundaries FILE` принимают WGS84
GeoJSON FeatureCollection с валидными Polygon/MultiPolygon. У каждого feature нужны:

```json
{
  "name": "Iztapalapa",
  "source": "URL_OR_IDENTIFIER_OF_VERIFIED_BOUNDARY_SNAPSHOT",
  "city": "mexico_city",
  "level": "alcaldia"
}
```

Это **properties**, не полный GeoJSON. Полигон и provenance должны быть настоящими;
наличие `source` само по себе не подтверждает качество/полноту слоя.
Проверку полного набора alcaldías и правильного CRS выполняет владелец данных.
Код сам не скачивает официальный слой и не считает произвольный bbox границей CDMX.

При source_district_unconfirmed точечный POI/address/intersection может проверяться
по однозначному строгому вхождению в полигон. Для street/района такой fallback
не применяется. Для принятого результата дополнительно записывается administrative_membership:
пограничные/множественные совпадения остаются неподтверждёнными; для территории требуется
совпадение с самой именованной alcaldía, её центр не доказывает полное вхождение colonia.
Согласие административных полей провайдера отдельно не устанавливает verified=true.

**Не путать с границами визуализации:** `boundaries.py`/`generate_map` используют properties
`name/source/level=district|neighbourhood|locality`; скачанный ранее одиночный
`iztapalapa_osm_v1.geojson` не является готовым полным слоем для проверки всех alcaldías.
Для геокодера его нужно отдельно привести к city/level=alcaldia и проверить назначение.
Изображённый на карте bbox также не становится настоящим полигоном.

### Контракты batch manifest и неизменяемость входа

| Артефакт | Основные поля |
|---|---|
| Silver batch | schema_version=1, layer=silver_batch, city, batch_id, status, runs, n_selected_runs, n_finalized_runs, n_partial_runs, n_mentions, outcome_counts |
| `Silver batch.runs[]` | bronze_run_id, silver_run_id, silver_manifest, mentions_jsonl, SHA-256 обоих файлов, reused, status, n_pages_processed/selected, all_pages_processed, n_mentions |
| Gold batch | schema_version=1, layer=gold_batch, city, provider, status, runs, counts, n_selected_runs, n_completed_runs, n_processed_mentions |
| `Gold batch.runs[]` | silver_run_id/manifest, gold_run_id/manifest, places_jsonl, reused, status, counts, input fingerprint |
| `Gold batch.source_silver_batch` | Точный путь и SHA-256 переданного Silver batch, если он был задан |

Batch manifest — версионированный файловый контракт с ручной проверкой,
не опубликованная полная JSON Schema. Пакет создаётся в
`data/news_feed_aggregation/{silver_batches|gold_batches}/<city>/<batch_id>/manifest.json`.
После каждого запуска он атомарно обновляется. `pending` означает, что источник ещё
не обработан; ошибка/прерывание сохраняет уже готовую часть. `complete` всего пакета
означает завершённую обработку выбранных источников, а не отсутствие отклонённых
упоминаний или точность всех координат. Качество отдельных Silver сохраняется.

Перед первым запросом геокодинга проверяются все закреплённые Silver: файлы, хэши,
город, статусы, уникальность Silver/Bronze и lineage. Fingerprint отдельного Gold
содержит source_run, хэши mentions и Silver manifest, версию геокодера, city,
SHA-256 city config, limit и SHA-256 boundaries (или null).
Совпадающий **complete** Gold переиспользуется; partial автоматически завершённым не считается.
`--manifest-only` требует готовых совместимых Gold и не делает API-запросов.
Объединение — ссылки на исходные файлы, не копирование строк и не дедупликация событий.
Пути абсолютные: при переносе данных на другую машину потребуется явная адаптация ссылок.

Для старого Silver-пакета без batch manifest:

```bash
uv run -m pipelines.news_feed_aggregation.silver_batch_manifest --city mexico_city \
  --through-manifest "PATH_TO_LAST_SILVER_MANIFEST"
```

Реконструкция выбирает последний finalized Silver на каждый Bronze до anchor, с
совпадающими настройками промпта/модели/валидатора. Это восстановленный набор,
помеченный reconstructed=true, а не журнал исходного процесса; состав нужно проверить.
Новые пакеты фиксируют точные результаты непосредственно во время выполнения.

### Находки аудитов: что исправлено и что остаётся

| Наблюдение | Решение / ограничение |
|---|---|
| Общий centro стал конкретной Zona Centro | Общие/относительные места остаются needs_review |
| Bosque de Chapultepec стал улицей Estado de México | Учитывать тип POI/парка, штат и географический контекст |
| Juchitán/Zapopan стали улицами CDMX | Отсекать явно внешние события, сохранять контекст; список внешних мест не исчерпывающий |
| Догаданный city отсутствовал в location_evidence | Удалять неподтверждённое дополнительное поле, а не всё событие; сохранять original_geo_entity |
| 274 отклонения geo_component_not_in_evidence | Исправлено валидатором; повторять из кэша, не запрашивать LLM без необходимости |
| Madero/Motolinía стал всем Centro Histórico | Приоритет перекрёстка и проверка intersection precision |
| Masaryk/Reforma 476 стали colonia | Приоритет улицы/адреса, structured route + house number |
| Музей/стадион сравнивался с текстом адреса | Places displayName и основной объект отдельно от адресных уточнений |
| CEAV смешивался с CEAVI | Сохранение исходной аббревиатуры и проверка институциональной идентичности |
| Plaza Emiliano Zapata Tláhuac выбрана в Iztapalapa | Проверка явного района; одинаковое имя не разрешает конфликт |
| Futurama 7 vs Google 15 | Конфликт адреса остаётся на проверке; другие mentions без такого адреса независимы |
| Luis Cabrera / SNTSS: точное имя ведёт не туда, алиас — на нужный адрес | Нужны проверенные алиасы и согласие адреса/района; первый результат не принимается |
| 17 строк без административного компонента района | Это недостаток подтверждения, не доказательство неверной координаты; polygon fallback требует входного слоя |
| `En noviembre de 2025`, Vitae Fest, Desfile Militar как место | Дата/название события отклоняются, точки маршрута требуют отдельного извлечения |
| Несколько входов/корпусов/филиалов одного имени | Сохранять ambiguous; автоматического clustering/merge карточек ещё нет |
| Уменьшился needs_review | Само по себе не означает рост точности: нужен аудит принятых результатов |

Итоги сохранённых прогонов (числа — **упоминания**, не оценка precision/recall):

| Gold batch | Silver accepted | Geocoded | Needs review | Ambiguous | Not found | Geocoded + полная дата |
|---|---:|---:|---:|---:|---:|---:|
| `20261125T181433610625Z_416f7937` | 223 | 38 | 179 | 6 | 0 | 19 |
| `20261125T184352300573Z_dc065b8e` | 47 | 18 | 25 | 4 | 0 | 7 |
| `20261125T190128675900Z_95a6218e` | 234 | 114 | 89 | 28 | 3 | 46 |
| `20261125T190750444653Z_5942459e` | 234 | 90 | 114 | 28 | 2 | 35 |
| `20261125T194906401465Z_adef18d0` | 231 | 97 | 100 | 31 | 3 | 37 |

Падение Silver до 47 было регрессией строгой валидации дополнительных геополей.
Перевалидация восстановила 234 mentions с 293 сохранёнными ответами, нулевыми новыми
LLM-токенами и кредитами Tavily. Это не означает бесплатность Google-запросов Gold.
Снижение geocoded 114→90 вызвано защитными проверками и изменениями выдачи; отдельная
размеченная оценка точности не проводилась. v8 затем проверен в реальном Gold-пакете: 11 прежних review перешли в geocoded,
четыре чрезмерно точные привязки отправлены на проверку. Из Silver исключены три
ошибочные геосущности (Zapopan и два названия событий). Это аудит изменений,
не независимая разметка правильности всех координат.

Полный аудит 114 needs_review из v7:

| Диагностическая группа | Строк |
|---|---:|
| Перспективные кандидаты: нормализация/тип/контекст | 26 |
| Подтверждение района | 17 |
| Общее место/окрестности/маршрут | 27 |
| Явный конфликт адреса/района | 5 |
| Несколько мест | 3 |
| Ошибочная геосущность Silver | 3 |
| Новый поиск/проверка идентичности | 33 |

Это triage, не эталонная разметка. Нельзя автоматически принять всю первую группу.
Повторяющиеся упоминания считаются отдельно.

Локальные доказательства:

- [Реальный прогон v8 и сопоставление с v7](../../../data/news_feed_aggregation/reports/geocode_batch_review/20261125T194906401465Z_adef18d0/report.md).

- [Обзор v4](../../../data/news_feed_aggregation/reports/geocode_batch_review/20261125T181433610625Z_416f7937/report.md).
- [Регрессия Silver и аудит v5](../../../data/news_feed_aggregation/reports/geocode_batch_review/20261125T184352300573Z_dc065b8e/report.md).
- [Восстановление и аудит v6](../../../data/news_feed_aggregation/reports/geocode_batch_review/20261125T190128675900Z_95a6218e/report.md).
- [Аудит v7](../../../data/news_feed_aggregation/reports/geocode_batch_review/20261125T190750444653Z_5942459e/report.md).
- [Все 114 review: отчёт](../../../data/news_feed_aggregation/reports/geocode_batch_review/20261125T190750444653Z_5942459e/needs_review_audit/report.md), [cases.csv](../../../data/news_feed_aggregation/reports/geocode_batch_review/20261125T190750444653Z_5942459e/needs_review_audit/cases.csv).
- [Диагностика классификатора v8 без API](../../../data/news_feed_aggregation/reports/geocode_batch_review/20261125T190750444653Z_5942459e/classifier_v8_offline.json).

Артефакты data могут отсутствовать в Git; ссылки работают при наличии локальных snapshots.
Условия хранения/отображения Google: [Geocoding policies](https://developers.google.com/maps/documentation/geocoding/policies),
[Places policies](https://developers.google.com/maps/documentation/places/web-service/policies).
Существующая Mapbox-карта не является подтверждением допустимости отображения любого
Google-контента; нормализованное локальное хранение также не отменяет условия провайдера.

## Структура локального Bronze

Каждый запуск создаёт новый каталог в игнорируемом git пути:

```text
data/news_feed_aggregation/bronze/mexico_city/<UTC_UUID>/
  run.json                     # параметры запуска и номинальное окно
  queries.config.json          # исходная конфигурация
  <query_id>/
    request.json               # JSON запроса без ключа
    attempt_01.json            # время, HTTP status/тип ошибки, хэш ответа
    attempt_01.response.bin    # исходное тело ответа, включая ошибки
    results.jsonl              # все результаты с query_id/rank, без потери дублей
    outcome.json               # итог запроса, usage, request ID
  url_index.jsonl              # точный URL → все ссылки на query/rank
  manifest.json               # complete/partial, ошибки, usage и непройденные запросы
```

Файлы завершённых запусков не перезаписываются. Manifest создаётся последним;
его отсутствие означает прерванный запуск, а не пустой успешный результат.
Код возврата `0` — все запросы успешны, `1` — ошибка/частичная выгрузка.
При сетевых ошибках, 429 и временных 5xx — до трёх попыток с backoff;
ошибка авторизации/лимита кредитов прекращает остальные запросы.
Неожиданное исключение оставляет raw-артефакты без complete manifest.

## Границы результата

- Это поиск **публикаций за неделю**, не доказательство времени самих событий.
  API трактует относительное окно на момент каждого запроса; в `run.json`
  записана общая точка отсчёта. Точной идентичности временных границ между запросами нет.
- Максимум 20 результатов на запрос: это выборка выдачи, не полный архив новостей.
  Пустая выдача не доказывает отсутствия событий, bbox/релевантность ещё не проверяются.
- `content` и `raw_content` сохраняются как вернул Tavily; raw text может отсутствовать
  или быть неполным. CLI Silver может обогатить исходные результаты через Tavily Extract; файлы Bronze остаются неизменными.
- Все повторения результатов сохраняются; индекс объединяет только совпадающие URL,
  не синдикацию и не сообщения об одном событии. Новые запуски заново проверяют URL.
- Usage записывается из ответа. Итоговая сумма не включает неизвестную стоимость
  timeout/retry; полного лимитера месячного бюджета в этом шаге нет.
- Содержимое Bronze держать локально; оно не предназначено для публикации целиком.

API-контракт сверен с [официальной документацией Tavily Search](https://docs.tavily.com/documentation/api-reference/endpoint/search)
2026-11-24. Код написан без запуска collector и без обращения к Tavily API.

### Уточнения типов и очистки (prompt v7 / validation v6)

- `arrest` — задержание/поимка; связь задержанного с группировкой сама по себе
  не означает новое событие `organised_crime`.
- Протесты, беспорядки, забастовки и блокировки дорог относятся к единому `mass_event`.
- Для shooting/arrest применяется консервативная проверка испанских
  слов-маркеров в сохранённой цитате (`event_type_not_supported_by_quote`). Она
  не заменяет семантическую оценку и пока не адаптирована для сербского языка.
- Комментарии после строки `Comments`, строки PUBLICIDAD/Te puede interesar:/Lee:
  удаляются до LLM. Raw Bronze не меняется, хэш переданного текста сохраняется
  отдельно в `llm_input_text_sha256`. Другой boilerplate пока может оставаться.
- Промпт отдельно требует извлекать явно датированные будущие мероприятия,
  не приписывать событию дату публикации/сообщения об операции и не создавать
  отдельные shootings из исчезновения людей/обнаружения тел.
- «До/около 20:00» не превращается в точное время: `started_at=null`.

Объединение разных упоминаний одной мобилизации остаётся отдельным этапом merge:
`mentions.jsonl` содержит упоминания, а не уникальные подтверждённые события.

## История перехода Mapbox → Google

Ранее Gold строился через Mapbox, затем через Google Geocoding без Places Text Search.
Старые immutable-каталоги сохранены. Текущие провайдеры, Places, structured-схемы,
правила и команды описаны в разделе [Gold](#gold-геокодинг-silver-через-geoapify--google).
Провайдер CLI по умолчанию сейчас Geoapify; Google выбирается явно через `--provider google`.

## История: границы для визуализации (prompt v8)

Промпт предпочитает самую точную указанную в статье улицу/перекрёсток; если их нет,
района по-прежнему достаточно. Старые Silver автоматически не меняются:

```bash
uv run -m pipelines.news_feed_aggregation.llm --force
uv run -m pipelines.news_feed_aggregation.geocode --force
```

Полигоны alcaldías доступны в официальном [наборе INEGI/CDMX](https://www.datos.cdmx.gob.mx/es/dataset/alcaldias)
(16 районов, Marco Geoestadístico 2020), а также в OSM relations boundary=administrative.
Для Iztapalapa скачан локальный OSM-снимок. Повторная загрузка в новый файл:

```bash
uv run -m pipelines.news_feed_aggregation.boundaries \
  --osm-relation 5605905 --name Iztapalapa --level district \
  --contact https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research \
  --out data/news_feed_aggregation/boundaries/mexico_city/iztapalapa_osm_v2.geojson

uv run -m pipelines.news_feed_aggregation.generate_map --static \
  --boundaries data/news_feed_aggregation/boundaries/mexico_city/iztapalapa_osm_v1.geojson \
  --out data/news_feed_aggregation/maps/mexico_city/boundaries_new
```

Nominatim используется для одного явно заданного объекта, без массового поиска и retry.
GeoJSON должен быть WGS84 FeatureCollection с Polygon/MultiPolygon; properties:
`name`, `level` (district/neighbourhood/locality), `source`, желательно `attribution`.
Официальный GeoJSON нужно привести к этим полям. Имя сравнивается точно после
нормализации; неоднозначные совпадения не используются. Снимок и SHA256 фиксируются.
Самостоятельно проверьте выбранную relation и уровень; для Santa Fe граница не подставляется
по догадке и узкая геометрия не считается подтверждением правильной локализации.

Заливка красным — подключённая граница именованной территории, а не зона риска.
Без границы показывается незалитый контур bbox/bounds/viewport (в HTML пунктир).
PNG упрощает геометрию с сохранением топологии с допуском 0.0001 градуса;
GeoJSON сохраняет исходную геометрию. При превышении лимита URL экспорт останавливается.

Упоминания одной статьи, даты и геометрии объединены только для отображения:
`event_types`, `n_mentions` сохраняются, это не доказательство единственного события.
Сводка отдельно показывает количество исходных упоминаний, групп и уникальных геометрий,
а также исходный partial-статус. Источники разных статей автоматически не объединяются.

HTML и PNG автоматически содержат полупрозрачную легенду на английском: место, дата,
типы событий и точность охвата. Испанские цитаты не отображаются в легенде,
но сохраняются в данных. Собственные географические названия сохраняются.
Полный список — `legend.json`;
в HTML также есть ссылки на статьи. PNG-легенда накладывается локально через Pillow,
не отправляя текст в Mapbox. При большом числе записей PNG указывает число скрытых записей.

## Несколько городов

### Недельный backfill до 1 сентября 2026

```bash
# Только план и сканирование имеющихся run.json — без API-запросов.
uv run -m pipelines.news_feed_aggregation.backfill --city mexico_city --dry-run

# 11 недель: [2026-11-10, 2026-11-17), ... [2026-09-01, 2026-09-08).
uv run -m pipelines.news_feed_aggregation.backfill --city mexico_city
```

По умолчанию `--since 2026-09-01 --end-date 2026-11-17`. Для другого города/периода:

```bash
uv run -m pipelines.news_feed_aggregation.backfill --city belgrade \
  --since 2026-09-01 --end-date 2026-11-17
```

Перед каждым периодом сканируются каталоги Bronze и `run.json`/`manifest.json`.
Совпадающий complete с теми же датами, городом, hash конфигурации, набором query-id
и max-results пропускается. Partial/незавершённый не блокирует повторный сбор.
При ошибке очередь останавливается; та же команда продолжит после готовых периодов.
Collector повторяет проверку под lock. Новые версии не перезаписывают старые.
При изменении конфигурации запросов период собирается заново; это платные API-вызовы.
Последняя неделя сокращается при необходимости, чтобы не уйти раньше `--since`.

Общий профиль: `cities.json`; отдельные промпты — `prompts/mexico_city.txt` и
`prompts/belgrade.txt`, запросы — указанные в профиле `queries_file`.
Каждый этап принимает `--city mexico_city|belgrade`, по умолчанию `mexico_city`.
Пути Bronze/Silver/Gold/maps и проверка собранных периодов разделены по городу.

```bash
uv run -m pipelines.news_feed_aggregation.collect --city belgrade
uv run --extra observability -m pipelines.news_feed_aggregation.llm --city belgrade
uv run -m pipelines.news_feed_aggregation.geocode --city belgrade
uv run -m pipelines.news_feed_aggregation.generate_map --city belgrade --static --force
```

Для Мехико замените `belgrade` на `mexico_city` либо опустите `--city`.
Запускайте команды по очереди и проверяйте partial-результаты. Смена промпта/профиля
требует нового Silver/Gold (`--force`), но не повторного поиска Tavily.
Сербская валидация поддерживает латиницу/кириллицу, явные даты `17.11.2026.` и
`17. novembra 2026.`, danas/juče/prekjuče/sutra. Неоднозначные weekdays без даты
не разрешаются. Часы и DST считаются через `Europe/Belgrade`; для Мехико —
`America/Mexico_City`. Правила даты по-прежнему консервативны, не все конструкции языка поддержаны.
Легенда обеих карт английская; имена мест не переводятся.
`map` в профиле задаёт стиль, размеры PNG, охват берётся из `bbox`.
Для Белграда границы пока не скачаны: добавьте нормализованный локальный
`data/news_feed_aggregation/boundaries/belgrade/default.geojson`; без него — контуры.

## Облачное хранилище / n8n

Выбран Neon PostgreSQL. Подготовлены схема и импорт локальных версий:
[инструкция Neon и n8n](neon_n8n.md). Облачная база ещё не создана/не проверена.

## Исправления после ревью LangSmith (prompt v10 / validation v8)

### Что выявили 25 ноября 2026

Проверены 12 запусков Silver с 07:20 до 07:25 UTC: 11 `partial`, один `complete`.
Это полная обработка (`limit=null`), не пробный запуск с `--limit 1`.
Из 340 страниц: 169 `not_relevant`, 140 `insufficient_evidence`, 28 `error`,
3 `extracted`. Принято 3 упоминания, отклонено 25. Успешный `complete` сам по себе
не означает наличие фактов: единственный complete в этой серии дал пустой результат.

| Выявленная проблема | Что изменили | Что остаётся ограничением |
|---|---|---|
| 239 страниц содержали только поисковый текст, 182 URL были Google-редиректами | Перед LLM добавлен Tavily Extract; разворачиваются поддержанные Google /url, сохраняются исходный URL, canonical URL и происхождение текста | Не все редиректы разрешаются, полный текст может быть недоступен; fallback на snippet помечается явно |
| У 235 страниц не было даты публикации; модель придумывала годы 2020/2023 или возвращала event_date=null | Extract запрашивает published_date; промпт получает локальную дату публикации, запрещает выдуманный год и требует пропускать недатированные факты | Дата публикации не доказывает дату события; при недостатке доказательств факт не принимается |
| date_evidence склеивался через многоточие, цитаты переводились на английский, места изменялись | Усилен промпт: дата и место — непрерывный фрагмент источника, цитата — на исходном языке; для даты нормализуются только типографика, регистр и пробелы | Нечёткое сопоставление quote не доказывает смысловую правильность; проверки даты и места не отключены |
| Два ответа имели недопустимую структуру JSON | Включён строгий json_schema с допустимыми статусами, типами и обязательными полями; локальная валидация сохранена | Схема требует поддержки deployment и не гарантирует достоверность фактов |
| Две страницы превышали лимит 60 000 символов | Длинные тексты разбиваются на фрагменты по 24 000 символов с перекрытием 1500; результаты объединяются, точные повторы упоминаний убираются | Длинная статья требует нескольких оплачиваемых LLM-вызовов; контекст между удалёнными фрагментами может теряться |
| Три запроса отклонены Azure content_filter | Отказ сохраняется, обработка следующих страниц продолжается; в трассу передаются безопасные HTTP/provider коды | Фильтр не обходится; такая страница может остаться необработанной |
| В LangSmith отображались общие LLMError и partial/error, смешивая сбои и отклонения фактов | Добавлены outcome_counts, rejection_counts, failure_kind, коды провайдера и журнал events.jsonl; validation-only partial отделён от технического сбоя root | exit_code=1 по-прежнему требует проверить manifest; partial может содержать пригодные принятые факты |
| Повтор partial заново оплачивал успешные страницы | Добавлено переиспользование успешного ответа по хэшу запроса с проверкой сохранённого ответа и повторной валидацией | Ошибочные страницы повторяются; новый промпт/вход/модель требует новых вызовов; это не общий кэш статей между неделями |

Счётчики качества входа пересекаются: отсутствие даты, snippet и Google-URL могут
относиться к одной странице. Из 28 ошибок страниц 21 связана с отклонениями
валидации, остальные 7 — content_filter, структура ответа и длина текста.
Причины отклонений упоминаний также пересекаются: 11 отсутствующих/невалидных дат,
9 неподтверждённых дат, по 4 несовпадения date_evidence, места и доказательства типа
события, по одному отсутствующему date_evidence и несовпадению quote.

Подробности исходной проверки: [локальный отчёт](../../../data/news_feed_aggregation/reports/langsmith_review/20261125/report.md).
Серия израсходовала 475 982 токена; сумма округлённых стоимостей в LangSmith —
около $0.20, это не сверка со счётом Azure. **Это показатели до исправлений**:
улучшение качества и экономию на реальном повторном прогоне ещё нужно измерить.
Код проверен mock-тестами; платные вызовы при внесении исправлений не выполнялись.

### Как повторить обработку

```bash
# Все недели: новый промпт, строгая схема, получение полного текста, page-level reuse.
uv run --extra observability -m pipelines.news_feed_aggregation.llm --city mexico_city --all-bronze
```

Bronze повторять не нужно. Поисковые запросы не изменены. По умолчанию перед LLM
CLI вызывает Tavily Extract для snippet-only страниц и страниц без published_date.
Это отдельные платные вызовы, не повтор Tavily Search. Для отказа от них:

```bash
uv run --extra observability -m pipelines.news_feed_aggregation.llm --city mexico_city --all-bronze --no-enrich-pages
```

Extract запрашивает полный markdown и published_date, сохраняет исходный ответ,
usage, URL, время, версию и hash входа в `data/news_feed_aggregation/enrichment/<city>/`.
Успешные ответы повторно используются без срока автоматического обновления;
это воспроизводимый снимок страницы, не live-мониторинг. В Silver сохраняется
`<page_id>.enrichment.json`; Bronze не меняется. Google /url с явным URL разворачивается;
для непрозрачной ссылки выполняется только запрос известному Google endpoint без
автоматических редиректов. Произвольные сайты локально не скачиваются: извлекает Tavily.
Если canonical URL/полный текст получить нельзя, остаётся исходный snippet с явной
отметкой enrichment_status; это не гарантия полноты. При квоте/ошибке доступа к Extract
запуск останавливается до LLM, результат попытки Extract остаётся в enrichment cache.
Возможны публикации без даты даже после Extract; год из окна поиска не подставляется.

По умолчанию `response_format=json_schema`, strict=true. Deployment должен поддерживать
Structured Outputs; автоматического платного fallback нет. Для другого провайдера
можно явно выбрать `--response-mode json_object` (локальная валидация остаётся).
Промпт требует continuous date_evidence/place_text, исходный язык цитаты и omission
при неизвестной дате. Дата публикации передаётся также как publication_day_local.
Сама дата публикации/год поискового окна не считаются доказательством даты события.
Только типографика и регистр непрерывного date_evidence нормализуются; склейка фрагментов
через многоточие не допускается. Esta mañana/tarde/noche/madrugada разрешается по
известной дате публикации; неточный час не превращается в точное время.

Успешные page-ответы (включая not_relevant/insufficient_evidence) переиспользуются по
page_id + hash текста/контекста, промпта, модели, API base и режима схемы.
Перед reuse проверяется hash сохранённого ответа; валидатор запускается снова.
В обычном повторном запуске ошибки, content_filter и ответы с rejected_mentions не переиспользуются. При обновлении нормализации/валидатора совместимые сохранённые stop-ответы сначала перевалидируются, включая ранее отклонённые.
Новый промпт/контекст требует новых LLM-вызовов. `--force` отключает reuse LLM,
но не cache Tavily Extract. Результаты всегда записываются в новый Silver run.
Это не общий URL-cache между разными страницами/каноническими URL и не merge событий.

Локальный журнал `events.jsonl` содержит page_id, время, статус, счётчики отклонений,
санитизированные HTTP/provider коды и response_reused; текст новостей туда не пишется.
`manifest.json`: outcome_counts, rejection_counts, n_response_reused, new_llm_usage
(только новые вызовы), tavily_extract_reported_credits, n_enrichment_cache_hits.
LangSmith получает эти счётчики и `failure_kind`; validation-only partial сохраняет
exit_code=1, но root trace не помечается инфраструктурной ошибкой. Дочерние валидационные
отклонения по-прежнему видны; Azure content_filter остаётся ошибкой без обхода фильтра.
Все изменения проверены mock-тестами, без реальных платных запросов.

## Исправления после повторного прогона v10 (validation v9 / editorial_plain_v1)

Выявлен дефект: Tavily Extract возвращает Markdown, а модель цитирует видимый текст
без ссылочной разметки и выделений. Сравнение с исходным Markdown ошибочно отклоняло
доказательства. Теперь единый Markdown/HTML → plain text renderer используется
перед LLM и валидацией: ссылки сохраняют текст, форматирование убирается, script/style
и комментарии не становятся доказательствами. Исходные Bronze и enrichment не меняются.
В Silver сохраняется `<page_id>.source.txt` и версия обработки текста; plain text
не разбирается повторно как Markdown внутри валидатора.

Незавершённые ответы сохраняются до проверки finish_reason, включая однофрагментные;
локально доступны raw response, usage и причины generation_content_filter /
generation_length / generation_refusal. Usage учитывается и для неудачных генераций,
включая успешные фрагменты перед ошибкой следующего фрагмента. Azure-фильтр не обходится.
Для цитат длиннее 50 слов выбирается окно с доказательством типа события, если оно
есть; оригинальная цитата и проверки поддержки источником сохраняются. Демонстрация
теперь относится к mass_event; дата публикации по-прежнему
не заменяет дату события.

### Перевалидация без вызовов Tavily/LLM

```bash
uv run --extra observability -m pipelines.news_feed_aggregation.llm \
  --city mexico_city --all-bronze --revalidate-only
```

Режим использует только локальные enrichment cache и сохранённые ответы с finish_reason=stop.
Проверяет исходный текст/метаданные, модель, API base, hash промпта и целостность ответа.
Новый plain text либо версия валидатора не требуют заново оплачивать совместимый ответ.
Отсутствующий/неполный ответ отмечается revalidation_response_unavailable; режим не вызывает
API для его восстановления. `--force` несовместим с `--revalidate-only`.
LangSmith-трассы отправляются только если tracing включён; сами Tavily/LLM не вызываются.
CLI по-прежнему требует настроенного LLM-клиента для идентификации модели/API base.

Проверка на данных 25 ноября: создано 12 новых Silver, переиспользовано 329 ответов,
принято 147 упоминаний вместо 110, отклонено 102. Новых LLM-токенов и кредитов Extract — 0.
Это механическая перевалидация, не подтверждение уникальности/достоверности событий.
Результаты: `data/news_feed_aggregation/reports/markdown_revalidation/20261125/summary.json`.
Исторические ответы с потерянным response JSON восстановить таким способом нельзя.

### Повтор оставшихся неудачных страниц

```bash
uv run --extra observability -m pipelines.news_feed_aggregation.llm \
  --city mexico_city --all-bronze
```

Запускайте без `--force`: готовые страницы переиспользуются; оставшиеся ошибки и
отклонённые факты обрабатываются заново. Новые/изменившиеся полные тексты потребуют
новых LLM-вызовов. Extract неуспешных страниц тоже может повториться. Bronze/Search
перезапускать не нужно. Код проверен mock-тестами и локальной перевалидацией без сети;
реальные повторные LLM-запросы оставлены пользователю.

## Попарное сравнение моделей Silver

После обработки одинакового Bronze двумя deployment:

```bash
uv run -m pipelines.news_feed_aggregation.compare_models \
  --city mexico_city \
  --left-model gpt-4.1-mini \
  --right-model YOUR_NEW_DEPLOYMENT \
  --langsmith-project-url https://smith.langchain.com/o/8cf8950a-7e26-441d-aa3b-d8224f494082/projects/p/e8b26183-c3f6-421e-8800-3d775f20c10f
```

Имена соответствуют `model_requested` в Silver run.json, то есть Azure deployment,
а не обязательно версии модели из ответа API. URL проекта можно сохранить в `.env`
как `LANGSMITH_PROJECT_URL`; без него локальное сравнение работает, ссылки на трассы
не формируются. Скрипт не обращается к LangSmith, Tavily или LLM.

По умолчанию берётся последний finalized Silver каждого deployment для каждого
Bronze по manifest.finished_at, включая partial. Конкретные запуски можно закрепить:

```bash
uv run -m pipelines.news_feed_aggregation.compare_models --city mexico_city \
  --left-run data/news_feed_aggregation/silver/mexico_city/<run_A> \
  --right-run data/news_feed_aggregation/silver/mexico_city/<run_B>
```

`--left-run`/`--right-run` повторяемы для нескольких периодов. Каждый вариант должен
содержать один model_requested. `--silver-root` переопределяет каталог поиска,
`--out` задаёт новый каталог отчёта (существующий не перезаписывается).

Выход: `data/news_feed_aggregation/reports/model_comparisons/<city>/<comparison_id>/`:

| Файл | Содержимое |
|---|---|
| `disagreements.jsonl` | Только страницы с расхождениями признаков/пропусками или accepted↔rejected |
| `report.md` | Те же случаи, оба результата, причины валидации, источник и ссылки на трассы |
| `excluded.jsonl` | Несопоставимые входы, необработанные страницы и технические сбои — отдельно от расхождений моделей |
| `summary.json` | Количество сопоставимых, одинаковых, различающихся и исключённых страниц |
| `comparison.json` | Выбранные run-каталоги, хэши конфигураций/manifest и правила сравнения |

Сравниваются event_type, event_date, started_at, ongoing, place_text.
Порядок упоминаний и формулировка quote игнорируются. Эквивалентные часовые смещения
started_at приводятся к UTC; регистр и пробелы place_text нормализуются.
not_relevant↔insufficient_evidence при отсутствии фактов не считается расхождением.
Одинаковые признаки, отклонённые обеими моделями по разным причинам, также не выводятся.

Сначала сопоставляются точные наборы признаков, затем — однозначные взаимно лучшие
кандидаты минимум с двумя совпадающими опорами (тип/дата/место). Неоднозначность не
разрешается произвольно: упоминания остаются only_left/only_right с пометкой,
что идентичность события не установлена. Дубликаты учитываются как отдельные упоминания.
Это диагностический отчёт, не метрика точности без ручной разметки.

Для честного сравнения нужны одинаковые исходные хэши Bronze, prompt hash,
response_mode, фактический текст/метаданные LLM и версия валидатора.
Скрипт прослеживает reused_from: перевалидация старого ответа на plain text не
означает, что модель действительно видела plain text. Markdown↔plain text будет
исключён как несовпадающий вход. При необходимости подготовьте оба варианта на
текущей версии обработки текста; `--force` вызовет повторные платные запросы.
Промпт, validator и cached enrichment между модельными запусками не меняйте.

При отсутствии сопоставимых страниц отчёт всё равно сохраняется, comparison_valid=false,
код завершения 2. Отсутствие расхождений тогда не означает согласие моделей.
Проверка скрипта на одной модели против неё самой: расхождений нет; покрытие ввода
и технические сбои показываются отдельно. Реальное межмодельное сравнение возможно
после появления Silver новой модели.

## Метки сравнения в Silver и LangSmith

`--comparison-id` объединяет два последовательных модельных запуска,
`--model-variant` различает варианты. Метки записываются в run.json, manifest.json,
page JSON, mentions.jsonl и events.jsonl. В LangSmith они передаются как metadata
и tags `comparison_id:<id>` / `model_variant:<variant>` корневой трассы и всех дочерних
LLM/validation/Tavily spans. Они существуют только в новых запусках; старые трассы
автоматически не изменяются. LANGSMITH_TRACING=true по-прежнему обязателен для отправки.

```bash
# Первый вариант; deployment можно закрепить независимо от .env.
uv run --extra observability -m pipelines.news_feed_aggregation.llm \
  --city mexico_city --all-bronze --deployment gpt-4.1-mini \
  --comparison-id cdmx_models_20261125 --model-variant baseline

# После смены deployment в .env: тот же comparison-id, другой variant.
uv run --extra observability -m pipelines.news_feed_aggregation.llm \
  --city mexico_city --all-bronze \
  --comparison-id cdmx_models_20261125 --model-variant candidate

uv run -m pipelines.news_feed_aggregation.compare_models --city mexico_city \
  --comparison-id cdmx_models_20261125 --left-variant baseline --right-variant candidate
```

Не меняйте текст/промпт/валидатор между вариантами. Если baseline содержит ответы,
полученные до Markdown→plain text обновления, они не сопоставимы с новым вводом
кандидата. Для полного нового baseline на текущем тексте добавьте `--force` к первому
запуску: это повторные платные LLM-вызовы. Обычное добавление меток без --force
использует существующий page cache; сравнение проверяет реальное происхождение ввода
и исключает несовпадения, а не объявляет их различиями моделей.

Новые метки создают отдельный Silver run даже при наличии прежнего complete без меток,
но сами не инвалидируют page cache. Повтор с теми же метками пропускает matching complete.
Для общей настройки можно использовать NEWS_COMPARISON_ID / NEWS_MODEL_VARIANT в .env;
CLI имеет приоритет. Если задан comparison-id без model-variant, variant равен имени
deployment. model-variant без comparison-id отклоняется. Допустимы 1–128 символов:
буквы, цифры, `_ . : / -`. Секреты в метки не помещайте.

## История: объединение protest → mass_event (events_v2 / prompt v11 / validation v10)

Отдельного канонического типа `protest` больше нет. Демонстрации, марши, митинги,
plantón, концерты, матчи и другие массовые собрания относятся к `mass_event`.
`blockade` остаётся для явно описанного перекрытия, `strike` — для явно подтверждённой
остановки работы. Таксономия централизована в `taxonomy.py`; оба городских промпта,
strict JSON Schema, валидатор, карты, импорт в Postgres и сравнение используют её.
Идентификатор поисковой группы `protest_blockade` и поисковые слова не менялись:
это группа запросов Tavily, а не тип результата.

Исторические Bronze/Silver/Gold локально не переписываются. При чтении старых
упоминаний `protest` отображается как `mass_event`: валидатор отмечает alias в warnings,
карты используют единую легенду, compare_models не считает замену типа расхождением.
Старые ссылки/цитаты сохраняются; новая генерация не возвращает protest в JSON-схеме.
Промпт изменился: следующий запуск LLM требует новых ответов, `--force` не обязателен.
Оба сравниваемых варианта нужно прогнать на одной версии промпта/валидатора.

SQL-миграция `003_event_taxonomy.sql` добавляет справочник `news_ref.event_types`
и canonical views: `silver.canonical_mentions`, `gold.canonical_places`.
`gold.latest_places` читает canonical payload. Исторические строки таблиц не меняются;
новый импорт записывает канонический тип и payload. Применение:

```bash
uv run --extra postgres -m pipelines.news_feed_aggregation.postgres init
```

Изменения схемы подготовлены локально, не применены к Neon. Повторите GRANT на новые
views для роли n8n при необходимости.

### Проверка происхождения даты N+

Аудит подтвердил ошибку метаданных Extract: для проверенной сентябрьской статьи
publisher HTML содержит datePublished=2026-09-08T13:44:59.877Z, тогда как Tavily Extract
вернул 25 ноября. Из 26 N+ записей с датой Extract у 24 время близко к fetched_at минус
6 часов; это подозрение на fallback провайдера, не доказательство его реализации.
[Подробный аудит](../../../data/news_feed_aggregation/reports/publication_date_audit/20261125/report.md).
Политика выбора даты пока не изменена этим обновлением таксономии: конфликтные
publication timestamps и относительные даты событий остаются отдельной задачей.
# Publication date policy

Silver preserves the publication date supplied by Tavily Search in Bronze. This is provider metadata, not a verified publisher date. Tavily Extract dates are retained as `extract_published_date_raw` with `extract_published_date_trusted=false`; they cannot replace the Search date or fill a missing date. Extract has been observed returning dates close to retrieval time for old articles.

When the Search date is missing, relative event dates cannot use the Extract date as a reference. Explicit event dates remain subject to the existing evidence checks. Publisher HTML date verification is not implemented by this policy. Existing immutable snapshots remain unchanged. The policy version is included in Silver run matching, so previous complete runs do not suppress processing with the new policy. Existing Extract caches remain reusable.


## Единый mass_event (events_v3 / prompt v13 / validation v11)

Таксономия v3 (историческая): `shooting`, `attack_on_driver`, `organised_crime`, `looting`, `mass_event`, `arrest`. Текущая v4 описана в начале README.
Прежние `protest`, `riot`, `strike` и `blockade` читаются как `mass_event` валидатором,
сравнением моделей, геокодингом и картами. Новая схема ответа не допускает старые типы.
Один инцидент с протестом, беспорядками, забастовкой и блокировкой должен давать одно
упоминание `mass_event`. Разные места/даты остаются отдельными инцидентами.
`looting` остаётся отдельным типом. Исторические файлы не переписываются, автоматического
удаления повторов в старых упоминаниях нет. Поисковые группы Bronze не меняются.

Миграция `sql/005_mass_event_taxonomy.sql` обновляет канонические представления Silver/Gold
через общую SQL-функцию. Применение: `uv run --extra postgres -m pipelines.news_feed_aggregation.postgres init`.
## Повторы временных сбоев LLM

Клиент выполняет максимум **3 попытки всего** (первичная и две повторные)
при HTTP 408, 429, 500, 502, 503, 504 и сетевых ошибках. Экспоненциальные
паузы перед повторными запросами — **1 и 2 секунды**; номер попытки пишется
в stderr. Запрос отправляется без изменения модели, промпта и параметров.
HTTP 400/content_filter, 401, 403, 404 и ошибки схемы автоматически не повторяются.
После третьей неудачи сохраняется исходная ошибка провайдера; пайплайн сохраняет
частичный Silver и останавливает batch по прежним правилам. Повтор после timeout
может дополнительно тарифицироваться, если провайдер успел обработать первый запрос.


## Неполные даты событий (prompt v14 / validation v12)

Silver принимает дату, если доказательство события содержит хотя бы явно названный
месяц. Новые поля: `event_year`, `event_month`, `event_day`, `date_precision`.
Неизвестные компоненты — `null`; `event_date` — полная YYYY-MM-DD только при известной
полной дате, иначе `null`.

| Доказательство | event_year | event_month | event_day | date_precision |
|---|---:|---:|---:|---|
| 17 de noviembre, без года публикации | null | 11 | 17 | month_day |
| noviembre de 2026 | 2026 | 11 | null | month |
| noviembre | null | 11 | null | month_only |
| 17 de noviembre de 2026 | 2026 | 11 | 17 | day |

Поддержаны испанские и сербские названия месяцев. Нельзя подставлять год из URL,
периода поиска или текущей даты; нельзя заменять неизвестный день первым числом.
Относительное «этот вторник» без даты публикации не устанавливает даже месяц и
по-прежнему отклоняется. Доказательства места, цитаты и даты по-прежнему проверяются.
Для неполной даты `started_at=null`, `temporal_class=unknown`. Старые ответы с выдуманным
полным годом могут быть понижены до подтверждённой неполной даты при перевалидации.
Исторические файлы не изменяются.

Gold сохраняет компоненты из Silver; карты показывают частичную дату с `????`/`??`.
Сравнение моделей учитывает компоненты и точность. В Neon компоненты остаются в JSON
payload, существующий `event_date date` допускает NULL. Миграция 006 добавляет
`silver.daily_eligible_mentions` (только полные даты) и `silver.partial_date_mentions`.
Для дневных агрегатов использовать первый view или фильтр `event_date IS NOT NULL`.

Проверка без API на 19 ранее отклонённых упоминаниях запуска
`20261125T114744005701Z_1af474cf` восстановила 8: семь с month_day, одно с month.
Это не проверка географической принадлежности или уникальности происшествий.
## Причина нерелевантности (prompt v15 / validation v13)

Ответ LLM и Silver JSON страницы содержат `relevance_reason`:

- `outside_city`: события за пределами выбранного города;
- `aggregate_statistics`: агрегированная статистика без отдельного инцидента;
- `non_event_content`: игры, фильмы, реклама и другие материалы без подходящего события;
- `other_not_relevant`: другая причина.

Для `extracted` и `insufficient_evidence` поле равно `null`. Недостаток доказательств
даты/места не должен превращаться в `not_relevant`. Поле сохраняется также в
`events.jsonl` и LangSmith; `manifest.json` содержит `relevance_reason_counts`.
Для длинной статьи с разными причинами в нерелевантных фрагментах результат —
`other_not_relevant`. Старые ответы без поля читаются с `null`, причина не выдумывается.
Новая версия промпта требует нового LLM-ответа; локальная перевалидация старого ответа
не добавит отсутствующую причину.

### Примеры `not_relevant` из Brave Silver

Метки ниже взяты из прогона CDMX за 1–8 июня 2026 года
(`20261127T080209584773Z_286fd7c2`).

- `outside_city` — сообщение о задержаниях и пострадавших полицейских в
  Уискилукане, штат Мехико. [Heraldo del Estado de México](https://hgrupoeditorial.com/disturbios-en-conalep-huixquilucan-dejan-detenidos-y-policias-lesionados)
- `aggregate_statistics` — обзор вымогательства и его экономических последствий
  в Мексике. [Sin Más](https://sinmas.org/post/el-cobro-de-piso-en-m%C3%A9xico-extorsi%C3%B3n-crisis-econ%C3%B3mica-y-afectaciones-a-la-canasta-b%C3%A1sica)
- `non_event_content` — юридический справочник о встречающемся в поиске термине
  «похищение с целью вымогательства». [Grimaldi & Briganti](https://grimaldibriganti.com/guias/secuestro-extorsivo)
- `other_not_relevant` — анонс планируемого шествия и перекрытий в CDMX на 11 июня.
  Это сохранённая метка модели для этой публикации. [El Universal](https://eluniversal.com.mx/nacion/alistan-mega-marcha-para-inauguracion-del-mundial-en-cdmx-este-11-de-junio-conoce-los-detalles-y-cierres-viales)

## Исправления по ревью LangSmith (validation v14)

- При понижении полной даты до подтверждённой неполной неизвестные компоненты
  удаляются, а не становятся причиной повторного отказа. Исходные значения остаются
  в `original_event_date` и `original_date_components`; противоречия известному
  месяцу/дню по-прежнему отклоняются. Поддержано испанское `15 septiembre` без `de`.
- Испанские доказательства задержания включают `aprehensión`, `aprehendido`,
  `aprehendió`, `reaprehendieron`; стрельбы — `herido de bala`, `abrió/abriera fuego`,
  `acribillan`. Это лексическая проверка цитаты, не независимая проверка события.
- В `events.jsonl`, JSON страницы и LangSmith добавлен `failure_kind`:
  `validation_partial`, `validation_only`, `content_filter`, `technical`, `none`.
  Страница с принятыми и отклонёнными упоминаниями сохраняет предупреждения и
  счётчики, но не помечается ошибкой trace. Полностью отклонённая остаётся ошибкой.
  Content filter отделён от сбоев API/сети; manifest содержит `page_failure_counts`.
  Для всего run приоритет: technical, content_filter, validation_only, none.
- Правила фильтрации относительных дат без публикационного контекста и проверки
  доказательств остаются в силе. Новых LLM-запросов при исправлении кода не выполнялось.

## Доработки после batch 20261125T123437 (prompt v16 / validation v15)

- В LangSmith проверен точный финальный trace
  `01a212b3-6555-7c89-a964-af685cbbb2c4`: 26 страниц, один content filter,
  шесть validation_only, одна validation_partial; новых сетевых сбоев в нём нет.
- Поддержаны испанские диапазоны в одном месяце (`13 al 15 de noviembre`) и
  перечисления (`14 y 16 de noviembre`). Для перечисления промежуточный день
  не считается подтверждённым. Промпт запрашивает одну запись с начальным днём
  и полным диапазоном в date_evidence; старые ответы с днём внутри диапазона
  могут быть приняты. Автоматического размножения на ежедневные инциденты нет.
- `insufficient_evidence` с непустым mentions больше не теряет весь ответ:
  каждое упоминание валидируется; сохраняются original_status/envelope_warnings.
  `not_relevant` с mentions по-прежнему считается противоречием. Для пустого
  extracted статус нормализуется в insufficient_evidence. Нового LLM-запроса нет.
- Компоненты даты и точность нормализуются по доказательству даже при исходном
  event_date=null. Неподтверждённые части удаляются, исходные значения сохраняются;
  противоречащие доказательству известные месяц/день не исправляются догадкой.
  Строковый литерал `"null"` приводится к JSON null с предупреждением.
- `place_outside_city` отклоняет явно названные внешние муниципалитеты из небольшого
  списка (включая Ecatepec). Проверяется только place_text конкретного упоминания,
  не весь текст статьи; учитываются исключения для названий улиц. Это не полная
  географическая верификация и не заменяет геокодинг. Поиск Bronze не изменён.
- Дополнен испанский признак задержания: `detener`. Content filter не обходится.

Офлайн-проверка 329 stop-ответов последнего batch дала 227 принятых упоминаний
против 201: восстановлено 29, исключено 3 события из Ecatepec. Остальные 11 страниц
были заблокированы content filter и не могли быть перепроверены по полному ответу.
Это оценка валидации сохранённых ответов, не новый Silver run и не оценка точности.
Исходные run-каталоги не менялись. Точные детали — в
`data/news_feed_aggregation/reports/silver_batch_review/20261125T123437242015Z_1aefd99a/offline_followup.json`.

## Афиши и качество источника (prompt v17 / source_quality_v1)

После проверки LangSmith подтверждены успешные, но неверные классификации:
Chilango с несколькими локальными мероприятиями и ESPN с общей лентой вместо
целевого player-контента получили not_relevant/non_event_content без ошибок API.

До LLM выполняется офлайн-проверка источника:

- Пустой текст, подтверждённая общая лента ESPN/watch и один лишь шаблон SACS
  получают `status=insufficient_evidence`, `relevance_reason=null`,
  `failure_kind=source_incomplete`, `llm_skipped=true`. Повторных запросов Extract
  или обхода доступа нет. Неполный источник сохраняет run partial.
- Это узкие эвристики по наблюдавшимся сбоям, а не блокировка доменов: страница
  ESPN с содержательной транскрипцией или данными целевого события допускается.
  Отсутствие срабатывания не доказывает полноту текста.
- Для календарей/афиш промпт требует проверить каждый пункт и извлечь локальные
  ярмарки, концерты, публичные фестивали. Внешние события исключаются отдельно.
  Related-story ссылки и навигация не являются доказательствами события.
- Если распознанный календарь всё же получил not_relevant, сохраняются
  `review_required=true`, `review_reason=event_calendar_classified_not_relevant` и
  `failure_kind=review_required`. Никакие упоминания автоматически не добавляются.
- Обычное открытие ресторана/реклама бронирования не считается автоматически
  массовым мероприятием: нужно описанное публичное собрание/выступление/ярмарка.
  Релевантная криминальная тема без даты/места — insufficient_evidence.

`source_quality`, `source_quality_reason`, `source_content_kind`, `llm_skipped`,
`review_required` видны в JSON страницы, events.jsonl и LangSmith. Manifest содержит
`source_quality_counts`, `source_quality_reason_counts`, `n_llm_skipped`,
`n_review_required`. Source quality version участвует в совпадении run-кеша.

Проверка сохранённого batch из 340 страниц выявила 39 неполных источников:
38 общих ESPN-лент и один шаблон Posta. Из них 35 ранее были not_relevant, четыре —
insufficient_evidence; принятые упоминания эта проверка не затронула. Афиша Chilango
попадает под review-сигнал. Улучшение ответа LLM на неё ещё не проверялось: платных
запросов при подготовке фикса не было, старые Silver-каталоги не менялись.

## Исправления пропусков batch 20261125T134043 (prompt v18 / validation v16 / source_quality_v2)

- Из date_evidence/time_evidence удаляется только добавленная внешняя пара кавычек,
  если оставшийся текст целиком непрерывно встречается в источнике после нормализации
  типографики. Склейки, многоточия и новые слова по-прежнему не допускаются. Исходное
  доказательство сохраняется в original_date_evidence/original_time_evidence.
- Испанский парсер поддерживает списки `5, 6 y 7 de noviembre` и диапазоны с повтором
  месяца `3 de octubre ... hasta el 25 de octubre`. День проверяется на принадлежность
  списку/диапазону; отсутствующий год не подставляется. Межмесячные диапазоны не
  преобразуются в однодневное событие автоматически.
- Промпт различает отдельные даты концертов (отдельные упоминания) и непрерывный
  фестиваль (одна запись с начальной датой), требует непрерывных доказательств без
  добавленных кавычек и проверки исторических эпизодов. Короткое сообщение о
  блокировке с датой и широким местом также относится к mass_event.
- Распознаются программы с несколькими датированными строками. Review-сигналы
  включают частично отклонённые афиши, меньше извлечений, чем потенциальных пунктов,
  и not_relevant при явном упоминании локального датированного инцидента.
  `calendar_items_hint` — эвристика, не число доказанных событий; возможны ложные
  сигналы из-за внешних/неполных пунктов. `review_reasons` сохраняется в JSON,
  events.jsonl и LangSmith. Сигналы не добавляют события и не заменяют валидацию.

На 292 сохранённых stop-ответах (ещё 39 страниц пропущены по качеству и 9 заблокированы
content filter) восстановлено 10 упоминаний: восемь Mariachi, одно Aitana, одна Feria
del Mole. Принято 225 вместо 215, ранее принятых упоминаний не потеряно. Проверка
не обращалась к API, не создавала новый Silver run и не изменяла старые снимки.
Точность/полнота нового LLM-прогона этими счётчиками не доказана.



## Интерактивная карта City Crime Radar

Сборку, проверку мобильной версии и публикацию на сервере см. в
[инструкции по деплою City Crime Radar](deployment.md#5-повторить-релиз-адаптивной-карты-от-27-ноября-2026).

Отдельный exporter webapp создаёт автономный HTML с локальной OSM-геометрией,
панорамированием, масштабированием и карточкой при наведении/нажатии.
Категории mass_event, protest_blockade и transport_strike исключены; отображаются
только geocoded. Поисковые протесты/забастовки в текущей таксономии дают mass_event.

Из корня репозитория откройте уже собранную карту Мехико с английскими карточками
(macOS):

```bash
uv run open data/news_feed_aggregation/maps/mexico_city/20261126T155049629200Z_6d4c4654_interactive_en/index.html
```

Чтобы пересобрать карту с тем же Gold-манифестом и локальной OSM-подложкой,
укажите новый каталог `--out`. В чистом клоне входные файлы нужно подключить
отдельно: `data/news_feed_aggregation/maps/inputs/` не хранится в Git.
Для карты Мехико положите туда `mexico_city_districts.json` (границы районов)
или укажите путь к нему через `--districts`:

```bash
uv run -m pipelines.news_feed_aggregation.webapp.build_news_interactive \
  --city mexico_city \
  --batch-manifest data/news_feed_aggregation/gold_batches/mexico_city/20261126T155049629200Z_6d4c4654/manifest.json \
  --basemap data/news_feed_aggregation/maps/basemaps/geofabrik_interactive_cdmx_v2.json \
  --out data/news_feed_aggregation/maps/mexico_city/20261126T155049629200Z_6d4c4654_interactive_en_v2
```

Откройте `index.html` в каталоге `--out`. Сервер, интернет, токены и внешние
JS-библиотеки при просмотре не нужны. По умолчанию карточки на английском:
проверенные переводы и пересказы цитат лежат в
`data/news_feed_aggregation/maps/inputs/news_descriptions_en.json` (ключ — исходная цитата). Для нового пакета
неизвестные цитаты нужно перевести и добавить туда либо передать свой JSON через
--translations. Exporter не вызывает LLM и останавливается при отсутствии перевода.
Чтобы собрать HTML без перевода, добавьте `--source-quotes`: в карточках будут
исходные цитаты. `summary.json` содержит `precision_counts`, в том числе число
упоминаний с точностью `district` и `neighbourhood`.
Топонимы сохранены в исходном написании; дата и точность показаны отдельно.
В одной точке карточка перечисляет все mentions, включая повторные публикации;
это не дедупликация происшествий. Подложка должна покрывать точки нового пакета.


## Геоконтекст: prompt v23

В промпты Мехико и Белграда добавлены правила по результатам аудита Gold
20261126T090956476838Z_5bf5de06: сохранять в непрерывной location_evidence и
place_text адрес/номер, перекрёсток, колонию, alcaldía и ориентиры одного события.
Не подменять место происшествия офисом полиции, офисом Infonavit, ближайшим
ориентиром или произвольным рестораном. Alcaldía — district, colonia —
neighbourhood; явный адрес жилого комплекса имеет приоритет над institution.
Слова «рядом/снаружи» требуют near, относительный участок не превращается в точный
перекрёсток, Puebla исключается из Мехико. Новые поля в structured schema не добавлены.

Промпт выполняется в Silver. Поэтому повторять только geocode_batch после изменения
промпта недостаточно: он прочитает прежние геосущности. Сначала запустить Silver
с тем же Bronze batch manifest (новый prompt hash создаст новую версию), затем
готовую команду Gold из его вывода. Bronze повторять не нужно.

После следующего Gold проверить прежние кейсы: Santa Fe (assault), Ermita
(homicide/shooting), Venustiano Carranza (rape), Reforma/Morelos (looting),
Tamaulipas 1110/Infonavit и Puebla. Этот промпт не подключает полигоны alcaldía
и не меняет правила ранжирования геокодера: часть needs_review/ambiguous может
корректно сохраниться.


### Находки аудита геокодинга от 26 ноября 2026

Проверен Gold batch `20261126T090956476838Z_5bf5de06`; кейсы сопоставлены с
LangSmith по `query_id` и `source_silver_run_id`. Подробные артефакты:
[отчёт](../../../data/news_feed_aggregation/reports/geocode_batch_review/20261126T090956476838Z_5bf5de06/report.md),
[кейсы и кандидаты](../../../data/news_feed_aggregation/reports/geocode_batch_review/20261126T090956476838Z_5bf5de06/crime_cases.json).

В проверенных provider spans Google ответил `status=ok` и вернул кандидатов.
`needs_review` / `ambiguous` выставлены последующим сопоставлением. Это не сбой
API и не повод автоматически повторять запрос. Provider span хранит технический
результат и число кандидатов; окончательный статус и `review_reasons` нужно читать
в Gold `places.jsonl`. Успешный trace не доказывает правильность координаты.

| Кейс | Причина / наблюдение | Изменено в prompt v23 | Что ещё требуется проверить или реализовать |
|---|---|---|---|
| Assault, Lomas de Santa Fe | Два кандидата с сильным совпадением имени → multiple_matches | Сохранять все явно указанные административные уточнения; не угадывать отсутствующий район | Проверить административную принадлежность и геометрию обоих кандидатов. Без основания не выбирать первый. |
| Homicide / shooting, Calzada Ermita | Два варианта улицы, name overlap 0.5; Ampliación Ricardo Flores Magón и Atlalilco остались в evidence | Не сокращать place_text/evidence до названия улицы; сохранять колонию и ориентир | Проверить, попали ли уточнения в реальный запрос провайдера и ранжирование. Снижение порога совпадения само по себе небезопасно. |
| Rape, спортивная школа Venustiano Carranza | Школа не названа, alcaldía ошибочно обозначена neighbourhood; source_district_unconfirmed | Использовать district для alcaldía, сохранять грубую локацию без выдуманной школы | Подтвердить нужную административную территорию; не принимать Ampliación Venustiano Carranza только из-за похожего имени. |
| Looting, Reforma после Morelos | Относительный участок, магазин не назван → generic_or_relative_location | Сохранять «после Morelos», не превращать в точный перекрёсток или магазин | Для отображения нужен отдельный контракт приблизительного участка/зоны. Центр всей Reforma не является местом происшествия. |
| Shooting, Tamaulipas 1110 / unidad Infonavit | Поиск institution вернул офисы Infonavit вместо жилого комплекса | Явный адрес и номер имеют приоритет: place_type=address, адрес в address_text | После нового Silver проверить тип запроса и совпадение улицы/номера. Если контекст всё ещё теряется, доработать планировщик запросов. |
| Shooting, Puebla / Lomas de Angelópolis III | Внешний город прошёл Silver; кандидат — общий центр Ciudad de México | Исключать явно внешние события, не подменять город целевым | Добавить/расширить детерминированную проверку внешнего геоконтекста. Один промпт не гарантирует исключение. |
| Shooting, Peñón × Tenochtitlán / Morelos | Перекрёсток найден, но район не подтверждён | Основной объект — две пересекающиеся улицы, colonia остаётся в evidence, alcaldía — в district | Проверить принадлежность Cuauhtémoc по компонентам/верифицированным границам. |
| Shooting, «снаружи FGR» | Несколько отделений; relation=at при относительном месте → multiple_matches | Слова «снаружи/рядом» требуют near относительно ориентира | Уточнить отделение только по источнику; не ставить событие внутри выбранного офиса. |
| Organised crime, Centro Histórico | Единственное принятое упоминание уже geocoded | Исправление этого кейса не требуется | Не путать отсутствие других Silver-извлечений с неуспешным геокодингом. |

**Административные границы.** Для Venustiano Carranza, Del Valle Centro / Benito
Juárez, Peñón × Tenochtitlán / Cuauhtémoc, Tlatilco / Azcapotzalco и Las Águilas /
Álvaro Obregón зафиксирован `source_district_unconfirmed`; в administrative_membership
стоит `unverified`, reason=`no_alcaldia_boundaries`. Провайдер не дал достаточного
подтверждения района, а полигональная проверка не была подключена. Нужно подготовить
проверенные границы alcaldía и передать их через `geocode_batch --boundaries` в
формате, описанном в разделе «Проверенные полигоны». Полигональная принадлежность
сама по себе не подтверждает имя POI или точный участок улицы; представительные
точки длинных улиц/районов нельзя использовать как доказательство их полной
административной принадлежности.

**Граница изменений.** Сейчас внесены инструкции prompt v23 для обоих городов.
Structured schema, ранжирование кандидатов, проверка полигонов и географический
guard этим изменением не обновлены. Эффект инструкций ещё не измерен новым
прогоном; рост числа geocoded без проверки конкретных кандидатов не считается
подтверждением улучшения.

**Порядок повторной проверки:** новый Silver из закреплённого Bronze batch →
Gold по новому Silver batch manifest → сопоставление прежних кейсов по URL,
цитате, типу и месту. Сравнивать также исчезнувшие/отклонённые mentions, исходную
geo_entity, фактический запрос и кандидатов, precision, relation и review_reasons.
Puebla должен исчезнуть из локальных событий, Infonavit должен проверяться как
адрес, а неоднозначные Santa Fe / FGR могут обоснованно остаться в review.
После этого пересобрать карту по новому Gold manifest; для новых цитат обновить
английские описания. Старые snapshots и результаты аудита не перезаписывать.


### Исправление потерь после v23: prompt v24 / validation v23

Сравнение одинаковых 307 исходных страниц показало 59 → 47 mentions:
на страницах с сокращением потеряно 22, на страницах с ростом добавилось 10.
Это изменения извлечения Silver, не отказы геокодинга. Новый промпт перезапускает
полную классификацию/извлечение; отдельный этап изменения только геосущностей
пока не реализован.

Исправлено:

- place_text — короткий непрерывный дословный anchor. Полный контекст (колония,
  район, номер, ориентир) хранится в location_evidence и существующих geo_entity
  полях. Промпт больше не требует склеить разнесённые части предложения в place_text.
- Если модель всё же переписала place_text, валидатор может восстановить его из
  place_name только при проверенной непрерывной evidence в источнике и дословном
  вхождении anchor в источник и evidence, а также связи anchor с исходным place_text.
  Исходное значение сохраняется в original_place_text, предупреждение —
  place_text_recovered_from_verbatim_geo_anchor. Произвольная нечёткая география
  не принимается; остальные проверки дат/типов/свежести продолжают действовать.
- Промпт требует просмотреть все отдельные пункты программы и инциденты, а не
  останавливаться на заголовке или первых двух событиях. Эффект на полноту требует
  нового LLM-прогона; пропущенные моделью события локальная проверка не восстановит.
- В запрос адреса/улицы/перекрёстка добавляется явно названная colonia/barrio из
  evidence. Название основного объекта остаётся отдельным для проверки кандидатов.
- Жилой объект типа unidad Infonavit с явным адресом/номером ищется как address,
  а не офис institution. Идентификация обычных именованных учреждений сохранена.
- Отношение near нормализуется по словам «рядом/снаружи» непосредственно перед
  названием основного ориентира. Упоминание метро рядом с улицей не делает саму
  улицу относительным ориентиром. Puebla в явном city/state отклоняется для CDMX.

Версии Gold обновлены: google_geocoding_gold_v9 / geoapify_geocoding_gold_v7.
Старые подходящие runs не подменяются новыми; кэш учитывает версию.
Границы alcaldía этим изменением не подключены. Неоднозначные Santa Fe/FGR
могут остаться в review. Content filter не устранён этими изменениями.

Проверка сохранённых stop-ответов v23 без API приняла 50 вместо 47 mentions,
включая shooting/Ermita. Это проверка валидатора, не результат нового prompt v24
и не оценка фактической точности. Отчёт:
[v24_fix_offline_check.json](../../../data/news_feed_aggregation/reports/geocode_batch_review/20261126T094821273571Z_66169a65/v24_fix_offline_check.json).
Исходные snapshots не менялись.

Для нового полного прогона: LLM с исходным --bronze-batch-manifest → готовая
команда geocode_batch с новым --silver-batch-manifest → аудит прежних кейсов.
Не использовать --revalidate-only для проверки нового промпта; Bronze повторять
не требуется. --force не нужен при новых версиях/хэшах, но допустим для явно
принудительного повторения API-вызовов.


### Исследование Geoapify API (26 ноября 2026)

[План улучшения геопоиска](geoapify_research.md): официальные источники,
сопоставление с текущим адаптером, typed/structured search, ограниченные fallback,
проверка точности, административные границы, POI и локальные перекрёстки из OSM.
Это исследование и план; API-код и данные не изменены, новые платные запросы
не выполнялись. Сравнение планируется на закреплённых 52 Silver mentions.


### Geoapify v8: поиск по типу и ограниченные повторы

Реализован P0 из [исследования](geoapify_research.md). Версия
`geoapify_geocoding_gold_v8`; Silver и Google-запросы не менялись.

- street → structured street/city/country с type=street; address → street и
  housenumber, если номер надёжно выделен из строки; именованный POI → name/city
  с type=amenity; административная территория → text с type=locality.
- Structured-параметры не смешиваются с text. Из контекста удаляются повторные
  компоненты. Фильтр countrycode+rect и proximity сохраняются во всех вариантах.
- Если первый ответ пустой, имеет неверный тип, слабую confidence или неподходящее
  имя, выполняются дополнительные варианты с контекстом и коротким anchor.
  Максимум 3 различных поисковых варианта на сущность, каждый с прежними максимум
  3 HTTP-попытками при временных ошибках. Следовательно, реальных запросов и времени
  может стать больше; это ограниченный поиск кандидатов, не бесплатная перевалидация.
- Кандидаты объединяются по provider_id, сохраняются исходные rank и совместимость
  типа. Общая confidence и street/building confidence, когда они доступны,
  используются совместно. Несовместимый тип не может стать geocoded;
  если все кандидаты несовместимы, причина provider_type_mismatch.
- attempt log сохраняет стратегию, параметры без apiKey, HTTP-код, latency и число
  кандидатов в `<query_id>.response.json`. LangSmith span показывает n_attempts
  и суммарное число объединённых кандидатов. Сырые URL с ключом не сохраняются.

Этот релиз не реализует Places API, загрузку административных полигонов и поиск
перекрёстков по локальному OSM-графу. Обычный street-ответ Geoapify не доказывает
точный перекрёсток: такой случай остаётся review. Разные provider_id одноимённых
дорожных сегментов не объединяются без проверки геометрии. Неизвестный киоск или
школа не превращаются в конкретный POI только из-за похожего имени.

Для повторного Geoapify использовать тот же закреплённый Silver:

```bash
uv run --extra observability -m pipelines.news_feed_aggregation.geocode_batch \
  --city mexico_city --provider geoapify \
  --silver-batch-manifest data/news_feed_aggregation/silver_batches/mexico_city/20261126T105256061863Z_b3f01dc4/manifest.json
```

Новый provider version создаёт новые Gold runs; --force не нужен. Bronze и LLM
не запускать повторно для этого сравнения. По завершении проверить прежние кейсы
и число ошибочно принятых объектов, а не только рост geocoded.


## Предварительный поиск OSM перед Google

Опциональный `--osm-index` включает локальные подсказки Google из закреплённого
Geofabrik PBF. Индекс SQLite содержит имена и явные OSM aliases, дорожные узлы,
геометрию именованных объектов и административных территорий. Это отдельный индекс,
не кэш рисунка карты. Pyosmium требуется только при построении; для поиска — нет.

```bash
# Один раз построить индекс из уже скачанного PBF Мексики.
uv run --with osmium==4.3.2 -m pipelines.news_feed_aggregation.osm_prefilter \
  --city mexico_city \
  --pbf data/news_feed_aggregation/basemaps/geofabrik/mexico/20261126T052238079708Z/mexico.osm.pbf \
  --out data/news_feed_aggregation/osm/mexico_city/geofabrik_20261124_v1.sqlite

# Затем Google на тех же 52 Silver mentions с предварительным OSM-поиском.
uv run --extra observability -m pipelines.news_feed_aggregation.geocode_batch \
  --city mexico_city --provider google \
  --silver-batch-manifest data/news_feed_aggregation/silver_batches/mexico_city/20261126T105256061863Z_b3f01dc4/manifest.json \
  --osm-index data/news_feed_aggregation/osm/mexico_city/geofabrik_20261124_v1.sqlite
```

Если индекс уже построен, первую команду не повторять: существующий файл не
перезаписывается. Для другого PBF/версии использовать новый --out. Индекс содержит
SHA-256 исходного PBF, город, bbox и версию. Отдельный SHA-256 SQLite и версия OSM
подсказок участвуют в Gold input fingerprint; индекс нельзя изменять во время batch.
Без --osm-index сохранён обычный Google-путь и прежняя семантика кэша.
Для одного Silver параметр поддерживается также в `geocode --provider google`.
Geoapify этим флагом пока не обогащается.

Условия применения подсказки:

- Имя/явный OSM alias должно совпасть после ограниченной нормализации, без общего
  нечёткого поиска. Если район указан в Silver, требуется единственный подходящий
  административный полигон; кандидат должен целиком помещаться в нём.
- Для улицы допускается одна связная компонента одноимённых дорожных сегментов.
  Несвязанные дороги не объединяются. Для перекрёстка требуется ровно один общий
  OSM node двух именованных улиц; геометрического пересечения линий недостаточно.
- Park не заменяется POI вроде кафе/зоны питания. Адреса с номером пока не получают
  подсказку без подтверждения здания. Более 100 кандидатов или слишком широкий
  охват означают отказ от уточнения, а не выбор первого результата.

Подсказка уточняет название и spatial bias/bounds Google. Для Places используется
локальное смещение 1500 м; для Geocoding — суженные bounds. Это не жёсткое
ограничение Google и не факт из новости. Если уточнённый ответ не принят,
выполняется один обычный Google-запрос, кандидаты объединяются для прежних проверок.
Если принятая Google-точка вне охвата однозначной подсказки, запись получает
needs_review с причиной osm_google_location_conflict. Нахождение внутри охвата
также не доказывает точность события.

В Gold и `<query_id>.response.json` сохраняется `osm_prefilter`: source index hash,
кандидаты, причина применения/отказа, query, center/bbox, fallback status и
совместимость Google-точки с охватом. Исходные place_text, geo_entity, тип события
и дата из Silver не переписываются. Геометрия OSM не подменяет результат Google.
При отсутствии однозначного кандидата выполняется обычный запрос. Поиск может
потребовать до двух Google-запросов вместо одного; измерять цену отдельно.

Ожидаемый эффект проверять на фиксированном Silver: Google без OSM против Google
с OSM, с ручной проверкой расхождений и ложных принятий. Автоматически считать
все подсказки корректными или поднимать ambiguous до geocoded нельзя.


Первый локальный индекс уже построен: geofabrik_20261124_v1.sqlite,
49626 POI, 212097 дорожных объектов, 602 административных объекта в bbox.
На закреплённом Silver из 52 mentions офлайн найдено 13 однозначных подсказок,
все для mass_event; криминальные случаи остаются unresolved. Это проверка
OSM-кандидатов, не улучшение ответа Google: платный Google-прогон не выполнялся.
[Подсказки и причины отказа](../../../data/news_feed_aggregation/reports/osm_prefilter/mexico_city/v1/offline_hints.json).
Индексирование использует C++ KeyFilter(name) до Python callbacks; координаты
неименованных дорожных узлов всё равно доступны для проверки общих узлов.
