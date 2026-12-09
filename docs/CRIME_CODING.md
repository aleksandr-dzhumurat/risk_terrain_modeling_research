# Извлечение событий из новостей Мехико

Эта инструкция относится к [`pipelines.news_feed_aggregation`](../pipelines/news_feed_aggregation/docs/README.md) с `--city mexico_city`. **Bronze** сохраняет поисковую выдачу. **Silver** при обогащении получает текст статьи, извлекает с помощью LLM тип, дату и место события и сверяет их с текстом. **Gold** геокодирует принятые упоминания; для аудита извлечения он не нужен.

## 1. Запустить Bronze и Silver

Выполняйте команды из корня репозитория. Для Tavily задайте `TAVILY_API_KEY` в `.env`. Для Azure OpenAI задайте `OPENAI_API_KEY`, `OPENAI_API_BASE` и `AZURE_OPENAI_LOW_RESORCE_DEPLOYMENT` (имя переменной именно такое). Другие варианты подключения описаны в [README пайплайна](../pipelines/news_feed_aggregation/docs/README.md#подключение-llm).

Один период сбора:

```bash
uv run -m pipelines.news_feed_aggregation.collect --city mexico_city --depth 7
uv run -m pipelines.news_feed_aggregation.llm --city mexico_city \
  --bronze-run "$BRONZE_RUN"
```

В `BRONZE_RUN` укажите каталог Bronze, напечатанный первой командой. Для обработки целого пакета укажите путь к его манифесту вместо каталога одного запуска:

```bash
uv run -m pipelines.news_feed_aggregation.llm --city mexico_city \
  --bronze-batch-manifest "$BRONZE_BATCH_MANIFEST"
```

См. [как создать Bronze batch manifest](../pipelines/news_feed_aggregation/docs/README.md#от-исторического-bronze-до-карты-всего-пакета). Если результаты Silver уже сохранены, для просмотра файлов запускать сбор или LLM повторно не нужно.

## 2. Промпт и схема ответа модели

- Системный промпт: [`pipelines/news_feed_aggregation/prompts/mexico_city.txt`](../pipelines/news_feed_aggregation/prompts/mexico_city.txt). Точная версия промпта конкретного запуска сохраняется в `prompt.txt` рядом с его артефактами.
- Полная схема ответа: [`SCHEMA` в `extraction_schema.py`](../pipelines/news_feed_aggregation/extraction_schema.py). В корне ответа — `status`, `relevance_reason`, `insufficient_evidence_reason` и `mentions[]`. Упоминание включает `event_type`, поля даты и её точности, `place_text`, `quote`, `date_evidence`, `time_evidence` и `geo_entity`. Схема ответа модели не является схемой сохранённого `mentions.jsonl`.
- [Статья 03](../pipelines/news_feed_aggregation/docs/article_03_llm_validation.md#контракт-извлечения-в-silver) показывает формат запроса, пример ответа для Parque México и порядок валидации. Дата публикации (`published_date`) — метаданные; она не заменяет дату события (`event_date`). Соответствие JSON Schema не гарантирует, что исходный текст подтверждает извлечённые поля.

## 3. Файлы Silver: статья → ответ LLM → принятое упоминание

Файлы одного запуска лежат в `data/news_feed_aggregation/silver/mexico_city/<run_id>/`. Начните со строки в `mentions.jsonl`, возьмите её `page_id` и откройте файлы с тем же идентификатором **в том же каталоге**.

| Файл | Что в нём хранится |
| --- | --- |
| `<page_id>.enrichment.json` | Артефакт Tavily Extract; при успешном обогащении исходный текст статьи находится в `article.raw_content`. |
| `<page_id>.source.txt` | Нормализованный текст, на котором работают модель и валидатор. Это может быть поисковый фрагмент, если полного текста нет. |
| `<page_id>.response.json` | Ответ LLM до локальной валидации. Поле `text` содержит ответ в виде JSON-строки. Файл может отсутствовать, если модель не вызывалась или ответ не был получен. |
| `<page_id>.json` | Результат обработки страницы: `status`, `text_kind`, принятые `mentions` и, если есть, `rejected_mentions` с причинами отклонения. |
| `mentions.jsonl` | Одна строка на **принятое упоминание**, не на статью. Несколько строк одной страницы различаются по `mention_index`. Здесь же сохраняются URL, тип, дата, место и подтверждающие фрагменты. |

Для проверки изменений сравните распарсенный `text` из `.response.json` с `mentions` и `rejected_mentions` в `<page_id>.json`. Статья может дать несколько упоминаний или ни одного; принятые строки не дедуплицируются по происшествию. См. [схемы данных и сквозные ключи](../pipelines/news_feed_aggregation/docs/article_02_medallion.md#схемы-данных-и-сквозные-ключи).

## 4. Пример: пакет Мехико от 8 декабря 2026 года

- [Silver batch `20261208T145938301093Z_046c1325`](../data/news_feed_aggregation/silver_batches/mexico_city/20261208T145938301093Z_046c1325/manifest.json): `runs[].silver_manifest` указывает на каталог запуска через его `manifest.json`, а `runs[].mentions_jsonl` — на файл принятых упоминаний. В этом пакете 13 запусков Silver.
- [Gold batch `20261208T151523568671Z_d06b2985`](../data/news_feed_aggregation/gold_batches/mexico_city/20261208T151523568671Z_d06b2985/manifest.json): поле `source_silver_batch.manifest` указывает на тот же Silver batch. `runs[].places_jsonl` содержит пути к файлам геокодирования.

Единого файла «статья → упоминания» на весь пакет нет. Для аудита или выгрузки обходите `runs[].mentions_jsonl` и подбирайте файлы по `page_id` внутри каждого запуска. Например, [строка 2 файла `mentions.jsonl`](../data/news_feed_aggregation/silver/mexico_city/20261208T150300296395Z_8a59727a/mentions.jsonl#L2) связана с [обогащённым текстом](../data/news_feed_aggregation/silver/mexico_city/20261208T150300296395Z_8a59727a/d7e9af52775b415d072395bcde9cd687981e3d3ecc8d9c2868d3aaf5b217b4c6.enrichment.json), [текстом для модели](../data/news_feed_aggregation/silver/mexico_city/20261208T150300296395Z_8a59727a/d7e9af52775b415d072395bcde9cd687981e3d3ecc8d9c2868d3aaf5b217b4c6.source.txt) и [ответом LLM](../data/news_feed_aggregation/silver/mexico_city/20261208T150300296395Z_8a59727a/d7e9af52775b415d072395bcde9cd687981e3d3ecc8d9c2868d3aaf5b217b4c6.response.json).

Ссылки на `data/` ведут на локальные артефакты, которых может не быть в чистом клоне. Манифесты содержат абсолютные пути; при переносе см. [контракт batch manifest](../pipelines/news_feed_aggregation/docs/README.md#контракты-batch-manifest-и-неизменяемость-входа).

## 5. Тестовый набор для Silver

Для скоринга по полным текстам используйте [набор из последней выгрузки Neon](../data/news_feed_aggregation/test_datasets/mexico_city/20261208T145938301093Z_046c1325_full_text/manifest.json). Его источник — [Neon Bronze `20261208T132324795479Z_73064409`](../data/news_feed_aggregation/neon_exports/mexico_city/20261208T132324795479Z_73064409/manifest.json), обработанный в Silver batch `20261208T145938301093Z_046c1325`. Из 166 парных примеров у 61 текст пришёл из Neon (`result.raw_content` в Bronze `results.jsonl`), у 105 он получен позже через Tavily Extract (`article.raw_content` в Silver `<page_id>.enrichment.json`). Сохранённый текст, поданный модели, лежит в `llm_extraction.jsonl` → `input.source_text`.

Два JSONL-файла сопоставляются по `case_id`:

| Файл | `input` | `expected` |
| --- | --- | --- |
| `llm_extraction.jsonl` | JSON пользовательского сообщения, включая `source_text`. Системный промпт находится в `prompt_file` относительно каталога набора. | Сохранённый ответ LLM до проверки. |
| `page_validation.jsonl` | Аргументы `extract.validate`, включая ответ LLM, исходный текст и контекст дат. | Сохранённые решения валидатора: статус, принятые и отклонённые упоминания, предупреждения. |

Это регрессионный набор, а не ручная разметка для оценки точности. `excluded_pages.jsonl` перечисляет 30 страниц, для которых доступен только поисковый фрагмент, и пять страниц без полного ответа из-за `content_filter`. [Исходный набор из 196 парных примеров](../data/news_feed_aggregation/test_datasets/mexico_city/20261208T145938301093Z_046c1325/manifest.json) по-прежнему доступен для тестов на всех типах текста. При сравнении результатов валидатора порядок предупреждений не учитывается.

`score-extraction` сравнивает буквальные значения по полям внутри каждой статьи и учитывает повторы. Он удаляет пробельные символы и приводит строки к Unicode NFC, но не меняет написание, алфавит, регистр или словоформу. `null` и поля верхнего уровня (`status` и причины) не оцениваются. Метрики показывают согласие с сохранёнными ответами GPT, а не точность по ручной разметке. Скорер не проверяет, принадлежат ли совпавшие поля одному и тому же событию.

```bash
# predictions.jsonl: по строке {"case_id": "…", "prediction": {"mentions": […]}}.
uv run -m pipelines.news_feed_aggregation.silver_test_dataset score-extraction \
  data/news_feed_aggregation/test_datasets/mexico_city/20261208T145938301093Z_046c1325_full_text/llm_extraction.jsonl \
  predictions.jsonl

# Повторить валидацию без запросов к модели или геокодеру.
uv run -m pipelines.news_feed_aggregation.silver_test_dataset replay \
  data/news_feed_aggregation/test_datasets/mexico_city/20261208T145938301093Z_046c1325_full_text/page_validation.jsonl

# Выгрузить другой завершённый Silver batch в новый каталог.
uv run -m pipelines.news_feed_aggregation.silver_test_dataset export \
  --silver-batch-manifest "$SILVER_BATCH_MANIFEST" --full-text-only --out "$NEW_DATASET_DIR"
```

### Скачать набор через Git LFS

Набор опубликован в [ветке `datasets/mexico-city-20261208-full-text`](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/tree/datasets/mexico-city-20261208-full-text/data/news_feed_aggregation/test_datasets/mexico_city/20261208T145938301093Z_046c1325_full_text).
Установите [Git LFS](https://git-lfs.com/). Чтобы не переключать рабочую ветку
и не затрагивать имеющиеся локальные файлы, создайте отдельный клон:

```bash
GIT_LFS_SKIP_SMUDGE=1 uv run git clone --single-branch \
  --branch datasets/mexico-city-20261208-full-text \
  https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research.git mexico-city-silver-eval
cd mexico-city-silver-eval
```

Из корня этого клона скачайте файлы набора и проверьте их:

```bash
DATASET='data/news_feed_aggregation/test_datasets/mexico_city/20261208T145938301093Z_046c1325_full_text'
uv run git lfs install --local
uv run git lfs pull --include="$DATASET/**" --exclude="" origin
uv run -m pipelines.news_feed_aggregation.silver_test_dataset replay "$DATASET/page_validation.jsonl"
```

Ожидаемый результат: `matched: 166` без расхождений. После скачивания для
скоринга и повторной валидации доступ к Neon не нужен. Публикуется только
тестовый набор (~2 МБ), а не исходные выгрузки Bronze и Silver.

## 6. Геокодирование и карта (необязательно)

Из готового Silver batch можно запустить Gold без повторного извлечения. Для Google требуется `GOOGLE_MAPS_API_KEY`:

```bash
uv run -m pipelines.news_feed_aggregation.geocode_batch \
  --city mexico_city --provider google \
  --silver-batch-manifest "$SILVER_BATCH_MANIFEST"
```

Для карты используйте Gold batch manifest и [инструкцию по сборке City Crime Radar](../pipelines/news_feed_aggregation/docs/README.md#интерактивная-карта-city-crime-radar). Для английских карточек нужен JSON с проверенными описаниями, где ключ — точный исходный `quote`, а не `page_id`. Флаг `--source-quotes` выводит оригинальные цитаты и не требует переводов.
