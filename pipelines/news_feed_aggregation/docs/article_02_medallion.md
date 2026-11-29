# Medallion Architecture для LLM-конвейера новостей Мехико

[Первая статья цикла в LinkedIn](https://www.linkedin.com/pulse/collecting-news-geocoding-events-when-open-crime-data-dzhumurat-9b5af/)

![Три слоя обработки новостей Мехико: газетные вырезки, карточки извлечённых событий и карта улиц.](img/medallion-mexico-city-cover.png)

**Medallion Architecture — классический подход к построению data lakes.** Мы адаптировали его для LLM-конвейера новостей Мехико. Bronze хранит поисковую выдачу, Silver — проверенные упоминания событий, Gold — результаты геокодинга. Такая структура позволяет повторно запускать обработку с нужного слоя при изменении промпта, правил валидации или сервиса геокодинга.

На примере публикации о Calzada Ermita покажем, как устроены записи Bronze, Silver и Gold и по каким ключам можно пройти от результата геокодинга до исходной поисковой выдачи. Эти связи помогают и при повторном запуске: чтобы сравнить два геокодера на одних и тех же упоминаниях, фиксируем пакет Silver и пересчитываем только Gold. Повторных вызовов поискового API и LLM не требуется.

В продакшн-конвейерах часто используют готовые инструменты для загрузки данных и оркестрации. Например, [dlt](https://dlthub.com/docs/intro) помогает загружать и нормализовать данные, а [Dagster](https://dagster.io/docs) управляет зависимостями между этапами и их запуском. Для наших объёмов достаточно собственной реализации Medallion на Python с файловыми снэпшотами и манифестами.

## Bronze: поиск с известными границами

```mermaid
flowchart LR
    subgraph INPUT["Входы"]
        CFG["Конфигурация города и список запросов"]
        WINDOW["Период сбора"]
        OPTIONS["Поисковый провайдер и лимит результатов"]
    end
    CFG --> SEARCH["Bronze: выполнить запросы и сохранить выдачу"]
    WINDOW --> SEARCH
    OPTIONS --> SEARCH
    subgraph OUTPUT["Выходы одного сбора"]
        RAW["Исходные ответы поисковика"]
        RESULTS["results.jsonl: результаты и ранги по запросам"]
        INDEX["url_index.jsonl: индекс URL"]
        MANIFEST["manifest.json: параметры и статус сбора"]
    end
    SEARCH --> RAW
    SEARCH --> RESULTS
    SEARCH --> INDEX
    SEARCH --> MANIFEST
```

По умолчанию используем [Tavily Search](https://docs.tavily.com/documentation/api-reference/endpoint/search). Bronze сохраняет выдачу каждого запроса, включая повторные появления одного URL.

**Сквозная связь начинается с исходного URL.** Ключ `(city, run_id, query_id, rank)` указывает на конкретное появление ссылки в Bronze. В Silver исходный URL становится основой для `page_id`.

Одна строка из `homicide/results.jsonl` для публикации о Calzada Ermita. Поля сокращены, поисковый URL-редирект показан без параметров. В следующем разделе Silver ссылается на этот файл и ранг `8`.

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

Backfill сохраняет отдельный снэпшот на каждую неделю. Если параметры сбора совпадают, при повторном запуске переиспользуем готовый снэпшот.

## Silver: контракт проверенного упоминания

Silver читает закреплённые снэпшоты Bronze. Перед вызовом LLM объединяем одинаковые URL и сохраняем ссылки на все их появления. Silver связывает тип события, дату и описание места с цитатами из конкретной публикации. Для передачи в Gold принятые записи сохраняются в `mentions.jsonl`, а результаты проверки и причины отклонения остаются в артефактах Silver. Схема ответа [Azure OpenAI](https://azure.microsoft.com/en-us/products/ai-foundry/models/openai/) описана в [`extraction_schema.py`](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research).

На примере Calzada Ermita видно, как связаны два артефакта Silver. Ниже приведены реальные записи с сокращённым набором полей.

**Файл страницы `<page_id>.json`** сохраняет статус извлечения и ссылки на выдачу Bronze.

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

**Строка `mentions.jsonl`** содержит принятое упоминание. У той же страницы есть отдельная строка с типом `homicide` и другим `mention_index`.

```json
{
  "page_id": "c99feb10cd408707befcdb9fe35f79ad393b6e75d3e5708915c510ae12022f4a",
  "mention_index": 0,
  "event_type": "shooting",
  "event_date": "2026-10-23",
  "place_text": "Calzada Ermita"
}
```

## Gold: географическое обогащение

Gold берёт принятые упоминания из `mentions.jsonl` выбранного запуска Silver. Для каждого упоминания он записывает в `places.jsonl` кандидатов геокодинга, статус проверки и, если удалось выбрать место, координаты и уровень точности. Gold-манифест связывает результат с использованным запуском Silver.

Экспортёр карты читает `places.jsonl` из выбранного Gold-манифеста и отбирает записи, допущенные к отображению.

## Схемы данных и сквозные ключи

Идентификаторы запусков и ссылки на строки позволяют пройти от Gold до исходной выдачи Bronze. Единого `event_id` для объединения публикаций об одном происшествии пока нет.

| Слой | Что означает строка | Основные поля |
|---|---|---|
| Bronze · `results.jsonl` | Одно появление URL в выдаче | `run_id`, `query_id`, `rank`, `ingested_at`, `result` с URL и полями поисковика |
| Silver · `mentions.jsonl` | Одно принятое упоминание события | `page_id`, `mention_index`, `url`, `bronze_url`, `event_type`, `event_date`, `place_text`, `quote`, `geo_entity`, версия промпта и модель |
| Gold · `places.jsonl` | Результат геокодинга одного упоминания Silver | Поля упоминания, `source_row_index`, `status`, `review_reasons`, `candidates`, `selected` при принятии кандидата и `local_map_eligible` |

```mermaid
flowchart TD
    G["Gold: запись в places.jsonl"]
    S["Silver: упоминание в mentions.jsonl"]
    P["Silver: запись страницы в файле page_id.json"]
    B["Bronze: одна или несколько строк выдачи в results.jsonl"]

    G -->|"input.source_run из манифеста Gold + source_row_index из записи"| S
    S -->|"page_id в пределах того же запуска Silver"| P
    P -->|"bronze_run_id из манифеста Silver + файл и ранг из bronze_references"| B
```

- **Gold → Silver.** В манифесте Gold поле `input.source_run` указывает на запуск Silver, а `source_row_index` в строке Gold — на позицию исходного упоминания в `mentions.jsonl`, начиная с нуля. В Gold также сохраняются `page_id` и `mention_index`.
- **Silver → Bronze.** `page_id` — SHA-256 исходного URL из Bronze. Он связывает упоминание с файлом `<page_id>.json`, где `bronze_references` хранит файлы выдачи и ранги. `bronze_run_id` в манифесте Silver указывает, в каком запуске искать эти файлы. `mention_index` различает упоминания одной страницы внутри запуска Silver и может измениться при новом извлечении.
- **В Neon.** `news_ops.runs` идентифицирует запуск по `(city, layer, run_id)`, а `news_ops.lineage` хранит ссылку на входной запуск. В `bronze.publications` первичный ключ — `(city, run_id, query_id, rank)`. В `silver.mentions` и `gold.places` — `(city, run_id, row_index)`. При импорте Gold проверяем, что `source_row_index` есть в указанном запуске Silver.

Например, у записи о стрельбе на Calzada Ermita в Gold указан `source_row_index: 6`. Берём `input.source_run` из манифеста Gold и открываем седьмую строку `mentions.jsonl` в этом запуске Silver. По её `page_id` находим файл страницы. В `bronze_references` видно, что исходный URL пришёл из `homicide/results.jsonl` на позиции 8. Так можно проверить происхождение записи, даже если у неё нет координат для карты.

## Воронка одного прогона по Мехико

В сохранённом пакете считаем публикации по исходному URL внутри каждого снэпшота Bronze. Если одна публикация дала несколько упоминаний, на этапе Silver или Gold она учитывается один раз, когда хотя бы одно упоминание прошло проверку.

```mermaid
flowchart TD
    A["666 результатов поисковых запросов"] -->|"289 повторных появлений URL объединили"| B["Bronze: 377 публикаций"]
    B -->|"284 публикации без принятого упоминания"| S["Silver: 93 публикации"]
    S -->|"65 публикаций без подтверждённой геопривязки"| G["Gold: 28 публикаций с принятой геопривязкой"]
```

В Gold поступили все **93 публикации из Silver**, всего **163 упоминания**. Проверки геокодинга прошли **41 упоминание из 28 публикаций**. Остальные результаты сохранены в Gold со своими статусами.

## Как устроен пересчёт слоёв

### Зачем закреплять входные данные

Выбор последних каталогов может захватить тестовый запуск или сбор с другими настройками. Манифест пакета закрепляет входные снэпшоты и контрольные суммы файлов. Silver проверяет снэпшоты Bronze, а Gold — входные файлы выбранного пакета Silver.

![Три сценария пересчёта: новый промпт, новые правила валидации и новый геокодер.](img/medallion-rerun-ru.png)

[Эта схема в формате Mermaid на GitHub](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/blob/main/pipelines/news_feed_aggregation/docs/img/medallion-rerun-ru.mmd).

Если меняется только локальная валидация, режим `--revalidate-only` проверяет сохранённые ответы на тех же текстах. При изменении промпта или модели нужны новые ответы LLM. Если обновлённый Silver меняет набор упоминаний, Gold и карту собираем из нового пакета. [Команды и передача между этапами](README.md#команды-и-передача-между-этапами).

Перед запуском Gold флаг `--dry-run` показывает, какие запуски Silver и сколько упоминаний попадут на вход.

[Код проекта на GitHub](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research).
