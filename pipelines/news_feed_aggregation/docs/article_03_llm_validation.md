# Как проверять извлечение событий и географии с LLM

[Первая статья цикла в LinkedIn](https://www.linkedin.com/pulse/collecting-news-geocoding-events-when-open-crime-data-dzhumurat-9b5af/)

![Выделенные фрагменты новости связаны с типом события, датой и местом в структурированной записи.](img/llm-validation-mexico-city-cover.png)

В одной новости могут быть и место нападения, и адрес полицейского участка, и дата задержания. В **Silver** LLM связывает тип события, дату и место с нужным эпизодом и подбирает цитаты. Локальный валидатор сверяет ответ с текстом. Иначе корректный по схеме JSON может дать геокодеру адрес другого объекта. Принятые упоминания передаём в Gold через `mentions.jsonl`.

```mermaid
flowchart TD
    T["Текст новости"] --> N
    subgraph SILVER["Silver: извлечение и валидация"]
        N["Подготовка текста"] --> L["LLM: тип события, дата, место и подтверждающие цитаты"]
        L --> V{"Локальная проверка по исходному тексту"}
        N -.->|Тот же текст| V
        V -->|Упоминание принято| M["mentions.jsonl: проверенное упоминание"]
        V -->|Упоминание отклонено| X["Артефакты Silver: причина отклонения"]
    end
    M --> Q
    subgraph GOLD["Gold: геокодинг"]
        Q["Запрос по названию, типу места и адресному контексту"] --> G["Геокодер: кандидаты"]
        G --> C["Проверка кандидатов"]
        C --> O["places.jsonl: статус, кандидаты и координаты с точностью при принятии"]
    end
```

## Контракт извлечения в Silver

### Запрос к модели

В запросе к Azure OpenAI сообщение `system` содержит правила извлечения для Мехико, а `user` — сериализованный JSON с текстом и метаданными. Ниже условный payload сообщения `user`. Системный промпт хранится в `prompts/mexico_city.txt`, сборка запроса — в [`extract.py`](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/blob/main/pipelines/news_feed_aggregation/extract.py).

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

### Что задаёт промпт

Выдержки из системного промпта Мехико.

```text
Extract urban event mentions in Mexico City from the supplied news text.

The quote must explicitly support the event type: gunfire for shooting and detention
for arrest. Disappearance or discovery of bodies is not evidence of shooting.

location_evidence is a continuous verbatim passage from source_text, containing the
place name and any administrative context for THIS event, not another event or the publisher.
```

`place_text` содержит дословное название места, а `geo_entity.location_evidence` — непрерывный фрагмент с географическим контекстом. Аналогично `date_evidence` подтверждает дату события. [Правила промпта и валидации](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research).

### Схема ответа и пример извлечения

В `/chat/completions` передаём `SCHEMA` из [`extraction_schema.py`](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/blob/main/pipelines/news_feed_aggregation/extraction_schema.py) как `response_format` с `strict: true`. Корневая схема и объекты упоминаний запрещают дополнительные ключи. Все объявленные поля обязательны, включая поля, допускающие `null`. Здесь `request_data` — объект из примера выше, а `prompt` — полный системный промпт.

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

Фрагмент `SCHEMA` ниже показывает ограничения для отдельных полей одного элемента `mentions`. В API передаём полный объект схемы.

```json
{
  "event_date": {"type": ["string", "null"]},
  "event_month": {"type": ["integer", "null"], "minimum": 1, "maximum": 12},
  "place_text": {"type": "string"},
  "quote": {"type": "string"},
  "date_evidence": {"type": ["string", "null"]}
}
```

| Статус | Что сообщает модель |
|---|---|
| `extracted` | Найдены упоминания с текстовыми доказательствами |
| `not_relevant` | Страница вне области поиска, причина указана в `relevance_reason` |
| `insufficient_evidence` | Текст не даёт достаточных оснований, причина указана в `insufficient_evidence_reason` |

Ответ на пример с Parque México.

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

`location_relation` различает событие у объекта (`at`), рядом с ним (`near`) и вдоль маршрута (`route`).

### Входной текст и артефакты

Из закреплённого Bronze берём поисковый фрагмент из `result.content`. Например, Tavily Search вернул этот текст для Calzada Ermita на восьмой позиции по запросу `homicide`:

> El hombre asesinado en Calzada Ermita había salido recientemente del Reclusorio Norte, donde fue señalado por presuntas extorsiones.

В сниппете есть улица. Дата события появилась после обогащения через Tavily Extract. Модель и валидатор работают с одной нормализованной версией текста, сохранённой в `<page_id>.source.txt`. Для аудита сохраняем ответ LLM и причины отклонения.

### Как валидатор проверяет географию

Валидатор проверяет, что `location_evidence` есть в исходном тексте, а структурированные компоненты места подтверждаются этим фрагментом. В примере с Parque México название парка входит в цитату. В реальном прогоне Calzada Ermita модель указала `district: "Iztapalapa"`, хотя цитата о месте его не содержала. Валидатор записал `district: null`, сохранил название улицы и добавил `unsupported_geo_district_removed`. [Код проверки географии в `geo_entities.py`](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/blob/main/pipelines/news_feed_aggregation/geo_entities.py).

### Что изменили после аудита Silver

- **Неполный вход.** В раннем аудите у 239 из 340 страниц был доступен только поисковый фрагмент.
- **Расхождение между входом модели и валидатора.** Модель цитировала видимый текст, а валидатор искал его в Markdown-разметке. Нормализация в plain text устранила это расхождение.
- **Повторная валидация.** На тех же сохранённых ответах число принятых упоминаний выросло с 47 до 50 без вызовов API. В кейсе Ermita валидатор восстановил дословное название места после сверки с источником. Сравнивали решения валидатора на фиксированных ответах. [Материалы аудита Silver](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research).

### Когда GPT API блокирует извлечение

Azure OpenAI заблокировал три запроса по публикациям о насилии с кодом `content_filter`. Сохраняем статус `error` и код провайдера, после чего продолжаем обработку остальных страниц. В отдельных прогонах для извлечения использовали **Microsoft Decision** с тем же валидатором Silver.

### Классификация и даты

Поисковая категория задаёт отбор страниц Bronze. В Silver тип события определяется по подтверждающей цитате. Стрельба и убийство в одной публикации могут дать два упоминания. Для Мехико `mass_event` исключается на уровне упоминания, поэтому другие принятые записи с той же страницы сохраняются.

`published_date` хранится как метаданные. `event_date` заполняется по `date_evidence`. Для неполных дат сохраняем известные компоненты и `date_precision`. В профиле Мехико запись с подтверждённым местом может перейти в Gold даже при `event_date: null`.

### Статусы в отчёте Silver

Для `not_relevant` сохраняем `relevance_reason`.

После обработки Silver выводит таблицу по исходным категориям поиска:

| Колонка | Что означает |
|---|---|
| pages | Количество проверенных страниц |
| extracted | Страницы с принятым целевым типом |
| not confirmed | Целевой тип не принят, выделенной проблемы проверки нет |
| unresolved | Целевой тип не принят, есть ошибка, отклонение или проблема текста |

Отчёт сгруппирован по поисковым категориям. Один URL может учитываться в нескольких категориях или недельных снэпшотах.

## Трассировка и сравнение моделей

В LangSmith смотрим, на каком этапе возник сбой: при подготовке источника, извлечении или локальной проверке. Связанные прогоны помечаем `comparison_id` и `model_variant`. [Настройка наблюдаемости](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research).

Для попарного сравнения фиксируем Bronze, подготовленные тексты и валидатор. [`compare_models.py`](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research/blob/main/pipelines/news_feed_aggregation/compare_models.py) сопоставляет результаты по страницам и показывает расхождения в извлечённых полях и решениях о принятии. Несопоставимые страницы и технические сбои выводятся отдельно. На независимо размеченной выборке планируем оценивать полноту извлечения и качество классификации, дат и географии. [Попарное сравнение моделей в README](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research).

## Ручная разметка и классификатор

Разметчики, читающие на испанском, отметят релевантность публикации, классы событий и фрагменты, подтверждающие дату и место. В пилот включим принятые и отклонённые страницы, сниппеты и неоднозначные локации. Часть примеров размечаем независимо дважды и разбираем расхождения. Публикации об одном происшествии держим в одном сплите, тестовый сплит выделяем по времени.

На этих данных планируем обучить классификатор для отбора публикаций из RSS и лент изданий перед извлечением. Перед переходом с Tavily сравним охват источников, пропуски классификатора и стоимость обработки.

[Код проекта на GitHub](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research).
