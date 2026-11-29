# City Crime Radar: от геокодинга до интерактивной карты Мехико

[Первая статья цикла в LinkedIn](https://www.linkedin.com/pulse/collecting-news-geocoding-events-when-open-crime-data-dzhumurat-9b5af/)

![Иллюстрация квартала Мехико с двумя выделенными участками улиц и значком метро.](img/geocoding-map-mexico-city-cover-v2.png)

Для Calzada Ermita геокодер вернул две улицы с похожими названиями. У обеих были координаты, но ни одна запись о происшествии не дошла до карты. Этот пример показывает задачу Gold: сопоставить кандидатов с исходным описанием и сохранить степень точности, которую подтверждает текст.

Чтобы точнее искать места с неоднозначными названиями, в Gold можно подключить локальный индекс OpenStreetMap. Например, если по названию и типу удаётся однозначно найти перекрёсток или парк, используем его геометрию, чтобы уточнить область поиска Google. Если выбранная Google точка выходит за границы подсказки OSM, запись отправляем на проверку. Так геометрия из OSM помогает и при поиске кандидатов, и при проверке результата.

Ниже разберём, как Gold формирует запрос из записи Silver, проверяет ответ провайдера и передаёт принятые результаты экспортёру. В конце соберём автономную HTML-карту по сохранённому пакету Мехико.

## Gold: запрос и проверка кандидатов

На вход Gold поступает `mentions.jsonl` из выбранного запуска Silver. Для поиска используем название и тип места, контекст города и подтверждённые адресные компоненты. В Google маршрутизируем запросы по именованным объектам в [Places Text Search](https://developers.google.com/maps/documentation/places/web-service/text-search), а запросы по адресам, улицам и территориям — в [Geocoding](https://developers.google.com/maps/documentation/geocoding/requests-geocoding). Поддерживается и [Geoapify](https://apidocs.geoapify.com/docs/geocoding/forward-geocoding/).

Сокращённая строка `mentions.jsonl` из исторического прогона Calzada Ermita. `place_text` передаёт название улицы, а `location_evidence` сохраняет квартал и станцию метро. Поле `district` в этой записи пустое.

```json
{
  "event_type": "shooting",
  "place_text": "Calzada Ermita",
  "geo_entity": {
    "place_name": "Calzada Ermita",
    "address_text": null,
    "city": null,
    "state": null,
    "district": null,
    "place_type": "street",
    "location_relation": "at",
    "location_evidence": "El ataque armado en Calzada Ermita ocurrió alrededor de las 16:00 horas del viernes, en la colonia Ampliación Ricardo Flores Magón, cerca de la estación Atlalilco del Metro."
  }
}
```

Для улиц поиск можно уточнить по кварталу (*colonia*), если он явно назван в цитате. Схема показывает ветку Google. При включённом `--osm-index` Gold ищет объект в локальном индексе по названию, типу и району, если он указан. Однозначное совпадение даёт подсказку для запроса Google.

```mermaid
flowchart TD
    B["Bronze: выдача поиска новостей"] --> S["Silver · mentions.jsonl: название, тип места и цитата"]
    subgraph GOLD["Gold: геокодирование"]
        T{"Что названо в статье?"}
        T -->|Улица| A["Calzada Ermita, Ciudad de México"]
        A -.->|Колония подтверждена цитатой| C["Calzada Ermita, Ampliación Ricardo Flores Magón, Ciudad de México"]
        T -->|Именованный объект| P["Parque México, Ciudad de México"]
        A --> Q["Базовый план запроса"]
        C --> Q
        P --> Q
        Q --> I{"Локальный индекс OSM включён?"}
        I -->|Да| L["Поиск в индексе OSM по названию и типу"]
        L -->|Однозначное совпадение| H["Уточнённый запрос и область поиска"]
        L -->|Нет однозначной подсказки| R["Запрос к Google"]
        I -->|Нет| R
        H --> R
        R -->|Адрес, улица или территория| G["Google Geocoding"]
        R -->|Именованный объект| GP["Google Places Text Search"]
        G --> V["Проверка названия, типа и адресных компонентов"]
        GP --> V
        V -->|Подсказка OSM применена, кандидат выбран| K{"Точка входит в область OSM?"}
        K -->|Нет| N["needs_review: osm_google_location_conflict"]
        K -->|Да| O["places.jsonl: кандидаты, точность и статус"]
        N --> O
        V -->|Остальные результаты| O
    end
    S --> T
    O -->|Записи, допущенные к отображению| M["Карта"]
```

### Как выглядит подсказка OSM

Если Google ответил на уточнённый запрос, но проверка не приняла ни одного кандидата, Gold повторяет поиск с исходным запросом и общегородским контекстом. Успешный ответ добавляет кандидатов перед итоговой проверкой.

В офлайн-аудите для «Zócalo de CDMX» индекс вернул такую подсказку. `center` задаёт центр поиска в порядке `[долгота, широта]`, а `bbox` — границы в порядке `[запад, юг, восток, север]`. Эти поля уточняют поиск Google.

```json
{
  "status": "unique_candidate",
  "applied": true,
  "query": "Plaza de la Constitución",
  "center": [
    -99.13319845528824,
    19.432646849999998
  ],
  "bbox": [
    -99.1360402,
    19.429944000000003,
    -99.130345,
    19.435330399999998
  ],
  "reason": "osm_candidate_bias_only"
}
```

### Как проверяем результат

В зависимости от типа места проверяем совпадение названия, тип объекта, компоненты адреса, номер дома и административную принадлежность. Ограничение поиска городом помогает ранжированию. Решение о выборе кандидата записываем отдельно.

| Статус | Значение |
|---|---|
| `geocoded` | Кандидат прошёл текущие проверки |
| `needs_review` | Кандидат требует дополнительной проверки |
| `ambiguous` | Несколько подходящих вариантов |
| `not_found` | Подходящий результат не найден |
| `error` | Техническая ошибка |

Записи с `needs_review` подходят для будущей ручной разметки. Разметчик сможет сопоставить кандидатов с цитатой и отметить место и допустимую точность либо зафиксировать, что данных недостаточно.

В `places.jsonl` храним `precision`, роль точки, `representative_point` в порядке `[долгота, широта]` и `bbox`, если провайдер вернул охват. Представительная точка улицы или района описывает геометрию объекта. Для административной принадлежности можно передать набор границ. Опциональный индекс OSM уточняет поиск Google. Расхождение с однозначной подсказкой OSM переводит запись в `needs_review`.

### Когда двух кандидатов недостаточно: Calzada Ermita

Google Geocoding предложил **Ermita Iztapalapa** и **Privada Ermita Iztapalapa**, обе с `precision: street` и `name_token_overlap: 0.5`. В этом прогоне квартал Ampliación Ricardo Flores Magón и станция Atlalilco остались в цитате Silver. Обе записи из публикации, `shooting` и `homicide`, получили `needs_review`.

Сокращённая запись Gold для `shooting`.

```json
{
  "event_type": "shooting",
  "place_text": "Calzada Ermita",
  "status": "needs_review",
  "review_reasons": [
    "insufficient_precision_or_match"
  ],
  "local_map_eligible": false,
  "candidates": [
    {
      "name": "Ermita Iztapalapa",
      "precision": "street",
      "name_token_overlap": 0.5
    },
    {
      "name": "Privada Ermita Iztapalapa",
      "precision": "street",
      "name_token_overlap": 0.5
    }
  ]
}
```

![Две улицы-кандидата и станция метро Atlalilco на карте Истапалапы.](img/ermita-webapp-screenshot.png)

*На иллюстрации выделены улицы-кандидаты и ориентир из публикации. Точное место события осталось неопределённым.*

## Что попадает на карту

На выбранном пакете Мехико Gold обработал **163 упоминания**. В экспорт вошло **41 упоминание в 22 точках**. За пределами карты осталось 116 записей с `needs_review` и 6 с `ambiguous`. Эти числа описывают результат отбора по правилам конвейера. Точность геокодинга оценивается по ручной разметке.

Экспортёр берёт записи со статусом `geocoded` и фильтрует категории, исключённые из интерфейса. Если у нескольких упоминаний одна координата, они отображаются в одной точке. Карточка сохраняет ссылку на публикацию и точность места. У улиц и территорий используются полые маркеры, чтобы передать приблизительность геопривязки.

Для сравнения ниже сокращённая запись из другого прогона Gold, которая вошла в экспорт. Экспортёр читает координаты из `selected.representative_point`, а `precision` определяет, как показать точность в интерфейсе.

```json
{
  "source_row_index": 7,
  "place_text": "Donceles y Allende",
  "status": "geocoded",
  "local_map_eligible": true,
  "selected": {
    "name": "Donceles & Calle Allende",
    "precision": "intersection",
    "point_role": "provider_feature_representative_point",
    "representative_point": [
      -99.1379061,
      19.4365648
    ]
  }
}
```

Подложку строим отдельно из [OpenStreetMap](https://www.openstreetmap.org/copyright). Из PBF-снэпшота [Geofabrik](https://download.geofabrik.de/north-america/mexico.html) извлекаем дороги, зелёные зоны и водоёмы. Сохранённую подложку можно использовать повторно при изменении оформления.

Интерактивный экспорт создаёт автономный `index.html` и `summary.json`. В сводке по этому пакету точность распределилась так: 6 объектов, 3 перекрёстка, 2 улицы, 9 кварталов и 21 район.

## Сборка интерактивной карты

Нужны Gold-манифест с результатами геокодинга и локальная OSM-подложка. Из корня репозитория можно собрать HTML для сохранённого пакета Мехико:

```bash
uv run -m pipelines.news_feed_aggregation.webapp.build_news_interactive \
  --city mexico_city \
  --batch-manifest data/news_feed_aggregation/gold_batches/mexico_city/20261126T155049629200Z_6d4c4654/manifest.json \
  --basemap data/news_feed_aggregation/maps/basemaps/geofabrik_interactive_cdmx_v2.json \
  --out data/news_feed_aggregation/maps/mexico_city/article_map \
  --source-quotes
```

В каталоге вывода откройте `index.html` и проверьте счётчики в `summary.json`. Флаг `--source-quotes` оставляет в карточках оригинальные цитаты. Для английских описаний экспортёр использует словарь переводов по исходным цитатам и останавливается, если перевода нет. [Подготовка подложки и варианты экспорта](README.md#интерактивная-карта-city-crime-radar).

[Код проекта на GitHub](https://github.com/aleksandr-dzhumurat/risk_terrain_modeling_research).
