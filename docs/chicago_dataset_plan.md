# Chicago Mobility-Aware Crime Forecasting — план создания датасета (Bronze → Silver → Gold)

**Статус (актуализация 2026-11-18): реализовано в `pipelines.chicago.etl`** (bronze/silver/gold/model, сбор локально в
`data/chicago/`; обучение B0–B5 на облачной VM — `uv run -m ops.setup_cloud --data-path data/chicago`,
см. README). Отличия от плана: бустинг — LightGBM вместо CatBoost (библиотека проекта); trips
грузятся помесячными чанками (годовые GROUP BY на Socrata не отвечают за таймаут); разбиение
заморожено как в §6 (train 2023 / validation 2024 / test 2025). Mermaid-диаграммы графовых
архитектур для статьи — `docs/chicago_graph_research.md`. Графовая сеть (гетерогенный граф
районы+POI+OD, LightGBM/MLP/GNN с абляциями) — реализована в `research.chicago.graph`, см. §11.

**Уточнение 2026-11-16:** обнаружена и исправлена ошибочная привязка POI к районам.
Приведённые ниже старые результаты B5 требуют повторного обучения; сравнения графовых
моделей используют новые matched-бейзлайны в `data/chicago/reports/hetero_graph/report.md`.
Реализованный публичный граф и OD-абляции: `research.chicago.graph`, описание —
`docs/chicago_graph_research.md`.

**Исторические результаты B0–B5 до исправления POI (2025 test, VM Nebius H100; не текущий leaderboard):** все модели B0–B5 в диапазоне
PAI@5% 2.07–2.10 (hit@5% ≈ 14%); бустинг не обошёл EWM-30 содержательно. Paired day-block
bootstrap vs B0: B4 (+OD-признаки) +0.010..+0.038 и B5 (+POI) +0.002..+0.041 — статистически
значимо, но эффект ~+1–2% PAI. Отчёты: `data/chicago/results/model_comparison.md`,
`data/chicago/reports/*.md`.

## Постановка данных

Предсказываем число зарегистрированных преступлений следующего дня по истории
crime и, в отдельных сравнениях, по прошлой интенсивности поездок и OD-потокам.
Crimes даёт target и его историю, taxi/rideshare — возможный дополнительный
сигнал мобильности, OSM — контекст места. Это не разметка преступлений внутри поездки.
Районный target относится к 77 community areas; H3-ветка использует координаты crime.
Поездки, опубликованные только по районам, сохраняют эту пространственную точность.
Их можно подключать через районные узлы и рёбра принадлежности гексов — см.
[план многоуровневого графа](chicago_graph_research.md#h3-area-od).

## 1. Цель и границы проекта

Создать воспроизводимый **открытый** датасет для проверки гипотезы: **помогают ли объёмы и направления поездок такси/ride-hailing и POI прогнозировать зарегистрированные преступления лучше сильного исторического baseline EWM-30?**

- **Регион:** Chicago, Illinois, USA.
- **Основная пространственная единица:** 77 *Community Areas*; это корректнее для публичных агрегатов поездок, чем приписывать округлённые координаты точным H3 res-8 ячейкам.
- **Основная временная единица:** день, часовые агрегаты возможны позднее.
- **Целевой период для аудита:** 2023–2025, с учётом отличий покрытия поездок по годам.
- **Граница периода в CLI:** `--start` включительно, `--end` не включительно.
- **Target:** число зарегистрированных преступлений в районе в день. По желанию — отдельно типы преступлений.
- **Не путать с другой задачей:** происшествия *непосредственно в такси* — отдельная выборка, для которой нужны проверенные специальные полицейские коды/FOIA; они **не размечаются** обычными поездками автоматически.

## 2. Источники и контракты

| Источник | Chicago Data Portal ID / сайт | Что забираем | Ограничение |
|---|---|---|---|
| Chicago Crimes | [`ijzp-q8t2`](https://data.cityofchicago.org/d/ijzp-q8t2) | ID, дата, тип преступления, community area, координаты (если открыты) | Ретроспективная публикация, не точная историческая as-of-картина |
| Rideshare trips 2023–2024 | [`n26f-ihde`](https://data.cityofchicago.org/d/n26f-ihde) | Дневные агрегаты стартов и окончаний по area | География/время огрублены, часть значений скрыта |
| Rideshare trips 2025+ | [`6dvr-xwnh`](https://data.cityofchicago.org/d/6dvr-xwnh) | То же | Проверить сопоставимость схем |
| Taxi trips 2024+ | [`ajtu-isnz`](https://data.cityofchicago.org/d/ajtu-isnz) | Дневные агрегаты стартов и окончаний | За 2023 год этот источник отсутствует — `NULL`, а не ноль |
| Community Areas | [`igwz-8jzy`](https://data.cityofchicago.org/d/igwz-8jzy) | Границы 77 районов | Убедиться в идентификаторах районов |
| OSM POI | [OpenStreetMap](https://www.openstreetmap.org), Overpass | `amenity`, `shop`, `tourism`, `leisure`, `office` | Текущий snapshot OSM, а не историческое состояние 2023 г. |

Перед масштабной загрузкой обязательно проверить актуальные имена полей, месячное покрытие и долю пропусков. Идентификаторы выше используются в подготовленном Python-прототипе, но реальный интеграционный прогон API здесь не проводился.

## 3. ETL-схема

```mermaid
flowchart TD
    A["Chicago Crimes API"] --> B["BRONZE: снимки ответов"]
    C["Rideshare / Taxi Socrata API"] --> B
    D["OSM Overpass + границы районов"] --> B
    B --> E["SILVER: нормализация и контроль качества"]
    E --> F["crime_events"]
    E --> G["rides_area_day"]
    E --> H["poi_area"]
    F --> I["GOLD: area_daily_panel"]
    G --> I
    H --> I
    I --> J["Lag / rolling / EWM только из прошлого"]
    J --> K["model_table.parquet"]
    K --> L["EWM-30 vs CatBoost + mobility + POI"]
```

### 3.1 Bronze — неизменяемые исходные снимки

1. Запрашивать преступления **помесячными чанками**; сохранять ответы с датой выгрузки и параметрами запроса.
2. Для десятков миллионов поездок использовать серверную SoQL-агрегацию **по `day × community_area × pickup/dropoff`**, чтобы не скачивать персональные строки поездок.
3. Скачать GeoJSON границ районов.
4. Через Overpass забрать POI нужных категорий, сохранить геометрию и исходные теги.
5. Сохранить `source_manifest.json` или `run_manifest.json`: dataset ID, период, UTC timestamp выгрузки, параметры, счётчики строк, checksum/версия snapshot (для production — дополнить).
6. Не удалять старые снимки при обновлении источника: хранить по `snapshot_date` / `run_id`.

**Проверки:** HTTP/API ошибки, пустые месяцы, дубли, missing area, неожиданно малые числа поездок, изменение схемы. Неполный источник не превращать в нули.

### 3.2 Silver — очищенные и согласованные сущности

- `crime_events.parquet`: `crime_id`, `event_date`, `area`, `primary_type`, доступные дополнительные поля; дедупликация по ID, контроль дат и географии.
- `od_area_day.parquet`: `day`, `source`, `origin`, `destination`, `trips`; опубликованные районные OD-агрегаты.
- `areas.parquet`: `area`, `name`, `area_km2`; `poi_objects.parquet` сохраняет идентификаторы и категории объектов.
- `rides_area_day.parquet`: `day`, `area`, `source` (`rideshare`/`taxi`), `side` (`pickup`/`dropoff`), `trips`; контролировать source-coverage.
- `poi_area.parquet`: `area`, счётчики POI по категориям; точки привязать пространственным join с полигонами районов. Для ways/polygons — один репрезентативный point на объект, а не многократный подсчёт его вершин.
- Для наглядности дополнительно считать `poi_count / area_km2` и флаги полноты, но не делать выводов, что число POI в прошлом было таким же, как сейчас.

**Проверки:** валидные ключи районов, отсутствие дубликатов `(day, area, source, side)`, неотрицательные counts, сверка сумм с Bronze, отчёт по пропускам и сопоставимости годов.

### 3.3 Gold — единая панель для обучения

- Ключ: `(area, day)`; ожидаемо **77 × количество календарных дней** строк.
- `area_daily_panel.parquet`: наблюдаемая преступность, опубликованная интенсивность поездок, POI, флаги покрытия, площадь района, календарь и исторические признаки.
- `model_table.parquet`: `target_crime_count` для дня `t` плюс **только прошлые** crime/mobility признаки, календарь и POI.
- Исторические признаки для каждой величины: `lag1`, `sum7_past`, `mean28_past`, `ewm7_past`, `ewm30_past`.
- **Не подавать текущие `rideshare_pickups` / `taxi_pickups` дня `t`** в модель прогноза этого же дня. Оставлять их только в обзорной панели.
- Там, где источник не покрывает день, `NULL/NaN`; ноль допустим лишь при подтверждённом покрытии и фактическом нулевом count.

Пример data contract:

| Поле | Тип | Описание |
|---|---|---|
| `area` | string/int | Chicago Community Area ID |
| `day` | date | Прогнозируемый день |
| `target_crime_count` | int | Зарегистрированные события в этот день |
| `crime_count_ewm30_past` | float | EWM на истории до `day` |
| `rideshare_pickups_lag1` | float/null | Старты за предыдущий день |
| `rideshare_pickups_ewm7_past` | float/null | Сглаженная интенсивность прошлых поездок |
| `taxi_dropoffs_mean28_past` | float/null | Средние окончания поездок за предыдущие 28 дней |
| `poi_amenity_*`, `poi_shop_*` | int/float | Число POI по категориям |
| `area_km2` | float | Площадь района |
| `split` | category | `train` / `validation` / `test` |

## 4. Воспроизводимая структура проекта

```text
data/chicago/
├── bronze/
│   ├── crimes/*.json
│   ├── trips/*.json
│   ├── boundaries/community_areas.json
│   └── osm/poi.geojson
├── silver/
│   ├── crime_events.parquet
│   ├── rides_area_day.parquet
│   └── poi_area.parquet
├── gold/
│   ├── area_daily_panel.parquet
│   └── model_table.parquet
└── metadata/
    ├── trips_coverage.json
    └── run_manifest.json
```

## 5. Запуск и версионирование

Все команды выполняются из корня проекта через `uv`. ETL — `pipelines.chicago.etl`,
обработка — Polars; ручной venv и прежний `chicago_bsg.py` не используются.

```bash
# Полная перегрузка Crimes с координатами и всеми публичными полями
uv run -m pipelines.chicago.reload_crimes --start 2023-01-01 --end 2026-01-01
# После успешного окончания reload; имена новых версий должны быть уникальными
uv run -m pipelines.chicago.etl --stage silver --version chicago_20261118_full_v1
uv run -m pipelines.chicago.etl --stage gold --version chicago_20261118_geo_v1 --silver-version chicago_20261118_full_v1
uv run -m pipelines.chicago.versions list
```

Это примеры новых имён, а не требование пересобрать уже подготовленные данные.
Проверить отсутствие версии до запуска. Standalone reload сохраняет резервные
копии старых месяцев Bronze и manifest; продолжение — `--resume RUN_ID`.
Обычный Bronze refresh в `pipelines.chicago.etl` использует ограниченный `CRIME_FIELDS`;
для координат и расширенных атрибутов нужен именно full-field reload.

Silver и Gold публикуются в `data/chicago/versions/<layer>/<version>/data/`,
рядом — manifest, build details и отчёты. `silver/` и `gold/` — активные ссылки.
Существующие версии не перезаписываются. Gold явно привязывается к Silver;
эксперименты читают pinned версии, а не mutable ссылки.

```bash
uv run -m pipelines.chicago.versions activate --layer silver --version SILVER_VERSION
uv run -m pipelines.chicago.versions activate --layer gold --version GOLD_VERSION
```

Смена активной ссылки не пересобирает зависимый слой или существующие эксперименты.
Схема geo-событий и статистика конкретного снимка — [geo events](geo_events.md).
Gold содержит `crime_events_geo.parquet` наряду с районной панелью и model table.
В Silver сохраняются raw timestamp, часовая дата события, координаты,
адресный block, IUCR, location description, district/ward/beat и флаги наличия координат.

## 6. Разбиение train / validation / test

Начальная схема для проверки: `2023 → train`, `2024 → validation`, `2025 → test`. Заморозить её **после аудита временного покрытия**: taxi доступно в используемом источнике лишь с 2024 года; сравнение моделей с taxi нельзя проводить на честно идентичном трёхлетнем feature space без специального подхода к отсутствующему году.

- Для модели использовать исключительно события/поездки до начала прогнозируемого дня.
- Crime-публикация может быть с задержкой; ретроспективные данные не воспроизводят точный operational as-of. Задокументировать это как ограничение.
- OSM snapshot — текущий, следовательно, потенциальный **look-ahead городской инфраструктуры** относительно train/test 2023–2025. Для строгой проверки заменить историческими OSM snapshot-ами или отдельно провести анализ без POI.
- Дополнительно провести rolling-origin tests и анализ отдельных районов.

## 7. План моделирования после создания датасета

| ID | Модель | Проверяемая гипотеза |
|---|---|---|
| B0 | EWM-30 по crime counts | Исторический baseline |
| B1 | EWM + calendar | Ценность сезонных факторов |
| B2 | CatBoost + EWM + rideshare | Даёт ли mobility дополнительный сигнал |
| B3 | B2 + taxi | Даёт ли информация о такси новый сигнал |
| B4 | B3 + OD flows | Помогают ли межрайонные перемещения |
| B5 | B4 + POI/OSM | Дополняет ли застройка наблюдаемую мобильность |

**Primary:** PAI@5% при фиксированном территориальном бюджете. Поскольку community areas имеют **разную площадь**, нельзя использовать прежнюю H3-формулу `hit@5% / 0.05` без определения способа выбора территории и фактического покрытия. Дополнительно: hit rate, PAI@1/10%, сравнение по дням и paired bootstrap. Для корректного сравнения каждая модель должна прогнозировать одинаковые дни и районы.

## 8. Quality gates и ожидаемые отчёты

- **G0 Source audit:** все используемые dataset IDs и поля проверены, есть покрытие по месяцам; пропуски не выданы за нули.
- **G1 Bronze:** снимки сохранены, число записей и период выгрузки задокументированы.
- **G2 Silver:** записи дедуплицированы, география согласована с 77 районами; POI посчитаны однократно.
- **G3 Gold:** ключ `(area, day)` уникален; лаг 1 строго совпадает с предыдущим днём; нет current-day поездок в feature list.
- **G4 Research:** B0 воспроизводим; сравнения выполняются на одной области/периоде; построены confidence intervals и отчёт по cold start / missing coverage.

Сохранять `metadata/data_audit.md`, `reports/etl_quality.md`, `reports/model_comparison.md`, `reports/poi_coverage.md`, а также конфигурации и версии снимков.

## 9. Отдельное направление: зарегистрированные инциденты в такси

Для taxi/rideshare-specific crimes нельзя использовать общие записи Chicago Crimes как готовую разметку: сначала подтвердить доступность специализированных police codes или запросить обезличенную выборку у Chicago PD. В отсутствие доступных меток основная задача **Mobility → Crime** остаётся воспроизводимой на открытых данных. Из-за редкости событий taxi-specific analysis целесообразно начинать с описательной статистики, а не индивидуальной модели поездки.

## 10. Ограничения и дальнейшие расширения

1. Районный **OD уже реализован**: `od_area_day.parquet`, каузальные окна 7/28 дней и графовые контроли. Следующий отдельный тест — связи H3 ↔ район + районный OD, без выдуманных hex-to-hex поездок.
2. Историзировать POI и Bronze snapshots; добавить контроль схем источников и проверку completeness.
3. H3 mapping crime уже реализован в `research/chicago/datasets/h3.py`; не приписывать поездки, известные только на уровне района, конкретным гексагонам без оценки неопределённости.
4. Категориальные H3-таргеты подготовлены; протокол покрытия — [H3 categories](chicago_h3_category_coverage.md). Area-level cold start — отдельное расширение.
5. Добавить сравнительные карты, POI density, day/area heatmaps, top-K overlap с EWM, stability by folds.

## 11. Графовая сеть на Чикаго — `research.chicago.graph` (реализовано)

Гетерогенный реляционный граф из открытых данных (диаграммы: `docs/chicago_graph_research.md` §4;
без идентификаторов пассажиров/поездок — в отличие от недоступного графа inDrive, рис. 4):

**Узлы и рёбра** (`--stage build`, артефакты в `data/chicago/graph/` с sha256-манифестом источников):
- 77 районов (Community Areas) + 5 узлов POI-категорий (amenity/shop/tourism/leisure/office);
- смежность районов по общей границе (rook, без угловых касаний, симметричные направленные рёбра);
- рёбра район→POI-категория с весом `log1p(count)`, нормированным по каждому направлению;
- опциональные OD-рёбра (`--with-od`): опубликованные потоки ridеshare/taxi за окна `[t−7,t)` и `[t−28,t)`,
  top-8 исходящих по 28-дневному объёму (минимум 10 опубликованных поездок), без самоциклов;
  непубликуемые пары не считаются нулями — пропуски учитываются флагами покрытия.

**Модели** (`--stage model`; LightGBM в отдельном процессе, затем torch):
- бейзлайны: LightGBM (poisson, early stop по PAI@5% на валидации) в двух режимах (matched / no_poi) и EWM-30;
- `RelationalEncoder`: двусторонний message passing район↔POI + независимая реляция смежности + до 4 OD-матриц,
  ансамбль по 3 сидам; идентичные Gold-признаки и train-only предобработка (нормировка + флаги пропусков) для всех моделей;
- варианты: `gnn`, `no_poi_edges`, `no_adjacency`, `no_od`, `shuffled_od` (перестановка OD с сохранением степеней,
  seed 123, аудит в `od_rewire_audit.json`), `node_features` (MLP без графа), `no_poi`.

**Протоколы**: `full` и `spatial_holdout` (16 районов, seed 42, вся криминальная история скрыта, включая val/test).

**Метрики**: территориальный PAI@1/5/10% (как в §7), paired day-block bootstrap (10k) против `lgb_matched` и EWM-30;
граф против абляций; no-POI-оценка обязательна из-за look-ahead текущего OSM-снапшота. Отчёты:
`data/chicago/reports/hetero_graph/{report.md,metrics.json,run_manifest.json}`, предсказания — `results/hetero_graph/`.

**Запуск** (сбор графа локально из Gold; обучение — на облачной VM, как для B0–B5):

```bash
uv run -m research.chicago.graph --stage build --with-od  # граф из Silver/Gold, data/chicago/graph/
uv run -m ops.setup_cloud --run --run-module research.chicago.graph \
    --run-args "--stage model --out data/chicago" --data-path data/chicago \
    --pull --pull-results --results-path data/chicago    # LightGBM + GNN + отчёт на VM
```

Ключевые ограничения те же, что в §6/§10: такси отсутствует в train-2023; OSM — текущий снапшот;
раскрытие OD неполное; bootstrap не корректирует серийную зависимость и множественные сравнения.

---

**Статус:** план реализован (`pipelines.chicago.etl`: bronze→silver→gold + B0–B5, обучение на VM — см. шапку;
графовая сеть — `research.chicago.graph`, §11). Реальные запросы к Chicago Data Portal и Overpass проверены
интеграционно при запуске 2026-11-16.
