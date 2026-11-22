# Интеграция OSM: реализация

> **Статус (2026-11-12): реализовано.** Код в `pipelines.lima.osm` (стадии `osm`, `osm-silver`, `gold` в `pipelines.lima.sidpol`); карта — `uv run -m pipelines.lima.map --poi policia`. Результаты — в разделе 8. Справка по альтернативам (PostGIS/Overpass/Nominatim/BigQuery) — раздел 7a.

**Область:** этот документ описывает POI-конвейер Лимы. H3-дороги и графы — `crime_h3/osm_features.py`; Chicago POI — `pipelines.chicago.etl`.

**Цель:** дать каждой точке преступления из `data/lima/silver/delitos/` контекст места: что рядом (метро, рынок, банк, бар, школа…) и насколько близко. Это нужно, чтобы отличать реальные горячие точки от «точек-заглушек» (см. `coord_apilada`) и для моделей.

---

## 1. Что выбрано

**pyrosm → Parquet** (Python, без серверов): весь проект уже на Parquet + polars; ~119k точек преступлений и ~30k POI легко джойнятся в памяти. Локальный дамп Geofabrik вместо Overpass — без лимитов, воспроизводимо (снимок с датой). Геокодинг не нужен (координаты уже есть у SIDPOL), БД не нужна.

Проверено: `osmium` в Homebrew, `pyrosm 0.29.0` ставится под Python 3.13 без компиляции.

## 2. Слои и файлы

```
data/lima/
  bronze/osm/
    snapshot=YYYY-MM-DD/peru-latest.osm.pbf     # дамп Geofabrik как есть
    snapshot=YYYY-MM-DD/lima.osm.pbf            # вырезка по bbox (osmium)
  silver/osm_pois/
    snapshot=YYYY-MM-DD/part-0.parquet          # POI Лимы: одна строка на объект
  gold/delitos_contexto/
    anio=YYYY/mes=MM/part-0.parquet             # silver/delitos + признаки близости к POI
```

Bronze версионируется по дате снимка (`Last-Modified` Geofabrik), а не перезаписывается: расчёт можно повторить на старом снимке. Старые `peru-latest.osm.pbf` можно удалять, оставляя только `lima.osm.pbf`.

Bbox — тот же, что в `pipelines.lima.sidpol` (`BBOX`), охватывает Ancón и Santa Rosa:

```bash
wget https://download.geofabrik.de/south-america/peru-latest.osm.pbf   # ~257 МБ
# osmium: brew install osmium-tool / apt install osmium-tool
osmium extract -b -77.25,-12.55,-76.60,-11.55 peru-latest.osm.pbf -o lima.osm.pbf --overwrite
```

Можно резать и точно по полигону города: `osmium extract -p lima.geojson` (в проекте используется bbox — полигоны всех 43 районов Лимы в одном файле нет).

## 3. Silver `osm_pois`: схема и категории

| Колонка | Тип | Описание |
|---|---|---|
| `osm_id` | String | `node/123`, `way/456`, `relation/789` |
| `categoria` | String | категория проекта (таблица ниже) |
| `tag_key`, `tag_value` | String | исходный тег OSM, например `amenity` / `bank` |
| `nombre` | String | `name`, может быть null |
| `latitud`, `longitud` | Float64 | точка для node, центроид для way/relation |
| `area_m2` | Float64 | площадь для полигонов (парки, рынки), иначе null |
| `geometry_wkb` | Binary | полигон в WGS84 (WKB); gold считает по нему расстояние до края |
| `snapshot_date` | Date | дата снимка OSM |

Категории задаются списком правил `(тег, значение, категория)` — первое совпадение выигрывает (`pipelines.lima.osm.RULES`):

| `categoria` | Теги OSM | Зачем |
|---|---|---|
| `transporte` | `public_transport=station`, `railway=station`, `amenity=bus_station`, `highway=bus_stop` | кражи у остановок, Metropolitano, Línea 1 |
| `mercado` | `amenity=marketplace`, `shop=supermarket`, `shop=mall` | кражи в местах скопления людей |
| `banco` | `amenity=bank`, `amenity=atm` | грабежи у банкоматов |
| `ocio_nocturno` | `amenity=bar`, `pub`, `nightclub` | ночные грабежи |
| `restaurante` | `amenity=restaurant`, `cafe`, `fast_food` | |
| `educacion` | `amenity=school`, `university`, `college` | |
| `salud` | `amenity=hospital`, `clinic`, `pharmacy`, `shop=chemist` | |
| `policia` | `amenity=police` | проверка гипотезы «заглушка = координата комиссарии» |
| `parque` | `leisure=park` (площадь ≥ 200 м²) | |
| `gimnasio` | `leisure=fitness_centre` | |

Дедупликация: одинаковые `categoria` + `nombre` в пределах 30 м схлопываются (node внутри здания way) — `pipelines.lima.osm.dedup`.

**Дороги не берём** (решение): линейные объекты `highway=*` не загружаются — только `highway=bus_stop`, это точечный объект транспорта. Вернуться к дорогам можно, если понадобится объяснять «линии» краж вдоль проспектов. (Дорожная сеть как граф появилась позже в `crime_h3/osm_features.py` и `A_road.npz` — отдельный слой для моделей H3.)

## 4. Gold `delitos_contexto`

На каждую строку silver/delitos и для каждой категории POI:

- `dist_<categoria>_m` — расстояние до ближайшего объекта (для полигонов — до границы, 0 внутри);
- `n_<categoria>_50m` — сколько объектов в радиусе 50 м (`POI_RADIUS_M`).

Расчёт: `shapely.STRtree` по дереву на категорию, плоские расстояния в UTM 18S (EPSG:32718). Признаки считаются один раз на уникальную координату, затем джойнятся обратно к строкам. Строки без координат остаются с null, общее число инцидентов не меняется.

**Почему 50 м:** «тот же квартал / то же место», сопоставимо с погрешностью координат SIDPOL и размером здания. В `ubika` радиус entorno — 500 м, признаки двух проектов напрямую не сравнивать.

## 5. Запуск

```bash
uv run -m pipelines.lima.sidpol --stage osm         # bronze: скачать дамп (если снимку > 30 дней) + osmium extract
uv run -m pipelines.lima.sidpol --stage osm-silver  # lima.osm.pbf → silver/osm_pois
uv run -m pipelines.lima.sidpol --stage gold        # silver/delitos × silver/osm_pois → gold/delitos_contexto
uv run -m pipelines.lima.sidpol                     # все стадии вместе
```

- Обновление: Geofabrik пересобирает дамп ежедневно, но для POI раз в месяц достаточно (`REFRESH_DAYS = 30`; `--refresh` — принудительно).
- Скачивание — `requests` потоком с атомарным `replace`; `osmium` — через `subprocess` (нет → понятная ошибка `brew install osmium-tool`, без тихого fallback).
- Зависимости: `pyrosm shapely pyproj` (в `pyproject.toml`).

## 6. Примеры кода

### Прочитать POI и посмотреть категории

```python
import polars as pl

pois = pl.read_parquet("data/lima/silver/osm_pois/snapshot=*/part-0.parquet")
pois.group_by("categoria").len().sort("len", descending=True)
pois.filter(pl.col("categoria") == "transporte").select("nombre", "latitud", "longitud")
```

### Признаки для произвольных точек (без gold)

`poi_features` — самостоятельная функция: расстояние до ближайшего объекта каждой категории и счётчик в радиусе 50 м для любого массива координат:

```python
import polars as pl
from osm import poi_features, latest_snapshot, SILVER

pois = pl.read_parquet(latest_snapshot(SILVER, "part-0.parquet") / "part-0.parquet")
feats = poi_features(
    lat=pl.Series([-12.046, -12.121]),       # два адреса в Лиме
    lon=pl.Series([-77.043, -77.030]),
    pois=pois,
)                                            # {"dist_parque_m": [...], "n_parque_50m": [...], ...}
```

### Join золотых признаков к своим строкам

```python
import polars as pl

gold = pl.read_parquet("data/lima/gold/delitos_contexto/anio=*/mes=*/part-0.parquet")
crime_ctx = gold.filter("tiene_ubicacion").select(
    "id_dgc", "categoria",
    "dist_transporte_m", "n_transporte_50m",
    "dist_ocio_nocturno_m", "dist_policia_m",
)
# у 25.7% локализованных преступлений парк ≤ 50 м (раздел 8):
crime_ctx.with_columns(pl.col("dist_parque_m").is_null())
```

### Полигоны: точное расстояние до края

Gold использует WKB-геометрию из silver, не «круг той же площади»: центроид рынка может быть дальше 50 м от точки у входа. Загрузить и посчитать самому:

```python
import polars as pl, shapely
from osm import poi_geometries_utm

pois = pl.read_parquet("data/lima/silver/osm_pois/snapshot=*/part-0.parquet").filter(
    pl.col("categoria") == "parque")
geoms = poi_geometries_utm(pois)             # полигоны в UTM 18S (метры)
areas = shapely.area(geoms)                  # контроль против area_m2
```

### Слой POI на карте

```bash
uv run python -m pipelines.lima.map --poi transporte,policia  # POI поверх карты преступлений
```

## 7. Проверки и лицензия

Сделано и зелёное: счётчики по категориям (§8), дедуп, bbox-фильтр, уникальность ключа gold, точность расстояний (300 случайных точек против полного перебора, расхождение ≤ 0.05 м), слой `--poi` в `pipelines.lima.map`. Сверка с Overpass-счётчиками `ubika` не выполнена — требует доступа к её базе (Neon).

Данные OSM © участники OpenStreetMap, ODbL. В производных таблицах и на картах указывать атрибуцию; публикация gold-таблицы как базы данных попадает под share-alike.

## 7a. Справка: альтернативы, если проект перерастёт Parquet

Выбранный путь (A: pyrosm → Parquet) покрывает текущие объёмы (~119k преступлений × ~30k POI, джойн в памяти за секунды). Если точек станут миллионы или понадобится API — варианты ниже (из исходной заметки `osm_implementation.md`; флаги Docker-образов сверять с их README):

**PostGIS** — SQL и пространственные джойны без памяти:

```bash
docker run -d --name pg -e POSTGRES_PASSWORD=pass -p 5432:5432 postgis/postgis
osm2pgsql -d postgres -U postgres -H localhost -W --create --slim -G --hstore lima.osm.pbf
```

```sql
-- POI в радиусе 100 м от точки
SELECT name, amenity, shop
FROM planet_osm_point
WHERE ST_DWithin(way::geography,
      ST_SetSRID(ST_MakePoint(-77.0428, -12.0464), 4326)::geography, 100)
  AND (amenity IS NOT NULL OR shop IS NOT NULL);
```

osm2pgsql по умолчанию хранит геометрию в EPSG:3857 — либо `ST_Transform`, либо грузить с `--latlong`.

**Свой Overpass API** (запросы без лимитов публичного):

```bash
docker run -d -p 12345:80 -e OVERPASS_MODE=init \
  -e OVERPASS_PLANET_URL=file:///data/lima.osm.pbf -v $(pwd):/data wiktorn/overpass-api
```

**Свой Nominatim** (геокодинг / reverse) — не нужен сейчас (координаты у SIDPOL уже есть):

```bash
docker run -d -p 8080:8080 -e PBF_PATH=/data/lima.osm.pbf -v $(pwd):/data mediagis/nominatim:4.4
# http://localhost:8080/reverse?lat=-12.0464&lon=-77.0428&format=jsonv2
```

**Тайл-сервер** (своя карта-подложка): `overv/openstreetmap-tile-server`; сейчас хватает публичных тайлов OSM в `pipelines.lima.map`.

**BigQuery:** если gold-таблицу понадобится анализировать вне ноутбука — выгрузить `delitos_contexto` в BigQuery и джойнить через `ST_DWithin` (то же, что PostGIS, без сопровождения сервера).

**Обновление дампа:** Geofabrik пересобирает его ежедневно — достаточно перекачивать и перезапускать стадии `osm`/`osm-silver`/`gold`.

## 8. Результаты (снимок OSM 2026-11-11)

Полный прогон: ~16 с при скачанном дампе (Peru 257 МБ ≈ 30 с один раз, вырезка Лимы 26 МБ).

**Silver `osm_pois`:** 30 711 объектов из 31 196 прочитанных (−259 вне bbox / маленькие парки, −226 дублей).

| Категория | Объектов | Доля точек с объектом ≤ 50 м | Медиана расстояния |
|---|---|---|---|
| parque | 7 678 | 25.7% | 100 м |
| restaurante | 6 748 | 13.3% | 193 м |
| educacion | 6 631 | 17.3% | 119 м |
| salud | 3 397 | 10.1% | 211 м |
| transporte | 2 491 | 7.5% | 293 м |
| mercado | 1 606 | 9.6% | 244 м |
| banco | 1 324 | 4.5% | 476 м |
| policia | 344 | 1.3% | 617 м |
| ocio_nocturno | 327 | 1.3% | 933 м |
| gimnasio | 165 | 0.7% | 995 м |

**Gold:** 190 014 строк (= silver/delitos), 132 795 с координатами; у остальных признаки null.

**`coord_apilada` vs полиция:** гипотеза «стопка = адрес комиссарии» **не подтвердилась** — 3% из 1 770 «стопок» ближе 50 м к `amenity=police` (медиана 622 м; оговорка: 344 объекта полиции в OSM на всю агломерацию — покрытие неполное). Порог `STACKED_COORD_MIN = 10` не менялся.

**Отличия от первоначального плана:** расстояние до полигонов точное (shapely), а не через «круг той же площади» (занижал 21.8% против точных 25.8% у парков); `radio_equiv_m` заменена на `geometry_wkb`; дата снимка берётся из `Last-Modified` Geofabrik.

## 9. Дорожные графы для траекторий: Порту и Пекин

Этот пайплайн строит автомобильные графы для `road_gold` и экспертов Phase 2,
а не POI-слои Лимы. В обоих случаях первичные данные — OpenStreetMap, но инструменты
выполняют разные задачи: **Geofabrik** публикует региональные снимки `.osm.pbf`,
а **OSMnx** — библиотека, которая в резервном режиме запрашивает дороги через Overpass
и сама строит граф.

**Основной путь для обоих городов:** датированный PBF Geofabrik → проверка SHA-256 →
локальная сборка через `pyrosm` → `drive.graphml` → сопоставление GPS-точек в `road_gold`.
Для Порту используется вырезка из снимка Португалии по прямоугольнику, приближающему
охват старого графа, а не по границе муниципалитета. Для Пекина используется весь
региональный снимок. URL, хеши PBF и GraphML, границы вырезки и версия сборщика
записываются в манифест графа. OSMnx включается только явно (`--provider osmnx`),
с отдельной версией графа; при ошибке PBF источник автоматически не меняется.

| Город | Снимок Geofabrik для `v2` | Узлы / направленные рёбра `v2` | Доля GPS-точек, сопоставленных в пределах 75 м: `v1` → `v2` |
| --- | --- | ---: | ---: |
| Порту | `portugal-261120.osm.pbf` | 6 693 / 13 856 | 82,95% → 86,08% |
| Пекин | `beijing-261120.osm.pbf` | 165 731 / 411 399 | 91,62% → 91,62% |

Для Порту на тех же GPS-точках сопоставлено на 2 520 202 точки больше (+3,13 п. п.).
Это изменение покрытия дорожного сопоставления, не оценка качества детектора и не
изолированное сравнение OSMnx и `pyrosm`: менялись также границы и источник снимка.
Исторический граф Порту `v1` получен через OSMnx, а Пекин `v1` уже собран из Geofabrik.
Графы и слои `v1` сохранены; `road_gold/v2` переиспользует Silver и Gold `v1`, но для
новых дорожных ID нужны новые эксперты Phase 2. Backbone Phase 1 можно переиспользовать.

Ссылки на снимки, контрольные суммы и команды: [сборка дорожных графов](trajectory_migration.md#сборка-дорожных-графов).

## Консолидация справки

Альтернативы из прежнего `osm_implementation.md` собраны в §7a. Для метрических
PostGIS-запросов геометрию EPSG:3857 сначала преобразовать в EPSG:4326
(`ST_Transform(way, 4326)::geography`), затем использовать расстояние в метрах.
Свой тайл-сервер — отдельный способ подачи подложки, а не источник POI или дорожного графа.
Примерный bbox старой заметки заменён действующим bbox из §2.
