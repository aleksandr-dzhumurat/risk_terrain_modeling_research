# Мехико / CDMX: implementation plan для crime forecasting и risk terrain modeling

Дата: 2026-11-23. Статус: **реализация проверена на синтетических данных; загрузка
и аудит реальных источников ожидают разрешения**.
Формат согласован с [планом Toronto](toronto_implementation_plan.md).

Текущий интерфейс и форматы входов: [CDMX offline runbook](../pipelines/mexico_city/README.md).
Реализованы Bronze → аудит → Silver → Gold, районный и H3 support, а также локальный
runner для вариантов A–C. Ни один gate по реальным данным не закрыт; GPU/VM не запускались.

Цель — проверить на открытых данных Мехико, что городская среда и пространственный
граф добавляют сверх истории зарегистрированных преступлений. Источник POI и дорожного
графа — **OSM**. DENUE, данные поездок и OD в v1 не входят.
Территория — административная Ciudad de México, не вся агломерация и не Estado de México.

## 1. Источники и уровень подтверждения

Официальные страницы и схемы проверены 2026-11-23; фактические CSV не скачивались.
Часть страниц каталога отвечает с timeout, поисковые копии имеют разные даты.
Ни полный последний год, ни точность координат, ни уникальность строк пока не подтверждены.

| Источник | Назначение | Что проверить при реализации |
|---|---|---|
| [FGJ: Carpetas de investigación](https://www.datos.cdmx.gob.mx/es/dataset/carpetas-de-investigacion-fgj-de-la-ciudad-de-mexico) | Основной набор: записи расследований, история заявлена с января 2016 | Полные периоды, определения строк, пересмотры и текущие URL ресурсов |
| [Пример схемы FGJ за 2018](https://www.datos.cdmx.gob.mx/es/dataset/carpetas-de-investigacion-fgj-de-la-ciudad-de-mexico/resource/00fa9673-8828-4891-a68a-bf7d64af2b69) | Даты, типы, география | Совпадение схем между годами; нельзя считать одну схему универсальной |
| [Víctimas en carpetas](https://datos.cdmx.gob.mx/dataset/victimas-en-carpetas-de-investigacion-fgj) | Только справка о другой единице наблюдения | Не объединять число потерпевших с основным crime target |
| [Alcaldías](https://www.datos.cdmx.gob.mx/en_AU/dataset/alcaldias) | Официальные полигоны 16 районов, геостатистическая версия 2020 | Resource ID, CRS, коды и хэш конкретного файла |
| [Каталог colonias](https://datos.cdmx.gob.mx/ne/dataset/catalogo-de-colonias-datos-abiertos) | Возможная дополнительная география | Перекрытия, пробелы, стабильные ID; названия сами по себе не ключ |
| [Geofabrik Mexico](https://download.geofabrik.de/north-america/mexico/index.html) | PBF → CDMX с буфером | Конкретный extract, дата состояния и наличие исторического snapshot |
| [CKAN API guide](https://docs.ckan.org/en/2.11/api/index.html) | Обнаружение и фиксация ресурсов | Наличие action API/DataStore на самом портале проверяется отдельно |

Из схемы FGJ известны группы полей: `fecha_inicio/hora_inicio`,
`fecha_hecho/hora_hecho`, `delito/categoria_delito`, `competencia`,
`fiscalia/agencia/unidad_investigacion`, `colonia_hecho/colonia_catalogo`,
`alcaldia_hecho/alcaldia_catalogo`, `municipio_hecho`, `latitud/longitud` и компоненты дат.
Сохранять **все** поля и словари, включая неизвестные будущие поля, без ограничения
выгрузки этим списком. Наличие публичного стабильного ID расследования не подтверждено.

Официальный каталог предупреждает о пересмотрах истории и переклассификации.
Удаление уличных колонок с мая 2022 не означает, что географическая точность остальных
полей неизменна. Сохранить уведомления, data dictionary, license metadata и даты получения.
Карточки FGJ/границ указывают CC-BY-4.0-ESP; зафиксировать условия каждого ресурса.
Для OSM сохранить ODbL и атрибуцию contributors/поставщика extract.

## 2. Исход, единица наблюдения и время

### Основной контракт v1

Прогнозировать по территории число **публичных FGJ-записей выбранного crime universe
по дню открытия расследования** (`target_clock = investigation_open_day`).
Не называть их уникальными физическими преступлениями или числом потерпевших.
Если словарь и аудит докажут единицу «одно дело», это уточнение фиксируется в протоколе.

1. Канонический источник — актуальные годовые FGJ-файлы либо накопительный файл,
   но не их конкатенация. Второе представление использовать только для сверки.
   Архив PGJ и дореклассификационные выгрузки не добавлять к актуальным данным.
2. Технический ключ строки: `(snapshot_id, resource_id, row_number)`;
   отдельно хэш исходной строки для аудита. Ни хэш, ни CKAN `_id` не считать
   стабильным идентификатором дела между обновлениями без проверки.
3. Идентичные по опубликованным значениям строки могут означать разные дела.
   Без достоверного ключа **не удалять их автоматически**. Удалять только доказанное
   повторное получение той же позиции источника; публиковать долю identical-row groups.
4. Сверить единицы записей с документацией и итогами по году/категории. Если семантика
   противоречива, остановить построение target до уточнения, не изобретать case ID.
5. Каждая сохранённая строка имеет один основной нормализованный тип или `other`.
   Тогда total равен сумме эксклюзивных категорий; при выявлении multi-label структуры
   пересмотреть этот инвариант явно, не брать Toronto-контракт автоматически.

Вторичный retrospective-трек — день события (`fecha_hecho`). Для прогноза дня `t`
использовать только записи с днём открытия `< t`; позднее открытые расследования
не добавлять задним числом во входы. Такой as-of builder нужен и для EWM.
Окончательные labels occurrence-day строятся по pinned snapshot, с анализом лага и
зрелости последних периодов. Дата открытия не является датой публичной публикации.
Без архивных снимков нельзя восстановить фактическую доступность и историю изменений:
оба трека остаются ретроспективными.

Наивные даты/часы интерпретировать по проверенному словарю и `America/Mexico_City`;
UTC не назначать автоматически. Сохранять исходный текст, parse status и date-only
значения. Использовать актуальную IANA tzdata, проверить периоды до/после изменения
режима DST в 2022 и неоднозначные часы; для дневного target не требовать выдуманного часа.

## 3. P0 — аудит и предобъявленный протокол

Артефакты: `data/mexico_city/reports/source_audit/report.md`, QC CSV/JSON,
`research/mexico_city/configs/protocol_v1.json` после реализации.

- Каталог ресурсов: годы, размер, реальный диапазон `fecha_inicio` и `fecha_hecho`,
  кодировка/разделитель, schema hash, есть ли накопительные/архивные дубли ресурсов.
  Не доверять году в названии или описанию (в каталоге встречаются несогласованные даты).
- Объёмы по месяцам/типам; missing/invalid даты, отрицательные и длинные лаги,
  identical-row multiplicity, изменение классификации по годам. События могут быть
  старше 2016: история выгрузки и временной диапазон происшествий — разные понятия.
- География: пропуски, (0,0), перепутанные координаты, точки вне CDMX, кластеры на
  центроидах районов/colonias, обрезанная точность, резкие изменения геокодирования.
  Ошибки не исправлять перестановкой или nearest join без отдельного правила/флага.
- Сопоставить геометрию с `alcaldia_hecho` и `alcaldia_catalogo`. Каталожное назначение
  может быть производным от координат, поэтому его совпадение не доказывает точность.
- `год × alcaldía × категория`: число записей, координатное покрытие и исключения.
  Для H3 res8/res9: число клеток в районе, число активных клеток, доля пустых cell-days,
  квантили наполненности и концентрация записей на повторяющихся точках.
- Отдельно оценить пригодность crime universe: уличные кражи/разбои, кражи автомобилей,
  насильственные события — кандидаты. Финальный versioned mapping из `delito` выбрать
  по определениям и train-покрытию. Fraud/киберсобытия и ДТП не смешивать с уличным
  hotspot target без отдельной постановки. Не выбирать категории по test-PAI.

Предложенный split: train 2016–2021, validation 2022, test 2023–2024 **при подтверждённой
полноте**. Если полон 2025, допустим до обучения зафиксировать train 2016–2022,
validation 2023, test 2024–2025. Иначе — последние два полных года test, предыдущий
validation. Порог зрелости occurrence-day оценить только на train и зафиксировать.
Незавершённый 2026 исключить из подтверждающего test. Пандемийный период и смены
классификатора оставить видимыми в отчёте; не исключать из-за плохих метрик.

**Gate P0:** утверждены единица строки, crime mapping, clocks, годы, география,
политика identical rows/пропусков. При неполноте последнего периода выбрать честный
доступный диапазон; дата обновления metadata сама по себе не закрывает gate.

## 4. P1 — Bronze: полные воспроизводимые выгрузки

Новые модули: `pipelines/mexico_city/{sources,ckan,etl}.py`.

1. Обнаружить dataset/resource IDs через доступный CKAN action API (`package_show`)
   или официальный каталог. Сохранить полный metadata JSON/HTML и словари.
2. Основной путь — raw CSV целиком, потоковая загрузка с timeout, retry/backoff,
   временным файлом и атомарным завершением. Resume по HTTP Range только при
   подтверждённой поддержке и неизменном ETag/ресурсе; иначе начать файл заново.
3. Если доступен только DataStore, проверять capability, count и пагинацию по
   стабильному ключу текущего snapshot; `success=false`/truncation — ошибка.
   Не предполагать, что DataStore автоматически содержит весь downloadable CSV.
4. Скачать все поля всех выбранных ресурсов; никакой bounding-box фильтрации в Bronze.
   Сохранить header, исходные байты, encoding/delimiter diagnostics и parse failures.
5. Сверить размер/хэш, количество строк, ranges и metadata до/после загрузки.
   Обновление ресурса в процессе чтения делает snapshot incomplete до повторной проверки.
6. Зафиксировать canonical resource coverage: одна строка источника не должна попасть
   одновременно из годового и накопительного ресурса. Сверка двух представлений
   выполняется по multiset строк с учётом multiplicity, не простым `unique()`.
7. Новый refresh = новый полный snapshot с отчётом распределений и multiset changes.
   Без стабильного ID не заявлять точный список изменённых дел; это не append-only ingest.

Структура: `data/mexico_city/bronze/snapshots/<snapshot_id>/` с raw crime,
boundaries, OSM provenance и `manifest.json` (URL/resource IDs, fetched/state dates,
hashes, schema, coverage, status). Незавершённые загрузки не активируются.

**Gate P1:** все файлы/части проверены, годовое покрытие согласовано, metadata lineage
сохранён, повторный запуск не перезаписывает complete snapshot.

## 5. P2 — Silver и географические уровни

Новые модули: `pipelines/mexico_city/{silver,geography,versions}.py`.

| Таблица | Контракт |
|---|---|
| `crime_records.parquet` | Строки FGJ с provenance, обеими датами, исходной/нормализованной категорией и QC |
| `record_geography.parquet` | Опубликованная точка, source/catalog/point-derived alcaldía, H3 и флаги |
| `quarantine.parquet` | Непригодные для конкретной цели записи с причиной; не скрытое удаление |
| `alcaldias.parquet` | 16 полигонов со стабильными кодами, фиксированная версия и площадь |
| `colonias.parquet` | Опциональная версия полигонов; не обязательна для H3 MVP |
| `osm_pois.parquet` | OSM IDs/types, исходные теги/геометрии, категории и snapshot |

Одна строка может быть пригодна для района и непригодна для H3: разделить validity
по clock/geography/target. Quarantine не вычитать повторно из разных категорий потерь.
Сохранять граф сверки raw → parsed → выбранный universe → spatial support → tensors.

Для районного контроля использовать нормализованную `alcaldia_hecho`, если значение
валидно; `alcaldia_catalogo` и point join — отдельные поля/контроли. Политику fallback
зафиксировать до обучения. Точки вне границы не притягивать к ближайшему району.
Не геокодировать удалённые уличные адреса и не считать координаты точными без evidence.

Основной пространственный кандидат — **H3 res8**, res9 — sensitivity после train-аудита.
Только 16 alcaldías недостаточно для тонкого hotspot-ранжирования: при бюджете 5% один
крупный район может сильно превысить бюджет. Районы остаются data/ETL и model smoke
контролем; основной H3 benchmark допускается лишь после проверки координат.
Если H3 не проходит QC, выпустить районный результат с ограничениями, не объявлять
успех пространственного MVP. Colonias/AGEB — отдельная будущая альтернатива.

Universe H3 — геометрическое покрытие CDMX, включая клетки без train-событий.
Заранее фиксировать clipped площади, выбор граничных клеток и водную маску. Южные
малонаселённые/природные территории не удалять по test-плотности преступлений.
Основной full-CDMX support и возможная urban-mask sensitivity должны иметь независимое
географическое определение и отдельные baseline/метрики.

Версии: `data/mexico_city/versions/{silver,gold}/<version>/{data,manifest.json}`.
Gold фиксирует Silver/OSM/boundary versions; research package — все хэши. Ошибка
сборки не переключает active; внутри run только pinned paths, без mutable ссылок.

## 6. P3 — OSM, признаки Gold и отношения графа

OSM — единственный POI-источник v1. Использовать версионированный общий словарь,
сопоставимый с Chicago/Toronto: amenity/shop/tourism/leisure/public_transport;
смысловые группы transport, nightlife, retail, food, education, health, parks.
Исходные теги сохранять, редкие подкатегории выбирать на train, multi-tag policy явная.
POI nodes/ways/relations: согласованный dedup, геометрия и точка-представитель.
Пустой POI-набор не доказывает отсутствие объектов в реальном городе.

Обрезка OSM с буфером ≥ максимального радиуса признаков (кандидаты 250/500/1000 м).
Буфер включает соседнюю за административной границей среду, но не расширяет crime
target за пределы CDMX. Расстояния/площади — в подходящей метрической CRS, например
EPSG:32614 после проверки входной CRS; не использовать Lima EPSG:32718.

Два режима: исторический OSM до конца train и latest как явно retrospective.
Недоступность исторического snapshot не блокирует history-only baseline. Для строгого
сравнения не подменять historical текущим PBF; дата OSM-редактирования не дата открытия POI.

Gold/research package:

- `days.parquet`, `node_index.parquet`, `crime_type_index.parquet`,
  `crime_total.npy`, `crime_categories.npy`, `static_features.npy`, `calendar.npy`,
  `observed_masks.npz`, `graph_static.npz`, manifest и coverage report.
- Полный ежедневный индекс, нули только на подтверждённо покрытых днях.
  Дата открытия определяет основной target; future `fecha_hecho` и административные
  сведения конкретного будущего расследования не становятся input features.
- Среда: POI counts/density, nearest-category distance, counts в радиусах;
  расстояния считать от фиксированных точек пространственной сетки/территории,
  не от будущего crime. Нормализация, vocabulary и подбор радиусов — только train/val.
- Календарь Мексики/CDMX с versioned правилами; не наследовать US/Ontario holidays.
- Граф H3-neighbours; отдельно POI similarity и learned adjacency. Районный — общие
  границы. Не соединять клетки через административную принадлежность неявно.
- H3 ↔ alcaldía — следующая иерархическая абляция с весами площади пересечения,
  включая обратное отношение. Это не OD и не измеренные потоки людей.
- OSM-дороги — последующее расширение: плотность перекрёстков, связность и сетевые
  расстояния до POI. Привязка к сегментам и street-level target не входят в MVP.
- Нет mobility/OD: не заполнять Chicago taxi/rideshare channels нулями как наблюдения.

**Gate P2/P3:** известны причины всех исключений; total/category/tensor counts сходятся
по утверждённой единице. География и покрытие выбраны до просмотра test-качества.

## 7. P4 — матрица экспериментов

| Очередь | Варианты | Что устанавливаем |
|---|---|---|
| A | Static train-map, weekday mean, EWM-30, GRU L28, TCN L28 | Сила собственной истории и временной динамики |
| B | Environment-only regularized Poisson/NB GLM; history-only vs history+OSM в LightGBM и GRU | Добавочный сигнал среды сверх истории |
| C | GRU+OSM vs тот же encoder/head + один SAGE/GCN слой | Добавочный сигнал обмена сообщениями |
| C-controls | Self-only, physical neighbours, rewired, dense; без OSM, shuffle OSM | География/среда против ёмкости и статической карты |
| D, условно | STGCN/DCRNN, Graph WaveNet, ST-SHN; H3 ↔ alcaldía | Перенос подтверждённого эффекта в более сложные модели |

Районный smoke → H3 A → B → C. D только после отчёта C. При вычислительных ограничениях
кандидата GRU/TCN выбрать по validation и сохранить обе baseline-конфигурации в отчёте.
Одинаковые дни, clock, support, preprocessing и бюджет обучения для matched comparisons.
Скрининг: максимум 3 конфигурации на обучаемый arm; финалы 3 seeds (0/1/2), общий набор
зафиксировать до единственного confirmatory test. Дальнейшая настройка — exploratory.

GLM по среде — RTM-style baseline, не заявленная реплика RTMDx. Count outcome и
интенсивность по площади — разные постановки; offset использовать только с явным
определением. Без данных экспозиции нет оценки риска на поездку/пешехода или вероятности
пострадать конкретному человеку. Для count calibration EWM использовать только train.

## 8. Оценка и критерии вывода

- Primary H3: PAI@5% / hit-rate при фактическом бюджете площади. Secondary: 1%/10%,
  MAE, Poisson deviance, категории и calibration. Выбор score-ranking, crossing-cell
  правило, tie-break, обработка no-event дней и формула агрегации заранее в protocol.
- Для совместимости начать с Chicago evaluator: ранжирование по count score,
  фактическая площадь selected support. Density-ranking только отдельный вариант.
  В районах обязательно показывать budget overshoot и число выбранных районов;
  «5%» не означает достижимость ровно 5% при 16 неравных полигонах.
- Парные разницы против EWM и matched GRU; 95% интервалы, 10 000 bootstrap-выборок
  временными блоками 7 дней, sensitivity 28 дней. На одинаковых днях и targets;
  seeds не трактовать как независимые дни.
- Статическая train-map, ежедневная изменчивость выбранных клеток, overlap top-k
  обязательны: более точная статическая карта не доказывает улучшение динамики.
- Районы/H3 и города не ранжировать по сырым PAI без сопоставимого support и единиц.
  Дополнительно сравнить относительные gains против собственных контролей.
- Показать по split/type/району долю локализованных записей, исключения, лаги и
  чувствительность к скоплениям на центроидах. Spatial holdout — отдельная фаза.
- Классификатор FGJ не считать эквивалентом Chicago/TPS. Cross-city mapping — отдельный
  проверяемый артефакт; результаты по специфическим локальным типам сохранить.

«OSM полезен» — по одинаковой модели с/без среды; «граф полезен» — против matched
non-graph и контролей рёбер. Если контроли не отделяют объяснения, вывод — «механизм
не установлен». Дневная history-only победа сама по себе не подтверждает вклад RTM.

## 9. План изменений кода и проверки

| Путь | Реализация |
|---|---|
| `pipelines/mexico_city/` | CKAN/CSV adapter, аудит, temporal/category mapping, geography, OSM, версии |
| `research/mexico_city/{main,dataset,protocol}.py` | Городской CLI и контракты без Chicago constants |
| `research/mexico_city/configs/` | Зафиксированные protocol/model JSON и VM shell-очереди |
| `research/common/` | Только необходимые общие windows/metrics/provenance с compatibility wrappers |
| `research/chicago/models/` | Переиспользовать вычислительные блоки после проверки размерностей |
| `tests/test_mexico_city_*.py` | Fixtures источника, дата/география/единица строки, причинность и версии |

Не копировать Chicago builder/WindowData без адаптации: там 77 районов, US calendar,
фиксированные mobility features. Lima OSM привязан к Peru URL, Lima paths и UTM 18S.
Извлечение общего кода не должно менять прежние Chicago inputs/predictions на fixtures.
Если Toronto-адаптер к моменту реализации готов, переиспользовать общие части;
существование плана Toronto не считать наличием кода.

Обязательные тесты:

1. CSV: BOM/encoding/delimiter, quoted multiline, schema drift, malformed rows;
   полный файл против DataStore, HTTP/JSON ошибки, retry/resume и mutable resource.
2. Canonical resources: годовой+накопительный не дают двойного счёта; одинаковые
   значения двух разных строк сохраняются, повторная загрузка той же части — нет.
3. Даты: day-first/ISO по явной схеме, null/date-only, несовместимые компоненты,
   лаг регистрации, DST до/после 2022; нет future-opening leakage.
4. География: вне CDMX/Estado de México, null/zero/swapped coordinates, boundary point,
   конфликт source/catalog/join, centroid clusters; counts и clipped площади H3.
5. OSM: nodes/ways/relations, dedup, multi-tag mapping, buffer, metric distances,
   historical/latest pinning и отсутствие target-location features.
6. Причинность: окно `[t-L,t)`, warmup, train-only vocabulary/scalers/graphs;
   future perturbation, EWM reference, missing≠zero и save/load parity.
7. Версии: refusal to overwrite, hashes, incomplete build не переключает active.
8. CPU smoke fit/predict/checkpoint; CUDA smoke и чанкинг перед VM-очередью.

## 10. Порядок реализации и definition of done

| Этап | Зависимость | Результат |
|---|---|---|
| P0–P1 | Доступные FGJ CSV/metadata | Полный pinned Bronze, source audit и утверждённая единица |
| P2 | Gate P0/P1 | Версионный Silver, категории/даты/география, coverage tables |
| P3 | Silver + OSM | Gold/research package, H3 support и QC gate |
| P4-A | Проверенные tensors | Районный smoke и H3 baseline report |
| P4-B/C | Baseline + OSM | Парные абляции среды/графа, uncertainty и compute report |
| P4-D | Вывод C | Отдельное решение о сложных архитектурах и иерархии |

CLI после проверки источников. Указанные JSON — подготовленные оператором планы;
`--dry-run` не обращается к сети. Реальная сетевая загрузка требует отдельного `--allow-download`.

```bash
uv run -m pipelines.mexico_city.etl --stage bronze --snapshot-id cdmx_snapshot --plan source_plan.json --dry-run
uv run -m pipelines.mexico_city.etl --stage audit --bronze-snapshot cdmx_snapshot --plan boundary_plan.json
uv run -m pipelines.mexico_city.etl --stage silver --bronze-snapshot cdmx_snapshot --version cdmx_s1 --plan approved_plan.json
uv run -m pipelines.mexico_city.etl --stage gold --silver-version cdmx_s1 --support alcaldia --version cdmx_g1
uv run -m research.mexico_city.main build --gold-version cdmx_g1 --protocol frozen_protocol.json --dataset-version cdmx_v1
uv run -m research.mexico_city.main check --dataset-version cdmx_v1
uv run -m research.mexico_city.main train --dataset-version cdmx_v1 --config research/mexico_city/configs/gru_L28.json --experiment-id smoke --run-id gru_s0
```

ETL/QC/EWM и небольшой smoke локально. До тяжёлого запуска измерить время эпохи,
память и predict, затем оценить GPU-hours очереди. Не обещать стоимость/часы H100 без
пилота; сохранить модель GPU, training/inference seconds и суммарное время.
Перед VM-деплоем весь набор: `uv run python -m unittest discover -s tests`.
Запускать shell-файлы, без inline JSON по SSH; после деплоя checksum и проверка GPU.
Один локальный bounded watcher, `ARM_DONE` после артефактов, `CDMX_QUEUE_DONE` только
при полном успехе, exit code в status. При preemption скачать готовое и сообщить,
не пересоздавать VM и не перезапускать обучение автоматически.

Результаты immutable: `data/mexico_city/results/<track>/<experiment_id>/<run_id>/`;
resume явно. Сохранять protocol/config, pinned manifests/hashes, logs/checkpoints,
per-seed/ensemble predictions, metrics и paired comparisons.
Отчёты: `data/mexico_city/reports/{source_audit,baseline,osm_graph}/report.md`.

**Готовность v1:** воспроизводимый Bronze→Silver→Gold, проверенная единица подсчёта,
замороженный протокол, H3 A–C при пройденном географическом QC, районный контроль,
интервалы и отчёт по OSM/coverage/compute. Если география не проходит gate — закончить
ETL/районный baseline и отчёт о блокере, не подменять этим выполненный H3 benchmark.
Иерархия, road-level и широкая матрица архитектур остаются следующими итерациями.
