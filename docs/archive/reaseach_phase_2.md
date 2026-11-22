> Историческая спецификация. Сохранена для сопоставления замысла и реализации.
> Размеры тензоров, CLI и статусы ниже относятся к моменту составления плана.
> Действующие команды и контракты: [Lima research](../lima_research.md).
> В частности, текущая res8-сетка содержит 2 120 ячеек; Phase 2 настраивается env-переменными, а не предложенными в плане CLI-флагами.

# Research Phase 2 — новые механизмы для прогнозирования преступности в Лиме

**Статус:** техническая спецификация для research/coding agent · **Версия:** 1.0 · **Дата:** 2026-11-15  
**Выходной файл:** `reaseach_phase_2.md` (написание имени сохранено согласно запросу).  
**Основная задача:** воспроизводимо проверить 10 новых конфигураций, основанных на работах из `combined(1).md`, с единым протоколом оценки, индивидуальными Markdown-отчётами и явной проверкой того, есть ли дополнительный сигнал поверх EWM-30 и статических городских признаков.

> **Важное правило:** это план, а не результаты Phase 2. Ни один положительный эффект не предполагается заранее. Перед реализацией агент обязан проверить фактическую структуру репозитория и датасетов; пути и интерфейсы ниже — требуемый контракт, а не утверждение об уже существующих модулях. Нельзя использовать test для выбора моделей/настроек. Отрицательные результаты публикуются наравне с положительными.

## 0. Основание исследования и мотивация

### 0.1. Подтверждённый контекст Phase 1 / ST-SHN v2

- География: Лима, 2 211 ячеек **H3 resolution 8**, 5 целевых категорий, дневной горизонт `D+1`, историческое окно 28 дней. Проверить неизменность категорий и границ по `categories.json` и исходному dataset manifest. `violencia_familiar` не возвращать без отдельного явно утверждённого изменения постановки.
- Исторический baseline `ewm_30`: **PAI@5% = 8.248** (референс сводного v2-отчёта); пересчитанный `v2_r0_ewm` = **8.238**. Их расхождение — предмет P0-аудита, а не повод выбрать более удобную цифру.
- Full test: `v2_r5_stshn` 8.202, `v2_r3_tcn` 8.198; подтверждённого значимого выигрыша над EWM-30 нет. Confirmatory `v2_r3_tcn − EWM-30 = −0.052`, 95% CI `[−0.142, +0.038]`.
- Spatial cold start: 511 ячеек со скрытой историей. `v2_c0_static` = 6.910; `v2_c4_gated` = 7.740 по матрице, confirmatory paired Δ = **+0.781** с 95% CI `[+0.554, +0.999]` (в сравнении используется иной способ агрегирования: ~7.69). Не смешивать определения метрики.
- Абляции: `TCN no prior` 5.547 против TCN 8.198; `shuffle_time` 8.175; `STGCN self-loops` 8.184 при исходных 8.161. Это мотивирует искать **новые данные/механизмы**, а не только увеличивать сложность GNN. Абляции Phase 1 в основном выполнены на одном seed — причинные выводы ограничены.
- LightGBM temporal/spatial/residual на общем test показали 5.722 / 5.577 / 4.505. До интерпретации перепроверить совместимость subsets, label и score→ranking; в paired CSV встречаются отдельные `test_seen(holdout protocol)` сравнения.
- Отсутствовали rolling-origin и дополнительные geo-folds. В Phase 2 это обязательная часть подтверждения, а не optional enhancement.

**Источники внутри проекта:** `report.md`, `experiment_matrix.csv`, `paired_comparisons.csv`, `evaluation_audit.md`, `evaluation_audit.json`, `report_validation.json`, `STSHN_ARCHITECTURE_EXPERIMENTS.md`, `combined(1).md`, исходный implementation plan и dataset manifest.

### 0.2. Две ветки гипотез

- **H-FULL:** локальная EWM-история не полностью учитывает near-repeat, расстояния по дорожной сети и риск городской среды. Кандидаты: event kernels, network Hawkes, SSRS, HAGEN, GAT и ST-HSL.
- **H-COLD:** статическая морфология города и self-supervised multi-view embeddings позволяют улучшить ранжирование без истории конкретной H3-ячейки. Кандидаты: SSRS + gated, building footprint, CooKIE, RGSCL, ST-HSL и GAT.

**Не считать улучшение на разных evaluation subsets успехом.** Для full-domain primary contrast — тот же EWM на тех же датах/ячейках. Для hidden-domain primary contrast — тот же `v2_c4_gated` (сильный v2 incumbent) **и** static GBM на тех же масках.

```mermaid
flowchart LR
  A["Raw events + H3 + OSM snapshots"] --> B["P0: data / evaluation audit"]
  B --> C["Immutable folds, features, masks"]
  C --> D["Full-history track"]
  C --> E["Cold-start track"]
  D --> F["Near-repeat / Hawkes / SSRS / GNN"]
  E --> G["SSRS / footprints / CooKIE / RGSCL / SSL"]
  F --> H["Common evaluation + bootstrap"]
  G --> H
  H --> I["Per-run .md + per-architecture .md"]
  I --> J["Phase 2 synthesis + publication figures"]
```

## 1. Формальный контракт данных

### 1.1. Минимальные сущности

| Dataset | Обязательные поля | Ключевые ограничения |
|---|---|---|
| `events` | `event_id`, `event_time`, `recorded_at` (если есть), `lat`, `lon`, `category` | UTC / локальная TZ документируются; дедупликация только по train-defined rules; запрет точной геолокации в публичных отчётах |
| `daily_targets` | `date`, `h3_id`, `category`, `count`, `any_event` | полная решётка H3 × date × category; явная политика пропусков; label фиксирован |
| `h3_cells` | `h3_id`, `geometry`, `area_km2`, `is_study_cell` | фиксированный список 2 211 H3; CRS и проекция записаны в manifest |
| `osm_poi` | `osm_id`, `geometry`, `tags`, `snapshot_time` | timestamp и coverage обязательны; отсутствие POI ≠ ноль при плохом покрытии |
| `osm_roads` | `segment_id`, `geometry`, `highway_type`, `length_m`, `snapshot_time` | граф строится с проверкой топологии / connected components |
| `osm_buildings` | `building_id`, `geometry`, `tags`, `snapshot_time` | valid polygons, осмысленная проекция для площадей, coverage diagnostics |
| `split_manifest` | `fold_id`, `train_dates`, `val_dates`, `test_dates`, `hidden_cell_ids`, `history_policy` | неизменяемый после freeze; хэшируется |
| `predictions` | `run_id`, `fold_id`, `date`, `h3_id`, `category`, `target`, `raw_score`, `prob`, `seed`, `domain` | уникальный ключ; одинаковый candidate universe внутри сравнения |

Если `recorded_at` отсутствует, явно описать предположение о доступности события; не объявлять данные near-real-time. На дату D использовать только сведения, доступные до cut-off прогнозирования D. Источники о преступлениях с датой D+1 исключены из признаков.

### 1.2. Календарные разбиения

- **Primary replication fold:** сохранить существующие train/val/test v2 без изменений. Из v2-плана: train target dates 31.01–31.07 (182 дня), validation 08.08–15.09 (39), test 23.09–29.10 (37), промежутки по 7 дней. **Год взять из реального manifest**, здесь не выводить его по текущей дате. Проверить ограничения на lookback и timestamps.
- **Temporal robustness:** добавить по меньшей мере **3 rolling-origin test windows** с непересекающимся по возможности оцениванием, фиксированной 7-дневной границей и одинаковой длительностью оценки; если исходных 302 дней недостаточно для 3 информативных независимых окон, честно зафиксировать число достижимых фолдов и ограничения, не копировать дни для формального выполнения квоты.
- **Spatial robustness:** минимум **5 детерминированных geo-folds**, каждый с близкой к 511 ячейкам долей скрытой истории; использовать пространственно компактные и/или spatially blocked разбиения, ограничить неоднородность покрытия по районам. Primary v2 holdout сохранён отдельно для репликации.
- **History availability stress:** `0 / 7 / 28 / 90` дней доступной истории; 90 дней использовать только при реальном наличии предыстории, иначе `not_available`, а не искусственное дополнение нулями.
- **Split governance:** validation и test H3-ячейки/дни не участвуют в подборе параметров. Для SSL допустимы **безметочные статические признаки** hidden cells как transductive-сценарий, но это должно быть отдельно помечено; основной inductive cold-start тест исключает даже fit энкодера на hidden-cell объектах, если заявлена переносимость на новые территории. Для обоих сценариев — разные результаты.

### 1.3. Протокол утечки

1. События и все оконные count/EWM/near-repeat признаки: строго `event_time < forecast_cutoff`, при наличии `recorded_at <= forecast_cutoff`.
2. Hidden H3: полностью маскировать историю самой ячейки во **всех** производных признаках; запрещено использовать её targets в SSL loss, graph edge weights по crime labels, normalization, hard negative mining и target encoding.
3. Соседние seen ячейки могут быть использованы как контекст лишь по заранее записанному правилу (например, разрешённый history of seen cells). Документировать это как `neighbor_history_allowed`.
4. Геоданные: использовать один замороженный snapshot без будущих POI/дорог/зданий относительно изучаемого периода **или** отдельно обозначить ретроспективный `static_map_as_of_available` эксперимент. Если исторические snapshot недоступны — не выдавать использование текущих OSM за strict historical backtest.
5. Все scaler/normalizer, PCA, learned embeddings и sampling weights fitting на train; val для model selection; test — один финальный прогноз после freeze.
6. Любые признаки по категории `any_crime` строить из согласованного множества категорий; исключить двойной счёт при объединении каналов.

**Обязательные тесты:** временной cutoff на границе дня; скрытие всех target-derived features; запрет normalize over test; shuffled-target negative control; all-zero history smoke test; snapshot leakage check; уникальность `(date,h3,category,seed,fold)`; фиксированный tie-break по `h3_id`.

## 2. P0 — воспроизводимый evaluation pipeline (blocker для запуска Phase 2)

### 2.1. Единые определения

Для каждого дня, модели, домена и бюджета `q ∈ {1%, 5%, 10%}`:

- фиксировать количество ячеек `K = max(1, ceil(q·N))` (**точно воспроизвести legacy rounding**, если там другое определение; выбрать и зафиксировать одно в evaluator v3);
- ранжировать raw score по убыванию и `h3_id` по возрастанию при ties;
- `hit@q = события в top-K / все события в candidate universe`; `PAI@q = hit@q / (проверенная доля исследуемой площади)`; для uniform H3 одинаковой площади это приблизительно `hit@q/q`. Если в legacy используется иной знаменатель — его документировать и единообразно воспроизвести;
- фиксировать `per_seed` vs `seed_ensemble_mean_raw_score` **как разные estimands**; не вычитать метрики, рассчитанные разными способами;
- default primary estimand: **per-day PAI для seed-ensemble с одинаковым ensemble protocol**, затем среднее по test days и paired Δ по дням. Per-seed результаты отдельно;
- для hidden-домена N = число hidden cells, а не все 2 211, если только не зафиксирован альтернативный протокол (`full-grid scoring under history mask`). Оба режима по возможности считать, но не смешивать.

Аудит `evaluation_audit.json` установил, что разница средних PAI и paired Δ может возникать из-за нелинейности `PAI(mean prediction)`; `A0` raw mean per-seed PAI 8.1797 против ensemble PAI 8.2241. Это не ошибка арифметики, но требует одного primary estimand.

### 2.2. P0 acceptance gates

- воспроизвести `ewm_30` **8.248** и `v2_r0_ewm` **8.238** либо создать документ `baseline_reconciliation.md` с точной причиной различия (days, cells, priors, clipping, score/rank, rounding);
- воспроизвести test для `v2_c0_static` и `v2_c4_gated` и разницу между матричным 7.740 и paired ~7.69;
- объяснить `LightGBM` full test vs `test_seen(holdout protocol)` без подмены baseline;
- идентичная CSV оценка для baseline и challenger; детерминированный paired bootstrap на той же таблице дней;
- все проверки `pytest tests/test_evaluation_*.py` зелёные. **Нельзя начинать confirmatory v3 test, пока P0 не принят.**

## 3. Геоданные и фабрика признаков

### 3.1. OSM pipeline

1. Задать study polygon из H3 и буфер (параметр в км, только для пространственного контекста); сохранить geometry/CRS/hash.
2. Получить POI, road edges и building polygons из разрешённого snapshot; сохранять URL/дату/версию/лицензию и checkpoint загрузки. Если snapshot недоступен — `BLOCKED_DATA`, не подставлять нынешние данные молча.
3. Polygon validation: `make_valid`, remove empty, check overlap duplicates, multi-polygons, consistent EPSG (метры), рассчитать coverage по H3.
4. Road graph: OSM ways → разбиение на сегменты в точках пересечения; исключить ложные пересечения мостов/туннелей; directed/undirected variants, длина, road category, shortest path. Для H3 определить связь через близость к road segments или агрегирование дорожных узлов; веса не строить по test crime counts.
5. POI/roads/buildings → `urban_features.parquet` keyed `h3_id` с provenance и `missing_coverage_mask`.

### 3.2. Базовые статические признаки

- POI: counts и density по категориям, entropy/diversity, расстояния до ближайших POI, smoothed Gaussian / network-kernel densities.
- Дороги: общая длина в H3, density, количество пересечений, degree distribution, road-class fractions, closeness/accessibility на основании известного графа (на больших графах использовать аппроксимации и записывать метод).
- Здания: count, суммарная площадь/площадь H3, median/moments площади/периметра, compactness `4πA/P²`, orientation entropy, nearest-neighbor spacing, coverage gaps; footprint patch 32×32 или 64×64 пикселей вокруг центра ячейки в **метрической** проекции; буфер вокруг H3 фиксировать до test.
- Пропуски: явный mask + отдельный coverage diagnostic. Не приравнивать отсутствие картографирования к отсутствию зданий.
- По каждой фиче: `name`, `dtype`, `units`, `source`, `timestamp/snapshot`, `transform`, `leakage_policy`, `coverage`, `hash`.

### 3.3. SSRS / environmental risk field

По мотивам статьи **Enhancing Deep Learning-based Crime Hotspot Predictions With Theory-based Environmental Risk Scores** (Article 3) внедрить интерпретируемый baseline risk field:

`SSRS(i) = Σ_k w_k Σ_{p∈POI_k} K_k(distance(i,p))`.

Это **предлагаемая адаптация к H3**, а не буквальная формула публикации. Distance variants: Euclidean vs road geodesic; candidate kernels: exponential / Gaussian with `bandwidth` selected only on val. `w_k`: (a) фиксированные заранее по предметной гипотезе, (b) regularized train-only fitted; никаких коэффициентов по test. Добавить risk strata по покрытию OSM и missingness masks. Позитивность SSRS и нормировку зафиксировать до обучения.

### 3.4. Event kernels / Hawkes

Работа **Spatio-Temporal-Network Point Processes for Modeling Crime Events with Landmarks** (Article 2) мотивирует события на сети и влияние landmarks. Конкретная Phase 2 адаптация:

`λ_i(t) = μ_i + Σ_{e:t_e<t} α_{cat(e)} exp(-(t-t_e)/τ_cat) exp(-d(i,e)/σ_cat)`.

Сумма только по прошлым событиям; `μ_i` либо train-only background, либо EWM-derived nonnegative background. `d` — Euclidean для P1, shortest-path дорожной сети для P2. Время `t` соответствует прогнозируемому дню; интегрировать интенсивность по суткам и агрегировать по H3. Рассмотреть `α >= 0`, `τ > 0`, `σ > 0`, стабильность суммы и numerical clipping; ограничить радиус и history horizon ради производительности. При отсутствии данных сети, разрешить `network_unreachable` как отдельный статус, но **не заменять автоматически P2 на Euclidean**.

Сравнить additive intensity и regularized residual correction (не подменять первое вторым без отдельного ID). Для оценивания PAI достаточно монотонного score, но для Brier требуется вероятностная интерпретация/калибровка на val.

```mermaid
flowchart TD
  E["Past events with timestamps"] --> X["Temporal exponential decay"]
  E --> S["Event-to-H3 distance"]
  R["OSM road graph"] --> S
  X --> K["Near-repeat intensity"]
  S --> K
  B["EWM / background intensity"] --> C["Combined forecast score"]
  K --> C
  C --> P["H3 ranking D+1"]
```

## 4. Обязательная матрица 10 архитектур

| ID | Нужный механизм | Ref из 25 статей | Ветка | Primary contrast |
|---|---|---|---|---|
| `v3_p1` | EWM + Euclidean near-repeat kernel | #2, адаптация | Full | EWM-30 |
| `v3_p2` | EWM + road-distance Hawkes | #2 | Full | EWM-30; paired vs p1 exploratory |
| `v3_p3` | EWM + SSRS regularized residual | #3 | Full | EWM-30 |
| `v3_u1` | SSRS + availability-gated dual predictor | #3 + v2 gated | Cold | v2_c4_gated, static GBM |
| `v3_u2` | Building footprint encoder + gated | #19–20 | Cold | v2_c4_gated, static GBM |
| `v3_u3` | CooKIE-style pairwise inter-view encoder + gated | #11 | Cold | v2_c4_gated |
| `v3_u4` | RGSCL-style dual spatial contrasts + gated | #12 | Cold | v2_c4_gated |
| `v3_h1` | ST-HSL style hypergraph self-supervision + residual/gated head | #9 | Full + Cold | EWM-30 / v2_c4_gated |
| `v3_g1` | HAGEN homophily-aware adaptive graph + residual head | #6 | Full | EWM-30, v2_g2_adaptive |
| `v3_g2` | DSTGAT-style H3 graph attention + residual/gated head | #1 | Full + Cold | EWM-30 / v2_c4_gated |

**Все 10 — обязательные конфигурации в плане**: при отсутствии входных данных или достижении compute-limit соответствующий запуск фиксируется `BLOCKED` / `BUDGET_EXHAUSTED` с причинами и планом восстановления; нельзя тихо удалять конфигурации из матрицы или подменять похожими моделями. До появления нужных данных можно выполнять остальные независимые ветки. Все negative outcomes сохраняются.

## 5. Архитектурные контракты и ablations

### 5.1. `v3_p1`: Euclidean near-repeat kernel

- Вход: `events` до прогнозного cut-off, EWM-30, расстояния event→H3, category id.
- Выход: nonnegative daily risk score; `per_event_contribution` агрегировать по возрастным корзинам, но не экспортировать чувствительные индивидуальные координаты.
- Пространственный bandwidth: `[0.25, 0.5, 1.0, 2.0] km`, временной decay half-life: `[1,3,7,14] days` как **стартовый предложенный search space**, а не параметры статьи; radius truncation 3σ–5σ. Val-only tuning.
- Абляции: no excitation; shuffle event dates within train day-independent control; spatial-only; temporal-only; category-shared vs category-specific kernel.

### 5.2. `v3_p2`: network Hawkes

- Использовать ту же событийнo-временную ветку p1; заменить Euclidean distance на network shortest-path / road travel distance. Привязка событий к ближайшему road segment с контролем максимального snap-distance; если событие далеко от дороги — fallback policy явно отмечен.
- Калибровать baseline + network kernel на train/val; constrained nonnegative params; градиентная оптимизация или deterministic limited search, оставить configuration log.
- Абляции: distance road vs Euclidean, directed vs undirected, landmarks off, temporal-only, background EWM vs learned background.
- QC: доля unmapped points, shortest-path disconnected rate, latency per day, map of spatial coverage.

### 5.3. `v3_p3`: SSRS residual

- Предиктор: `logit p = logit(clip(p_EWM)) + α fθ([SSRS, POI, road, availability, calendar])`, с `fθ` = small ridge/logistic or small MLP (выбрать на val); последний слой инициализировать нулём, zero residual == EWM.
- Оптимизация: BCE + residual L2 / group L1; без future labels; α ∈ `[0,0.1,0.3,1]` как val-controlled proposed grid.
- Абляции: no SSRS, only SSRS, shuffled SSRS across cells (train-only), Euclidean vs network SSRS, fixed vs fitted risk weights.

### 5.4. `v3_u1`: SSRS + gated

- Наследовать честный контракт v2_c4: `history_available`, `0/7/28/90 days observed`, urban branch, gate в `[0,1]`; hidden history strictly masked.
- SSRS входит **только** в urban branch, не вычисляется из hidden target labels. Сохранить архитектуру v2_c4 как контроль и запустить её заново на идентичных geo-folds.
- Абляции: SSRS off, hard gate vs learned gate, SSRS risk mask, POI-only vs combined urban.

### 5.5. `v3_u2`: footprint encoder + gated

- Footprint raster/patch encoder: маленький CNN (2–3 conv blocks, channels 16–32, global pooling, embedding 16–64) или set encoder (per-building MLP+attention / pooling). **Фиксировать один основной вариант на val**, дополнительный как exploratory; не выдавать это за точную репликацию статьи #19/#20.
- Input: building footprints / morphology + POI; urban embedding → v2_c4 gated head. Обучение с freeze и end-to-end режимами, только train labels.
- Абляции: morphology-only, footprint imagery-only, random orientation/rotation augmentation, POI off, no gated history branch.
- QC: test/hidden OSM completeness, transforms без изменения меток, patch boundaries, time of OSM snapshot.

### 5.6. `v3_u3`: CooKIE-style pairwise inter-view

- Work #11 описывает *pairwise inter-view learning* для multimodal region representations. Использовать views: POI, buildings, roads (опциональные AOI/satellite только если доступны в рамках неизменяемого snapshot; отсутствие дополнительных views не маскировать).
- Каждая модальность имеет свой small encoder → 32/64D projection. Self-supervision на train cells: intra-view augmentations и попарные `POI↔buildings`, `POI↔roads`, `buildings↔roads` InfoNCE; positives = одна ячейка в разных views; negatives = другие train cells, учитывать пространственные корреляции и false negatives.
- Embeddings frozen / fine-tune → gated head; гиперпараметры (temperature 0.05/0.1/0.2, dimensions 32/64) выбрать на val. Абляции: per-view, all-view concat без contrastive, pairwise vs full joint, frozen vs fine-tune.
- **Особенность:** это наша адаптация CooKIE к имеющимся модальностям, не утверждение о faithful reproduction.

### 5.7. `v3_u4`: RGSCL-style dual spatial contrasts

- Paper #12 мотивирует dual spatial contrasts. Implement two positive/negative definitions: adjacency/nearby H3 и functional similarity по urban features; разные проекции, contrastive losses и коэффициент λ.
- Информация о целевых преступлениях hidden cells не участвует в построении similarity. Train-only fit features; transductive unlabeled variant — отдельная пометка, не primary inductive claim.
- Prediction: pretrained urban encoder → identical gated head and training budget as u3. Абляции: adjacency-only, function-only, two-view, random graph positives, contrastive off.

### 5.8. `v3_h1`: ST-HSL-style self-supervised hypergraph

- Work #9: пространственно-временная hypergraph learning и SSL для sparse crime. Реализовать локальные graph-neighborhood views и global hyperedges на **train-observed** features; SSL contrastive + hypergraph infomax; источники edge construction задокументированы.
- Для Full: residual head поверх frozen EWM-30, init output=EWM при α=0. Для Cold: urban-only embedding + learned/hard availability gate, без hidden target training signals.
- Абляции: no hypergraph, no SSL, local-only, global-only, no prior full / static-only cold; 3 seeds. Гиперпараметры: embedding `[16,32,64]`, SSL weight `[0,0.1,1]` (val-only); не делать чрезмерный Cartesian search.

### 5.9. `v3_g1`: HAGEN-style homophily-aware graph

- Work #6: учёт однородности районов в адаптивном region graph. Стартовать с v2 adaptive graph code как control.
- Node similarity использовать POI/roads/building urban embeddings, regularizer на согласованность соседей при сходстве; отдельно исследовать train-only history similarity. В cold контуре не использовать target-based similarity hidden ячеек.
- Оценить обычную graph loss + homophily regularizer `L_pred + λL_homophily`; сравнить fixed H3 / learned adjacency / homophily adjacency.
- Абляции: homophily off, feature similarity shuffled, edge dropout, no graph, self-loops-only; выводить graph sparsity и neighbor overlap.

### 5.10. `v3_g2`: DSTGAT-style attention

- Work #1 представляет attention на **street-network segments** для 110-call incident prediction. Основной допустимый v3 adaptation: H3 nodes + 1–2 GAT layers по H3 adjacency и/или road-derived H3 edges, потому что таргет текущего проекта — H3 × день. Полный street-segment dual graph — **отдельный exploratory subrun** при наличии ресурса/валидной привязки; не называть H3-GAT точной репликацией DSTGAT.
- Inputs: historical lag features + urban/static features; output Full = residual correction to EWM, Cold = gated predictor. Attention heads 2/4, dims 16/32, dropout 0.1/0.3 на val.
- Абляции: equal graph weights (GCN), random neighbors, self-loops, static features off, attention heads 1 vs 4, road-derived vs H3 adjacency.

```mermaid
flowchart TD
  A["POI view"] --> U["Urban representation"]
  B["Building footprints view"] --> U
  C["Road network view"] --> U
  U --> S["SSL: CooKIE / RGSCL / ST-HSL"]
  S --> H["History availability gate"]
  D["Observed history / EWM"] --> H
  H --> O["Risk scores for seen and hidden H3"]
  M["Hidden-history mask"] --> H
```

## 6. Обучение, подбор и исполнение на Nebius

### 6.1. Репозиторий (предлагаемая структура)

```text
research_phase_2/
  configs/
    phase2.yaml
    datasets.yaml
    experiments/{v3_p1,...,v3_g2}.yaml
  data/
    manifests/
  src/
    data/{contracts,split,leakage,osm,features}.py
    models/{kernels,hawkes,ssrs,footprints,cookie,rgscl,st_hsl,hagen,gat}.py
    train/{runner,checkpoint,sampler,losses}.py
    evaluation/{pai,paired_bootstrap,calibration,ranking,validator}.py
    reporting/{render_run,render_arch,render_overview}.py
  tests/
  scripts/{prepare_data,freeze_splits,run_all,evaluate_all,validate_all}.py
  results/phase2/
```

Файлы внутри `src/` — рекомендуемые логические модули, не обязательные буквальные имена существующего репозитория. Кодовый агент обязан адаптировать структуру к фактическому проекту без переписывания Phase 1.

### 6.2. Конфигурация и reproducibility

`config.yaml` per run обязательно содержит:

```yaml
phase: 2
experiment_id: v3_p1
seed: 0
fold_id: original_temporal_fold
spatial_fold_id: original_spatial_holdout
prediction_domain: full
train_data_manifest: path/to/frozen_manifest.json
split_manifest: path/to/frozen_split.json
features_manifest: path/to/feature_manifest.json
evaluation_protocol: phase2_v1
baseline_id: ewm_30
horizon_days: 1
history_days: 28
model: {name: near_repeat, params: {}}
trainer: {max_epochs: null, patience: null, precision: fp32}
resources: {device: cpu, max_gpu_hours: 0, max_ram_gb: 32}
```

Для моделей без градиентного обучения `epochs/patience` = `null`; для neural — реальные параметры. Записывать `git SHA` при наличии git, dirty diff fingerprint, package lock/environment export, dataset hashes, OSM snapshot, worker count, deterministic backend flags, seed Python/NumPy/PyTorch/LightGBM, GPU type, wall time, peak VRAM, peak RAM.

### 6.3. Унифицированное обучение

1. `prepare_data` и `freeze_splits` выполняются один раз; outputs — immutable manifests с checksums.
2. `fit(feature_transform)` только на train (SSL — только на разрешённой train/unlabeled области по policy).
3. `train`: для non-neural kernel tuning fit с constraints и val selection; для neural train с AdamW, grad clipping, early stopping по val PAI@5% с минимальным числом событий и стабильным tie-break. При выборе checkpoint не смотреть test.
4. **Seeds для всех обучаемых моделей:** `[0,1,2]`; `4,5` для приоритетных P0/P1 моделей при пограничных эффектах и достаточном бюджете. Deterministic kernels запускать один раз и явно маркировать `deterministic`, а не имитировать три независимых seed.
5. Честный train budget: compact grid/Optuna на val (например ≤12 trials / модель как стартовый лимит), но финальный лимит согласовать с Nebius quota. Один trial не должен получить скрыто значительно больше compute без отражения в отчёте.
6. `Checkpoint`: по окончании эпохи/trial сохранять state, optimizer, scheduler, RNG states, validation metrics, manifests; после restart не дублировать finished runs. Atomic writes и immutable run directory.
7. `Inference`: сохранение сырых score и вероятностей, раздельный `history_mask` и `domain`; не сохранять только aggregate PAI.
8. `Eval`: единый evaluator v3, paired comparisons, bootstrap и ablation outputs.
9. `Reporting`: отчёты автоматически формируются из parquet/CSV/JSON, а не ручным копированием чисел.

### 6.4. Nebius orchestration и отказоустойчивость

- CPU pipelines (OSM processing, distances, feature generation, most kernel fitting) отдельными jobs; GPU jobs (SSL/graph/footprint) с явным VRAM budget. Тип и доступность GPU определяются реальной Nebius конфигурацией, не предполагаются.
- `run_all` строит DAG: `data_audit → cached_features → each train job → predictions → evaluation → reporting`. Не запускать GPU до готовности cache.
- Object storage: versioned source manifests and checkpoints; server-side hash verification; local scratch may be cleared only after успешного upload. Не сохранять секреты/bucket credentials в configs/отчётах.
- Retry policy: transient infra errors retry ≤3; deterministic data contract violations fail fast; OOM triggers smaller batch/gradient accumulation with explicit deviations; NaN triggers diagnostics and error report, не молчаливое исключение run.
- `max_gpu_hours`, `max_disk_gb`, `max_ram_gb`, `max_wall_hours` фиксировать до запуска; при budget overflow — остановить соответствующий job, записать `BUDGET_EXHAUSTED`, сохранить partial artifacts, поднять вопрос о бюджете. **Не выдавать incomplete как success.**

```mermaid
flowchart LR
  A["Immutable datasets"] --> B["Static / event feature caches"]
  B --> C["CPU: p1 p2 p3 u1"]
  B --> D["GPU: u2 u3 u4 h1 g1 g2"]
  C --> E["Predictions parquet"]
  D --> E
  E --> F["Unified metrics + paired Δ"]
  F --> G["Reports and QC gates"]
  G --> H["Publish / archive artifacts"]
```

## 7. Оценка, статистика и подтверждающие тесты

### 7.1. Primary endpoints

- **Full:** `Δ PAI@5% (candidate − EWM-30)` на фиксированном full-domain test, 37 дней оригинального test, seed-ensemble protocol v3.
- **Cold:** `Δ PAI@5% (candidate − v2_c4_gated)` и `candidate − static GBM` на тех же 511 hidden ячейках; каждый fold сравнивается отдельно.
- Указать expected direction `>0`, но не устанавливать произвольную минимальную статистическую значимость после просмотра результатов.

### 7.2. Secondary endpoints

PAI@1/10%, capture/hit rate, per-category PAI, PR-AUC, ROC-AUC (только как дополнительная), Brier, ECE, per-day variance, % дней выигрыша, model size, train time, inference latency, CPU/GPU peak memory, OSM coverage sensitivity, performance on geographic subgroups; fairness/allocative harm caveat и карта покрытия данных.

### 7.3. Bootstrap и multiple comparisons

- Primary paired differences строить по **одним и тем же дням, ячейкам и ranking aggregation**.
- 10 000 bootstrap resamples с фиксированным seed 0; 95% percentile/BCa как заранее выбранный метод (фиксировать до test). Day-block bootstrap v2 повторить для совместимости; добавить moving-block bootstrap с длиной блока 3/7 дней как sensitivity, не выбирать лучший CI.
- Geo-fold results summarise per fold and across folds; не выдавать bootstrap по клеткам за независимую выборку при пространственной автокорреляции.
- Для 10 архитектур сделать **exploratory** сравнения с одновременной корректировкой Holm для одного семейства гипотез или BH-FDR (выбрать до test). Если нужна confirmatory заявка, заранее зафиксировать максимум **две** гипотезы: например `v3_p2 vs EWM` на full и `v3_u2 vs v2_c4` на cold; остальные явно exploratory. Не утверждать, что CI без корректировки подтверждает десяток независимых побед.
- No-p-hacking: test виден однократно после lock выбора по val; последующие исправления → новый immutable version и маркировка `post-hoc`.

### 7.4. Обязательные sanity checks

- `alpha=0` / zero residual воспроизводит EWM rank bitwise / при float ties в пределах точной установленной tolerance.
- Permuted static features в train нарушают cross-cell urban signal; permuted temporal order тестирует near-repeat.
- No-prior и no-event baselines, uniform-random ranking (seeded), last-7-days baseline, EWM-7 / EWM-30 (как минимум).
- Ограничить influence будущего: `counterfactual append events at D+1` не меняет predictions(D).
- `hidden_cell_target_perturbation`: любые изменения скрытой истории в raw table не меняют hidden predictions, если история изоляционно запрещена протоколом.
- Проверка extreme sparse / zero events days: PAI undefined при нулевом total event count; маркировать NA и фиксировать правило исключения до test.
- Stable ranking и tie-break под повторным запуском, NaN/inf detector, unit tests на Hawkes kernel cutoff и disconnected roads.

## 8. Абляции и взаимодействие компонентов

Все перечисленные в §5 существенные ablations обязательны к выполнению. Не выбирать абляции только для удачных моделей. Для дорогих neural систем допускаются поэтапно: screening на `seed=0` в val, но **test ablations по заранее определённому минимальному списку** должны быть выполнены минимум на 3 seeds для ключевых выводов; любые сокращения бюджета отражать как `DEVIATION`.

**Cross-model factorials:**
- `EWM` × `near_repeat` × `SSRS` (минимальные комбинации base, +NR, +SSRS, +NR+SSRS) для проверки независимости сигналов.
- `gated` × `footprint encoder` × `SSRS` (base, +footprint, +SSRS, +both) на cold.
- `urban embedding` × `pretraining` × `fine-tuning` (raw concatenation vs pretrained frozen vs pretrained fine-tuned) для u3/u4/h1.

Оценивать additive gains и взаимодействия на одних fold, а не складывать независимые улучшения PAI как линейные эффекты.

## 9. Система отчётности: подробный Markdown для КАЖДОЙ архитектуры

### 9.1. Файловая структура (обязательна)

```text
results/phase2/
  README.md
  phase2_manifest.json
  split_manifest.json
  feature_manifest.json
  baseline_reconciliation.md
  experiment_matrix.csv
  paired_comparisons.csv
  evaluation_audit.json
  report_validation.json
  report.md                         # итоговое исследование
  figures/                          # общие publication visuals
  reports/
    v3_p1/report.md                 # обязательно: каждый из 10 ID
    v3_p1/seeds/0/report.md
    v3_p1/folds/<fold_id>/report.md
    v3_p1/ablations/<name>/report.md
    v3_p1/figures/
    ... аналогично v3_p2 ... v3_g2
  runs/<experiment_id>/<fold_id>/<seed>/
    config.yaml
    run_manifest.json
    train_log.jsonl
    metrics.json
    predictions.parquet
    checkpoint/                      # при применимости
```

Все 10 `reports/<ID>/report.md` **обязательны**, даже для неуспешных, заблокированных и отрицательных запусков. При блокировке — отдельный документ с причиной, недостающими зависимостями и частичными результатами без ложной подмены завершённого отчёта. `seeds` для deterministic модели допускает `deterministic/report.md` вместо искусственных 0/1/2.

### 9.2. Обязательные разделы индивидуального `report.md`

1. **Executive summary:** статус, гипотеза, итог, вывод одним абзацем, новая информация относительно v2.
2. **Paper lineage:** ссылка на article ID, какие блоки исходной работы воспроизведены, какие адаптированы, какие не реализованы.
3. **Data provenance:** события, геоданные, snapshot, хэши, CRS, coverage, фильтры.
4. **Split/leakage audit:** train/val/test dates, spatial holdout, masks, доказательства проверки causal cutoff.
5. **Architecture:** Mermaid схема, формулы, вход/выход, параметры и стоимость модели.
6. **Training:** seed, optimizer, LR, loss, class imbalance, early stopping, число trial, бюджет, checkpoint и лог.
7. **Evaluation protocol:** domain, denominator, rank aggregation, tie-break, ensemble type.
8. **Metrics:** full table PAI@1/5/10%, PR-AUC, Brier, ECE, val и locked test, per-seed и ensemble раздельно.
9. **Paired statistics:** primary delta, CI, moving-block sensitivity, correction for comparisons, per-day deltas.
10. **Ablations:** все обязательные и взаимодействия, identical splits, Δ и доверительные интервалы, negative results.
11. **Diagnostics:** failure cases, OSM missingness, zero-history, maps of gains/losses, residual magnitude/gate weights/attention as appropriate.
12. **Performance:** CPU/GPU, RAM/VRAM, latency, disk, $ cost при доступности тарифа (не придумывать цену).
13. **Limitations/ethics:** пространственная корреляция, bias данных, наблюдаемость событий, возможные downstream harms при использовании модели.
14. **Reproduction:** pinned commands, environment lock, manifest and dataset hashes, output paths.
15. **Decision:** confirmatory/exploratory, что доказано, что не доказано, follow-up.

### 9.3. Графики — подробные требования агенту визуализаций

Каждая фигура должна иметь `figure_id`, `caption`, `source files`, `transform`, `subset`, `aggregation`, `uncertainty`, `export path`, `data quality checks`. Использовать `png` и `svg` (при необходимости HTML для интерактивных карт); минимум:

| Figure ID | Что построить | Источник и агрегация | Проверка |
|---|---|---|---|
| `F01_scorecard` | dumbbell/forest plot: ΔPAI@5%, CI относительно baseline, full/cold раздельно | `paired_comparisons.csv`; одна строка / модель / domain | CI соответствует тому же estimand; отдельные оси full/cold |
| `F02_per_day` | time-series daily Δ PAI, rolling median, zero reference | `predictions.parquet` + per-day metrics | не усреднять пропущенные даты как нули |
| `F03_pai_budget` | PAI@1/5/10% с bootstrap bands | per-day top-k | одинаковый denominator и sample universe |
| `F04_hotspot_map` | observed events, baseline top5, candidate top5, TP/FP overlay на карте H3 | h3 + predictions + targets | убрать точные incident points, защищать конфиденциальность |
| `F05_delta_map` | карта cell-wise gain/loss, urban vs history availability | predictions, geo folds | не интерпретировать score difference как PAI contribution без отдельной формулы |
| `F06_kernel` | decay curves по времени и дистанции, sensitivity τ/σ | config + fitted params | параметры и единицы на осях |
| `F07_roads` | карта дорог, reachable/unreachable, graph degree, snap-distance | `osm_roads`, graph QA | coverage/connectedness цифры из data manifest |
| `F08_footprints` | H3 footprint patches + morphology density/complexity | footprint raster cache | примеры выбраны до test, не иллюстрировать cherry-picked успех |
| `F09_ssl_embedding` | UMAP/PCA embeddings (без label leakage), отдельно seen/hidden и география | embeddings and masks | fit projection на train; labels только в раскраске post-hoc |
| `F10_ablation` | ablation effect forest plot vs parent, paired CI | ablation matrices | отличать run-to-run variation и same-seed ablation |
| `F11_calibration` | reliability + histogram scores/probs per domain | calibrated `prob` + labels | калибровка fit только val |
| `F12_compute` | quality vs inference latency/VRAM/train GPU-hours, Pareto frontier | run manifests + metrics | одинаковое hardware/measurement policy |
| `F13_geo_robustness` | dot/box per geo-fold, spatially blocked generalization | 5 geo-fold test metrics | подписать fold size/urban coverage |
| `F14_missingness` | PAI by OSM coverage quintile and history availability | feature manifest + predictions | cell split only from train-defined bins |

**Плейсхолдер в каждом Markdown-отчёте:** `![F01 — TBD: forest plot ΔPAI@5%](figures/F01_scorecard.png)`; рендерер заменяет TBD только после создания файла, проверки links и таблицы источников. Не придумывать картинки или промежуточные числа.

### 9.4. Автоматическая валидация отчётов

`validate_reports.py` обязан проверить: (a) 10/10 `report.md`; (b) status и обязательные секции; (c) минимум run/seed/fold reports по фактическим manifests; (d) все ссылки на артефакты и графики существуют или помечены `PENDING/BLOCKED`; (e) значения PAI и CI совпадают с машинными таблицами с установленным округлением; (f) baseline denominators/subsets одинаковы; (g) no skipped mandatory architecture; (h) отсутствуют приватные точные координаты и токены/секреты; (i) привязанные изменения спецификации задокументированы. Генерировать `report_validation.json` с `valid=false` и `problems[]` при любом нарушении.

## 10. Quality gates и определения завершения

| Gate | Проверка | Блокирует |
|---|---|---|
| G0 | Baseline + PAI evaluation reconciliation и leak tests | confirmatory test |
| G1 | Data sources provenance, OSM coverage, road graph QA | соответствующие feature-dependent runs |
| G2 | Все 10 IDs есть в manifest и configs | финальную сдачу |
| G3 | 3 seeds neural / deterministic documented; checkpoints; val tuning only | выводы по моделям |
| G4 | Результаты original split + temporal/geospatial robustness или явные BLOCKED status | claim generalization |
| G5 | Paired test, CI, multiple-testing policy | claim statistical superiority |
| G6 | Mandatory ablations, failure diagnostics | strong causal claims |
| G7 | Персональные .md reports, seed/fold/ablation reports, figure traceability | completion |
| G8 | Run manifest, hashes, commands, environment, independent rerun of baseline | reproducibility |

**Complete:** `G0–G8 = PASS`, 10/10 experiment IDs завершены и отчёты проверены; иначе статус всей Phase 2 = `INCOMPLETE`, с явно перечисленными blockers. Достижение цели «победить EWM-30» **не** является условием завершённости исследования; доказанная неудача — валидный результат.

## 11. Порядок исполнения (приоритизация без пропуска архитектур)

1. **P0 / audit:** устранить baseline inconsistency, заморозить evaluator, добавить тесты.
2. **Data layer:** OSM snapshots, road graph, footprint patches, feature contracts.
3. **Fast track:** `v3_p1`, `v3_p2`, `v3_p3`, `v3_u1` + простой `v3_u2` encoder; sanity checks и val selection.
4. **Representation track:** `v3_u2`, `v3_u3`, `v3_u4`, `v3_h1` — pretraining + gated/residual training.
5. **Graph track:** `v3_g1`, `v3_g2` + fixed H3/adaptive baselines.
6. **Robustness:** оригинальный fold + temporal rolling folds + blocked geographic folds; strict inductive и отдельный transductive режим.
7. **Ablations/factorials:** весь обязательный набор, несколькими seeds для ключевых выводов.
8. **Freeze then evaluate:** confirmatory test, bootstrap, correction, sensitivity.
9. **Reports:** 10 индивидуальных Markdown-отчётов, per-seed/per-fold/per-ablation, validation, итоговая synthesis article-ready.

```mermaid
flowchart TD
  A["G0 Evaluation reproducibility"] --> B{"Pass?"}
  B -- "No" --> C["Fix evaluator; keep test locked"]
  C --> A
  B -- "Yes" --> D["G1 Data provenance and features"]
  D --> E["Train all 10 model IDs"]
  E --> F["Val selection and ablations"]
  F --> G["Freeze configs"]
  G --> H["Held-out evaluation"]
  H --> I["Bootstrap + multi-test correction"]
  I --> J["10 reports + QC validation"]
  J --> K{"All gates pass?"}
  K -- "No" --> L["INCOMPLETE with blockers"]
  K -- "Yes" --> M["Phase 2 complete"]
```

## 12. Команды и интерфейсы агента (предлагаемые, адаптировать к репозиторию)

```bash
python -m research_phase_2.scripts.prepare_data --config research_phase_2/configs/datasets.yaml
python -m research_phase_2.scripts.freeze_splits --config research_phase_2/configs/phase2.yaml
pytest -q research_phase_2/tests
python -m research_phase_2.scripts.run_all --config research_phase_2/configs/phase2.yaml --stage train
python -m research_phase_2.scripts.run_all --config research_phase_2/configs/phase2.yaml --stage evaluate
python -m research_phase_2.scripts.validate_all --results results/phase2
```

Обязательные CLI режимы: `--dry-run` (только DAG и проверка inputs), `--only v3_p1,v3_u1`, `--resume`, `--fold`, `--seed`, `--validate-only`; machine-readable statuses `PENDING / RUNNING / COMPLETED / FAILED / BLOCKED_DATA / BUDGET_EXHAUSTED`. Все команды при сбое возвращают ненулевой exit code, кроме явного `--allow-incomplete` в исследовательском preview.

## 13. Протокол промежуточной передачи результатов

После каждого эксперимента агент должен предоставить:

- `run_manifest.json`, `metrics.json`, `predictions.parquet`, `logs`, checkpoint и все доступные `report.md`.
- `artifacts_index.json` с абсолютным/относительным URI, size и SHA256.
- `result_summary.json` с protocol ID, train/val/test dates, folds, seed, chosen hyperparameters, limits, status, primary comparisons.
- Невыполненные элементы перечислить с причиной, а не описывать как выполненные.

### Запрещённые сокращения

- Нельзя объявлять одну интерпретацию PAI истинной без сверки с raw predictions.
- Нельзя использовать текущие OSM-объекты как исторический snapshot без маркировки.
- Нельзя обучить encoder с преступлениями hidden cells и затем назвать результат cold start.
- Нельзя сравнить модель на 511 hidden cells с baseline на всей сетке.
- Нельзя выбирать «лучшую модель» по test и затем давать некорректированный CI как подтверждающий.
- Нельзя заменить network Hawkes на Euclidean Hawkes, ST-HSL на обычный GCN, CooKIE на simple concat или полноценный footprint encoder на два табличных признака, не документировав отклонение.
- Нельзя удалять неуспешные runs из итоговой таблицы.

## 14. Литературная карта: что взято из источника, что является нашей адаптацией

- **Article 1 — Sui, Chen, Gu, Deep Spatio-Temporal Graph Attention Network for Street-Level 110 Call Incident Prediction:** идея attention по дорожным сегментам и мультимодальных spatial/calendar/external признаков. `v3_g2` на H3 — **адаптация**, не faithful reproduction.
- **Article 2 — Dong, Mateu, Xie, Spatio-Temporal-Network Point Processes for Modeling Crime Events with Landmarks:** мотивация point processes в дорожной сети, event-landmark context. Конкретные экспоненциальные ядра p1/p2 и численные диапазоны — **проектный дизайн**, не утверждение о точной реализации исходной модели.
- **Article 3 — Enhancing Deep Learning-based Crime Hotspot Predictions With Theory-based Environmental Risk Scores:** идея SSRS / theory-based environmental risk. H3-kernel SSRS + EWM residual/gated — **адаптация**.
- **Article 6 — HAGEN:** homophily-aware region graph/recurrent model. `v3_g1` с residual head — **адаптация**.
- **Article 9 — ST-HSL:** spatial-temporal hypergraph self-supervised learning. `v3_h1` сохраняет основные принципы, но объединение с EWM/gated — **адаптация**.
- **Article 11 — CooKIE:** pairwise inter-view multimodal urban embeddings. `v3_u3` со входами POI/buildings/roads — **адаптация**.
- **Article 12 — RGSCL:** dual spatial contrasts for urban region representation. Два предложенных вида positives/negatives в `v3_u4` требуют проверки деталей реализации исходной работы; **адаптация**.
- **Article 19 — Urban Region Representation Learning with OpenStreetMap Building Footprints:** building geometry as spatial representation; CNN/set encoder — **выбор реализации Phase 2**.
- **Article 20 — Crime Spatiotemporal Prediction Through Urban Region Representation by Using Building Footprints:** сочетание footprint и POI/region representation для crime forecasting; перенос на Lima H3 и gated head — **адаптация**.

*Примечание:* полный paper-faithful benchmark потребует сверки formulas/code каждой работы, их исходных datasets и постановок задачи; текущая фаза проверяет мотивированные этими работами гипотезы на одинаковом локальном протоколе, что важнее для корректного внутреннего сравнения.
