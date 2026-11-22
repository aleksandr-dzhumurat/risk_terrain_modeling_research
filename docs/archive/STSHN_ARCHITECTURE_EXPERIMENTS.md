> Историческая спецификация. Сохранена для сопоставления замысла и реализации.
> Размеры тензоров, CLI и статусы ниже относятся к моменту составления плана.
> Действующие команды и контракты: [Lima research](../lima_research.md).
> В частности, текущая res8-сетка содержит 2 120 ячеек; Phase 2 настраивается env-переменными, а не предложенными в плане CLI-флагами.

# ST-SHN v2 — план архитектурных экспериментов для кодового агента

**Статус:** implementation-ready research specification  
**Цель:** проверить, может ли новая архитектура (а) достоверно превзойти EWM-30 при доступной истории преступлений и (б) улучшить spatial cold start, не ухудшив обычный прогноз.  
**Приоритет:** сначала валидность оценки и простые residual-модели; затем архитектуры для cold start; только после положительных результатов — сложные графовые блоки.

> **Инструкция агенту.** Сначала исследуй существующий репозиторий. Пути, имена классов и команды ниже основаны на приложенном implementation plan и могут отличаться от фактического кода. Не переписывай pipeline целиком и не меняй исходные модели. Сохраняй воспроизводимость, раздельные артефакты и обратную совместимость. Если критически важные данные или функции отсутствуют, явно зафиксируй blocker и реализуй минимальный совместимый интерфейс, не подменяя эксперимент синтетическими данными.

## 0. Исходные материалы и контекст

Локальные документы, которые нужно прочитать до изменений:

- `report_stshn(1).md` — результаты существующих моделей и абляций.
- `st_shn_implementation_plan(1).md` — разбиения, схема данных, архитектура, конфигурация, инфраструктура и протокол сравнения.
- `metrics_baselines_day.json` и `categories.json` — текущие baseline-метрики и каналы.
- `combined.md` — 25 статей. Особое внимание: ST-SHN (Xia et al., 2021), STGCN (Yu et al., 2018), Graph WaveNet (Wu et al., 2019), MTGNN (Wu et al., 2020), CrimeForecaster (Sun et al., 2020), HAGEN, ST-HSL, RGSCL, HAFusion, Building Footprints и street-network исследования.

**Данные:** Лима; H3 res 8; 2 211 ячеек; 5 каналов преступлений; 302 дня (01.01–29.10); окно 28 дней; таргет на следующий день. Не включать `violencia_familiar`. Train: 31.01–31.07 (182 дня); val: 08.08–15.09 (39); test: 23.09–29.10 (37); временные зазоры по 7 дней. Использовать точные даты из существующего проекта, включая год, а не выводить его из этого документа.

**Текущие результаты test, PAI@5%:** `ewm_30` 8.248, `a0_paper` 8.170, `a1_offset` 8.130, `a5_all_poi` 8.080. Spatial holdout (511 hidden-history cells, усреднение 3 seed): A1 ~4.05, A2 ~7.11, A5 ~7.26, static GBM 6.910. В абляциях `shuffle_time`, `loops_only`, `psi_zero` не дали убедительного ухудшения, а `offset_swap` резко ухудшил результат. **Не трактовать эти цифры как гарантию эффекта новой архитектуры.**

**Важная оговорка:** `a0_paper` — sketch-реализация, а `a0_authors` — faithful port авторского кода; метрик `a0_authors` в финальном отчёте нет. Не утверждать, что оригинальная архитектура ST-SHN уступает EWM-30, пока не выполнено её отдельное сравнение.

## 1. Обязательные инварианты и критерии качества

1. Сохранять прежние train/val/test, категории, H3-сетку, определения таргета и правила top-k. Не использовать test для выбора гиперпараметров или калибровки.
2. Все фичи на дату D должны быть известны на момент прогнозирования D: события строго до D, без будущих агрегаций; POI/OSM — из разрешённого snapshot. Для realistic deployment дополнительно проверить задержку регистрации.
3. Один и тот же evaluation code для EWM-30 и всех моделей: PAI@1/5/10%, hit@5%, PR-AUC, Brier, ECE; отдельно PAI по категориям, если доступны category-level logits.
4. Primary metric: **paired Δ PAI@5% относительно EWM-30 на тех же днях и ячейках**. 95% CI по day-block bootstrap (10 000 resamples), фиксированные seed для bootstrap, детерминированные tie-breaks. Для holdout — сравнение на идентичном hidden subset.
5. Не смешивать средние по seed с попарными дневными разницами. Хранить day-level prediction и day-level PAI для каждой модели и seed. Отдельно описывать способ агрегации по seed и дням.
6. Не выдавать статистически незначимое различие за победу. Указывать размер эффекта, CI, абсолютные метрики и стоимость inference.
7. Не использовать статистики нормализации, fit POI/urban encoders или отбор признаков с использованием test labels.
8. Не менять исходные `a0_*`, `a1_*`, `a2_*`, `a5_*` конфиги/чекпойнты. Новые эксперименты — отдельный namespace `v2_*`.
9. Любой новый метод обязан иметь **identity/no-op режим**, воспроизводящий baseline при нулевом residual, и отдельную trained ablation.
10. Входные и выходные схемы документировать, включая маску доступности истории.

## 2. Этап P0 — аудит и воспроизводимая точка отсчёта (обязателен до нового обучения)

### P0.1. Аудит метрик

В `report_stshn(1).md` разность опубликованных средних A0 (8.170) и EWM-30 (8.248) равна −0.078, тогда как paired Δ A0 vs EWM-30 указана −0.023. Аналогично A0 vs A1: разность средних +0.040, paired Δ +0.112. **Не исправлять числа вручную.** Найти, объясняется ли это seed aggregation, разными наборами дней, усреднением отношений, весами событий, калибровкой или ошибкой реализации.

**Сделать:**

- Восстановить pipeline: raw predictions → per-day top-k → per-day PAI → per-seed mean → paired bootstrap → report.
- Добавить таблицу с `mean(PAI_A)-mean(PAI_B)` и `mean(PAI_A-PAI_B)` на *одних и тех же* (day, seed) записях; при идентичных весах они должны совпадать с точностью float.
- Зафиксировать, что именно bootstrap пересэмплирует: дни, пары `(seed,day)` или агрегированные по seed дневные значения.
- Unit tests: идентичные прогнозы дают Δ=0 и CI=[0,0]; перестановка A/B меняет знак; инвариантность к порядку строк; тест на ties; одинаковые mask/denominator.
- Вывести machine-readable `evaluation_audit.json` и краткое объяснение в `evaluation_audit.md`.

**Gate:** переходить к утверждениям об улучшении только после воспроизводимого и объяснённого paired comparison. Если источник расхождения не установлен, можно реализовать модели, но нельзя объявлять победителя.

### P0.2. Зафиксировать baselines

- Восстановить EWM-30 без изменений и сохранить дневные predictions, а не только aggregate metrics.
- По возможности оценить `a0_authors` в том же протоколе (не смешивать с `a0_paper`).
- Сделать простой `offset_only` / `ewm_logit_only` контроль без обучаемого spatial/temporal encoder.
- Убедиться, что EWM-30 в качестве offset соответствует именно своей реализации (half-life, сглаживание, обработка нулей, границы окна, категории, availability lag). Не считать `a1_offset` эквивалентом EWM-30.

**Артефакт:** `baseline_manifest.json`: config hash, data hash, prediction hash, версия кода, метрики.

### P0.3. Обязательные LightGBM baselines для основного прогноза

**Добавить и выполнить все три варианта** наряду с EWM-30, ST-SHN и neural residual architectures. Использовать LightGBM (либо существующий GBM только для воспроизведения legacy `gbm_static_hidden_cells`); не подменять boosting случайным лесом.

| ID | Модель | Признаки | Цель |
|---|---|---|---|
| `v2_b1_lightgbm_temporal` | LightGBM classifier | causal lags 1/7/28/90, rolling counts, EWM-7/30, календарь, history availability mask | сильный табличный temporal baseline |
| `v2_b2_lightgbm_spatial` | LightGBM classifier | все признаки `b1` + POI + building morphology + road features + missingness mask | измерить вклад городской среды |
| `v2_b3_lightgbm_residual` | LightGBM residual model | признаки `b2`; прогнозировать поправку к зафиксированному EWM-30 logit | проверить, нужен ли neural residual encoder |

**Реализация `b3`:** использовать корректную residual-оптимизацию для бинарной цели: `logit(p_final) = logit(clip(p_EWM, eps, 1-eps)) + f_GBM(x)`. Реализовать через custom objective с базовым logit offset (градиент `sigmoid(base_margin + f) - y`, гессиан `p(1-p)`) либо эквивалентный воспроизводимый механизм. Не обучать регрессию на `y - p_EWM` и не выдавать её за эквивалентную логитной модели. Проверить, что `f_GBM=0` воспроизводит EWM-30 и что `base_margin` используется и при train, и при inference.

**Data hygiene:** все lag/rolling/EWM признаки причинные, рассчитываются только по доступным к моменту прогноза событиям; lag 90 при нехватке истории заменяется expanding statistic + mask. OSM building/road snapshot должен соответствовать разрешённому временному срезу. Fit preprocessing и любые target-based агрегаты — только train; validation для early stopping; test не используется для настройки.

**Fair comparison:** те же H3, даты, категории, маски и PAI@5%, что у neural моделей; фиксированный бюджет tuning на validation, одинаковый feature availability и честная маркировка различий в признаках. Для `b1–b3` обязательны 3 seeds `[0,1,2]` с seed-dependent training/tuning, сохранение OOF/val/test predictions, feature importance, параметров и latency. Если модель фактически детерминирована при заданном seed, это указать; не выдавать повторные идентичные запуски за независимую оценку.

**Cold start:** отдельно оценить `b2` и `b3` на 511 hidden-history cells, обнуляя/маскируя **все** производные признаки их истории. Для `b3` при отсутствии history использовать явно заданный prior/fallback, обученный без hidden-cell targets; нельзя подставлять EWM из скрытой истории. Сравнить с `v2_c0_static`, A2 и A5 на одинаковом holdout.

**Артефакты:** `boosting_manifest.json`, `boosting_feature_schema.json`, сохранённые модели и per-day/per-cell predictions, отдельная таблица `b1–b3` vs EWM-30 / residual neural models.


## 3. Этап P1 — residual architecture поверх сильного EWM baseline

**Гипотеза H1:** если пространственно-временная динамика полезна, сеть должна улучшать прогноз относительно фиксированного сильного prior, а не заново восстанавливать статическую карту риска.

### P1.1. Общий интерфейс `ResidualRiskModel`

На уровне модели:

\[
\operatorname{logit}(\hat p_{i,D}) = \operatorname{logit}(\operatorname{clip}(p^{EWM}_{i,D},\epsilon,1-\epsilon)) + \alpha\,r_\theta(X_{i,D-L:D-1}, C_D, S_i, M_{i,D}).
\]

Здесь `p_EWM` — **out-of-sample/causal** baseline на D, `r_theta` — residual network, `alpha` — ограниченный или регуляризуемый scale, `M` — mask доступности истории. Вычислять `p_EWM` в dataset/feature pipeline по тем же правилам, что baseline. Никакой future leakage. Если модель многоканальная, отдельно документировать агрегирование вероятности `any crime` (не предполагать независимость каналов без проверки). В первой итерации допустима отдельная бинарная голова `any crime` с точным соответствием baseline.

- Инициализировать последний линейный слой residual в ноль: на шаге 0 выход **в точности** равен EWM baseline.
- Ввести `alpha=0` как no-op test.
- Сравнить `alpha=1` и learned bounded scale, выбирая на val; регуляризовать residual к нулю (`lambda_residual * mean(r**2)`).
- Baseline `p_EWM` заморозить; валидационную калибровку выполнять одинаково для всех методов, отдельно проверить влияние калибровки на ranking и PAI.
- Использовать masked loss на hidden cells, если эксперимент с holdout. Не подмешивать masked zeros как реальные нулевые события.
- Вывести decomposition: baseline logit, residual logit, итоговый logit, residual magnitude по дням и ячейкам.

### P1.2. Минимальная матрица экспериментов

| ID | Архитектура | Изменение | Зачем |
|---|---|---|---|
| `v2_r0_ewm` | EWM-30 | неизменённый baseline | точка отсчёта |
| `v2_r1_offset_only` | EWM logit + scalar bias/scale | без пространственного/временного encoder | проверка калибровки/простого сдвига |
| `v2_r2_mlp` | EWM + residual MLP | per-cell lag aggregates 1/7/28/90 дней, calendar, missingness | минимальная обучаемая динамика |
| `v2_r3_tcn` | EWM + residual TCN | causal 1D temporal convolutions по 28 дням | проверка порядка/локальной динамики |
| `v2_r4_stgcn` | EWM + residual TCN + 1–2 graph conv | фиксированный H3-граф | полезность spatial message passing |
| `v2_r5_stshn` | EWM + residual ST-SHN encoder | адаптер существующего encoder, без изменения оригинала | нужен ли сложный hypergraph |

**Важно:** `lag 90` доступен только если фактически хватает предшествующей истории на каждую дату. В противном случае — causal expanding features + availability mask, без исключения дат и без будущих значений. Не изменять train split ради 90-дневного окна.

**Рекомендуемый стартовый search space** (только val, бюджет ограничен; сокращать поиск гиперпараметров, но не число архитектур):

- `hidden_dim`: 16, 32; `dropout`: 0.0, 0.1; `weight_decay`: 1e-4, 1e-3.
- TCN: 2–3 блока, kernel 3, dilation 1/2/4, строго causal padding, residual connections.
- GCN: 1 или 2 слоя, нормализованная adjacency, вариант self-loops-only как контроль.
- Residual penalty: 0, 1e-3, 1e-2; `alpha` фиксированный или ограниченно обучаемый.
- Не делать полный Cartesian grid. Использовать последовательный screening на val и фиксированный compute budget для всех семейств.

### P1.3. Обязательные архитектурные ablations

Для всех применимых архитектур **отдельно обучить** (не только подменить на inference):

1. Без temporal encoder, с тем же EWM baseline.
2. TCN с перемешанным временным порядком на train (контроль temporal order).
3. GCN с self-loops-only и random-neighbors graph.
4. ST-SHN без hypergraph и без inter-category attention.
5. Без EWM offset, чтобы количественно оценить зависимость от prior.
6. `residual=0` на inference, чтобы проверить точное возвращение EWM.

**Success P1:** primary paired Δ PAI@5% vs EWM-30 > 0, нижняя граница 95% CI > 0 на test **после выбора по val**; отсутствие явной деградации PR-AUC и калибровки. Если эффект только на val или test CI пересекает ноль — результат exploratory, не success. Из-за множественных тестов помечать сравнения exploratory; primary confirmatory comparison определить до просмотра test и по возможности проверить на дополнительном rolling-origin holdout.

**Обязательный запуск:** обучить и оценить **все** `r0–r5` независимо от val signal `r2/r3`. Отрицательные результаты не являются основанием пропускать архитектуры; использовать их для анализа. Останавливать отдельный запуск только при технической ошибке, NaN, нарушении корректности данных или заранее заданном лимите ресурсов; исправлять причину и повторять.

## 4. Этап P2 — архитектура spatial cold start

**Гипотеза H2:** статические признаки городской среды способны заменить недоступную историю и дать качественное ранжирование unseen-history cells. Текущие A2/A5 показывают перспективность, но не доказывают superiority над GBM.

### P2.1. Правильный prior при отсутствии истории

Обычный EWM для скрытой ячейки нельзя вычислять по её фактическим событиям. Сделать явно переключаемую смесь:

\[
\ell_{i,D} = g_{i,D}\,\operatorname{logit}(p^{EWM}_{i,D}) + (1-g_{i,D})\,\operatorname{logit}(p^{urban}_{i,D}) + r_\theta(\cdot),
\]

где `g` зависит от **доступности/объёма наблюдаемой истории**, а не от скрытых target labels; `p_urban` — статическая или calendar-conditioned вероятность из urban features. На hidden cells `g=0` по маске. Реализовать и **обязательно обучить/оценить оба варианта**: **hard gate** и **learned gate**. Проверить поведение для 0/7/28/90 дней доступной истории.

**Важная тонкость:** если история ячейки скрыта, любые её derived features, включая EWM, lag aggregates, normalization statistics по её target history, должны быть недоступны. Соседние ячейки могут сохранять историю только согласно заранее определённому holdout-протоколу.

### P2.2. Матрица экспериментов

| ID | Архитектура | Вход | Цель |
|---|---|---|---|
| `v2_c0_static` | существующий `gbm_static_hidden_cells` | текущие статические OSM | baseline cold start |
| `v2_c1_poi` | small MLP | существующие 77 OSM features | простой neural static baseline |
| `v2_c2_poi_urban` | small MLP | POI + building morphology + road features | вклад новых urban signals |
| `v2_c3_dual` | dual-branch MLP | temporal branch + urban branch + hard gate | один predictor для seen/hidden |
| `v2_c4_gated` | dual-branch + learned gate | то же + availability mask | адаптация к объёму истории |
| `v2_c5_ssl` | pretrained urban encoder + dual branch | multimodal embeddings | ценность self-supervised representations |

**Все `c0–c5` обязательны к реализации и запуску.** Для `c2/c5` обеспечить получение building footprints/road features с корректной датой snapshot и покрытием Лимы. Если нужных данных нет локально, реализовать воспроизводимый data-preparation pipeline и запросить согласование перед загрузкой крупных или лицензируемых наборов; после получения данных продолжить запуск. Отсутствие данных — временный `blocked`, **не разрешение пропустить архитектуру**. Не подменять недостающие признаки синтетическими без явного согласования.

### P2.3. Urban feature encoder

Простой baseline: `z_urban = MLP([log1p(POI counts), building stats, road stats, feature_missing_mask])`.

Рекомендуемые новые признаки, **если данные доступны**: число/площадь зданий, building coverage ratio, mean/std footprint area, компактность; road length per cell, intersection density, connectivity; POI counts/densities и entropy. Учитывать площадь land portion H3 и OSM coverage. Нормализовать только на train cells; fit transformations без target labels допустим при явно заявленной transductive постановке, но проверить inductive split отдельно.

### P2.4. SSL — обязательный эксперимент после supervised baseline

Реализовать минимальный contrastive pretraining двух views (POI ↔ building/road), inspired by RGSCL / ST-HSL / multimodal region literature:

- Positive pairs: views одной ячейки; negatives: другие ячейки в train geography.
- Avoid trivial location-ID memorization и false negatives для функционально похожих соседних районов.
- Сравнить frozen encoder и fine-tuned encoder с таким же parameter budget.
- Отдельно протестировать supervised MLP на тех же признаках; без этого нельзя приписать эффект SSL.
- Предобучение не должно использовать crime labels hidden cells.

### P2.5. Holdout и критерий

- Воспроизвести текущий split по ~20% родительских H3 res 6, 511 hidden-history cells, и **тот же список IDs** для всех моделей.
- Помимо исходного split, сделать 3–5 дополнительных geographic holdout folds, если позволяет compute; не выбирать лучший fold.
- Метрики только на hidden cells; сравнение с A2, A5, `gbm_static` и `v2_c1` на одинаковых датах.
- Paired day-block CI, а для оценки переноса между географическими областями дополнительно region-block bootstrap / fold-level dispersion (37 дней не отражают всю пространственную неопределённость).
- Secondary: quality on seen-history cells, чтобы gated model не ухудшала основной сценарий.

**Success P2:** убедительное положительное paired Δ vs `gbm_static` и vs A5 на hidden cells, без существенной деградации seen-history PAI. Если CI включает 0 — только гипотеза, не победа.

## 5. Этап P3 — adaptive / road graph (обязательный)

**Гипотеза H3:** информативная структура соседства не совпадает с геометрической H3 adjacency. Вдохновение: Graph WaveNet, MTGNN, HAGEN, street-network crime studies.

**Реализовать, обучить и оценить все `g0–g3` независимо от результатов P1/P2 и road smoothing.** Если road data отсутствуют, подготовить pipeline получения данных; временный `blocked` документировать и устранить перед завершением проекта. Не использовать val gain как gate для запуска.

| ID | Граф | Реализация |
|---|---|---|
| `v2_g0_h3` | fixed H3 adjacency | существующий reference |
| `v2_g1_road` | road connectivity | sparse graph по road topology, без leakage |
| `v2_g2_adaptive` | learned top-k adjacency | low-rank node embeddings, sparse top-k, regularization |
| `v2_g3_multiview` | H3 + road + urban similarity | gated weighted message passing |

Сравнивать при одинаковых temporal encoder, baseline prior и budget. Проверить self-loops-only, shuffled edges, learned graph density, чувствительность к k. Не использовать graph construction на test targets. Вести edge statistics и оценку compute/memory. Если фиксированный spatial graph не помогает, адаптивный граф не считать оправданным без самостоятельных убедительных результатов.

## 6. Общая матрица запусков и compute budget

**Всего 19 обязательных конфигураций:** `r0–r5` (6), `c0–c5` (6), `g0–g3` (4), `b1–b3` (3). Повторяющиеся baseline-реализации могут разделять один артефакт, но все ID должны присутствовать в итоговом manifest. Все четыре семейства запускать независимо от промежуточных метрик.

**Фаза A (smoke, CPU/GPU):** по одному seed, 2–3 эпохи на маленьком фрагменте для всех реализованных моделей; проверить shapes, loss, no NaN, save/load, deterministic inference, baseline identity. Не использовать smoke metrics для выбора моделей.

**Фаза B (полный архитектурный sweep, val):** seed 0, полное обучение **всех** `r0–r5`, `c0–c5`, `g0–g3`, `b1–b3` без условных пропусков. Одинаковые правила patience/early stopping и документированный бюджет; сравнить все архитектуры на val. Не смотреть test на этапе отбора.

**Фаза C (confirmation):** обучить **все trainable архитектуры** `r1–r5`, `c1–c5`, `g0–g3`, `b1–b3` на 3 seeds `[0,1,2]`; детерминированные baselines `r0/c0/g0`, если применимо, запускать без искусственного размножения seed. Для каждой архитектуры сохранить результаты на val. До открытия test зафиксировать все конфигурации и **один заранее определённый primary comparison**; test оценить однократно для всех зафиксированных архитектур и явно обозначить остальные сравнения как exploratory с поправкой/оговоркой на множественные проверки. При возможности добавить rolling-origin период.

**Фаза D (ablation):** выполнить предусмотренные архитектурные абляции для всех применимых семейств (`r`, `c`, `g`, `b`), не только финалистов; явно отмечать неприменимые абляции. Сравнить mean, std across seeds, paired CI, inference latency, peak VRAM, number of parameters.

**Правило при ограниченных ресурсах:** сокращать hyperparameter search, уменьшать параллелизм, ставить задачи в очередь и фиксировать бюджет, **но не исключать архитектуры по качеству предыдущих моделей**. Все семейства и архитектуры, включая `b1–b3`, обязательны. Не запускать все модели параллельно на одной GPU без resource accounting.

## 7. Архитектура кода и интерфейсы

Ожидаемые существующие модули (проверить в репозитории):

- `crime_h3/stshn/dataset.py`, `model.py`, `train.py`, `baselines_day.py`, `ablate.py`;
- `crime_h3/run.py`, `config.yaml`, `setup_cloud.py`;
- данные `data/h3/res8/stshn/`.

**Предлагаемое расширение, адаптировать к структуре repo:**

```text
crime_h3/stshn/
  v2/
    config.py                # typed config / validation
    features.py              # causal EWM, lags, masks, urban features
    residual.py              # ResidualRiskModel + MLP + causal TCN
    graph.py                 # fixed graph encoder; optional adaptive graph
    cold_start.py            # urban branch, hard/learned gate
    ssl.py                   # optional multimodal pretraining
    train.py                 # reusable train/eval loop
    experiments.py           # variant registry, seed orchestration
    evaluation.py            # paired day-level metrics and CI
    export.py                # prediction artifacts and manifests
  tests/
    test_v2_causality.py
    test_v2_baseline_identity.py
    test_v2_shapes.py
    test_v2_holdout_mask.py
    test_v2_metrics.py
```

Предпочесть reuse существующих датасетов, trainer и evaluator вместо копирования. Нужны ясные интерфейсы:

```python
# Псевдоинтерфейс, не требование к точным именам классов.
features = feature_builder.for_day(day=D, available_until=D-1, holdout_mask=mask)
logits, aux = model(features)   # [num_cells] для any-crime либо [num_cells, channels]
# aux: baseline_logits, residual_logits, gate, availability_mask
```

**Обязательные проверки:**

- `residual=0` → predictions точно равны EWM (до/после calibration проверять отдельно).
- Causal feature at D не меняется, если изменить данные на датах ≥ D.
- Для masked cell изменение её скрытой истории не меняет prediction.
- TCN output at D не зависит от future tokens; temporal shuffle тестируем отдельно.
- Train/val/test dates и H3 indices строго совпадают с legacy pipeline.
- При повторном запуске с тем же seed и config predictions совпадают в пределах заявленной численной погрешности.
- Все checkpoint files содержат model state, optimizer state, config, seed, feature schema, data hash и commit hash; resume не меняет результаты относительно непрерывного обучения сверх GPU nondeterminism.

## 8. Конфигурация и артефакты

Добавить отдельный `configs/stshn_v2.yaml` или эквивалент без поломки `config.yaml`:

```yaml
stshn_v2:
  enabled: false
  experiment: v2_r3_tcn
  h3_res: 8
  window_days: 28
  input_lag_days: 0
  seeds: [0, 1, 2]
  baseline: ewm_30
  output_head: any_crime
  residual:
    hidden_dim: 32
    dropout: 0.1
    scale: 1.0
    scale_learnable: false
    l2_penalty: 0.001
  tcn:
    kernel_size: 3
    dilations: [1, 2, 4]
    causal: true
  graph:
    kind: none
    layers: 0
  cold_start:
    enabled: false
    gate: hard
    history_mask_source: holdout
  evaluation:
    primary_metric: pai_at_5
    bootstrap_resamples: 10000
    bootstrap_seed: 2026
```

Это **пример схемы**, а не гарантированно совместимый конфиг: агент обязан адаптировать поля к существующей системе и задокументировать соответствие.

Каждый запуск должен сохранять:

```text
.../stshn/v2/<experiment>/<seed>/
  config_resolved.yaml
  run_manifest.json
  checkpoint_best.pt
  train_history.jsonl
  predictions_val.parquet
  predictions_test.parquet
  metrics_val.json
  metrics_test.json
  diagnostics.json
  report.md                       # обязательный подробный отчёт данного run
```

В `predictions_*.parquet` минимум: `date`, `h3_cell`, `seed`, `model_id`, `y_true_count`, `y_true_any`, `p_pred`, `p_ewm`, `residual_logit`, `is_hidden_history`, `history_available_days`; `p_ewm` на hidden cells должен быть null/недоступен, а не рассчитан по скрытой истории. Если сохраняются category probabilities, отдельные именованные колонки. Не экспортировать test predictions на screening runs до фиксации finalists.

Итоговый агрегированный отчёт:

- `results/stshn_v2/experiment_matrix.csv` — все run statuses, config hash, metrics, wall time, params, VRAM.
- `results/stshn_v2/paired_comparisons.csv` — `model_a`, `model_b`, `subset`, `delta_pai5`, `ci_low`, `ci_high`, `n_days`, `aggregation_method`.
- `results/stshn_v2/report.md` — агрегированный отчёт по всем архитектурам, ссылки на индивидуальные отчёты, гипотезы, результаты, отрицательные результаты, графики и выводы.
- `results/stshn_v2/reports/<experiment_id>/report.md` — **обязательный подробный итоговый отчёт для каждой из 19 архитектур**; `results/stshn_v2/reports/<experiment_id>/seeds/<seed>/report.md` — отчёт каждого обучающего запуска.
- `results/stshn_v2/reports/<experiment_id>/ablations/<ablation_id>/report.md` — отдельный отчёт каждой применимой абляции; неприменимые абляции отмечать в основном отчёте с причиной.
- `results/stshn_v2/evaluation_audit.md` — отдельный P0 аудит.

## 8A. Обязательная система подробных Markdown-отчётов для КАЖДОЙ архитектуры

**Критичное требование:** агрегированного `results/stshn_v2/report.md` недостаточно. Для **каждого** ID из `r0–r5`, `c0–c5`, `g0–g3`, `b1–b3` должен существовать самостоятельный, содержательный `report.md`, даже если модель проиграла baseline, не сошлась или запуск заблокирован. Пустые шаблоны, отчёты из одной таблицы и копирование общего отчёта под разными именами не принимаются. Результаты нельзя выдумывать: при `failed`/`blocked` отчёт объясняет причину, диагностические данные, попытки восстановления и точную команду повторного запуска. По завершении исправить блокировку и повторить, поскольку все архитектуры обязательны.

### 8A.1. Иерархия и имена файлов

```text
results/stshn_v2/
  report.md                                  # сводный отчёт всех 19 архитектур
  experiment_matrix.csv
  paired_comparisons.csv
  evaluation_audit.md
  reports/
    v2_r0_ewm/
      report.md                              # агрегат по seed/датам/подмножествам
      seeds/0/report.md                      # если seed неприменим: один deterministic run
      ablations/<ablation_id>/report.md
      figures/*.png                          # графики, на которые ссылается Markdown
    v2_r1_offset_only/report.md
    v2_r2_mlp/report.md
    v2_r3_tcn/report.md
    v2_r4_stgcn/report.md
    v2_r5_stshn/report.md
    v2_c0_static/report.md
    v2_c1_poi/report.md
    v2_c2_poi_urban/report.md
    v2_c3_dual/report.md
    v2_c4_gated/report.md
    v2_c5_ssl/report.md
    v2_g0_h3/report.md
    v2_g1_road/report.md
    v2_g2_adaptive/report.md
    v2_g3_multiview/report.md
    v2_b1_lightgbm_temporal/report.md
    v2_b2_lightgbm_spatial/report.md
    v2_b3_lightgbm_residual/report.md
```

`<experiment_id>` должен строго совпадать с ID в матрице экспериментов и `run_manifest.json`. `report.md` на уровне архитектуры строится из seed-level артефактов, а не заменяет их. Отчёты должны содержать **относительные ссылки** на локальные графики, конфиги, предсказания и машинно-читаемые метрики; никаких ссылок на временные абсолютные пути облачной VM. Для общих baseline допускается переиспользовать вычисления, но **отдельный отчёт для каждого ID обязателен**, с указанием общего source run.

### 8A.2. Обязательное содержание `reports/<experiment_id>/report.md`

Каждый отчёт обязан включать следующие разделы **в указанном порядке**:

1. **Паспорт эксперимента:** ID, семейство (`r/c/g/b`), название архитектуры, статус (`success/failed/inconclusive/blocked`), дата запуска, commit SHA, config/data/split hash, seeds, версия Python и ключевых библиотек, железо, runtime, ссылки на артефакты.
2. **Гипотеза и архитектура:** конкретная проверяемая гипотеза, отличие от исходного ST-SHN и EWM-30, текстовая схема data flow, входы/выходы, уравнения (если применимо), число обучаемых параметров; для LightGBM — objective, параметры и feature schema; для графов — способ построения adjacency; для SSL — positive/negative sampling.
3. **Данные и протокол:** временные границы train/val/test, H3 resolution, число ячеек, дни и число событий, категории, horizon, input window, history availability, snapshot OSM, preprocessing, источники и обработка пропусков; точное определение spatial holdout, список/хэш скрытых ячеек. Явно указать недоступные признаки и fallback.
4. **Обучение:** optimizer/objective/loss, learning rate, scheduler, epochs, batch size, early stopping, tuning budget, выбранные по val гиперпараметры, regularization, random seeds, checkpoint selection. Отдельно зафиксировать все попытки, ошибки и retry.
5. **Validation:** per-seed и aggregate PAI@1/5/10%, capture rate, PR-AUC, calibration (Brier/ECE при корректно определённых вероятностях), per-day разброс, per-category результаты (если есть), training curves; не заменять числа графиками.
6. **Test (только после freeze):** те же метрики, **отдельно full test и spatial cold start**; если постановка неприменима, указать `N/A` и техническую причину, а не выдавать пустые значения за нули. Для spatial cold start запрещено использовать скрытую историю. Отдельно `seen-history` и `hidden-history` subsets, если доступны.
7. **Сравнения:** одна таблица со значениями EWM-30, релевантного family baseline и текущей модели **на идентичных датах/ячейках**; paired Δ PAI@5%, 95% CI, метод bootstrap, n_days, n_cells, n_events, агрегирование по seeds; указывать `not comparable`, если условия отличаются. Для cold start обязательно A2/A5/static GBM; для `b1–b3` сравнение с нейросетевыми residual моделями.
8. **Диагностика:** train/val gap, стабильность по seed, NaN/grad norms (нейросети), feature importance и leakage checks (LightGBM), распределение residual и baseline identity (`r`/`b3`), gate weights (`c3–c5`), edge density/weights (`g`), false positives/negatives и разбор нескольких характерных дней/регионов без раскрытия чувствительных записей.
9. **Ablations:** перечень всех применимых абляций из P1/P2/P3, ID, что изменено, отдельный запуск или inference control, delta метрик, CI при наличии, ссылки на `ablations/<id>/report.md`; неприменимые — с объяснением. Нельзя выдавать inference-only perturbation за trained ablation.
10. **Стоимость:** train time, inference latency (с batch/hardware), peak RAM/VRAM, размер checkpoint/model, параметры и сравнение вычислительной стоимости с baseline.
11. **Вывод:** подтверждена ли гипотеза, сильные/слабые стороны, отрицательные результаты, неопределённость, возможные источники bias/leakage, ограничения, рекомендуемый следующий эксперимент. **Не утверждать значимость, если CI включает ноль.**
12. **Воспроизводимость:** точные команды подготовки данных, обучения, оценки и генерации отчёта; полный список путей к config, manifest, checkpoint/model, predictions, metrics, diagnostics, figures и hash/версии кода.

Для seed-level `seeds/<seed>/report.md` достаточно разделов 1–6, 8, 10, 12, но с **полными числами данного seed** и ссылками на логи. Итоговый architecture report агрегирует seeds, не теряя информацию о различиях.

### 8A.3. Обязательные таблицы и графики

В каждом итоговом отчёте должна быть Markdown-таблица `metric | val mean±std | test mean±std | EWM-30 | paired Δ | 95% CI | subset` (значения только из сохранённых метрик). Дополнительно: per-seed таблица, per-day PAI@5% и per-category таблица, если канал оценивается. Если `test` ещё закрыт, явно написать `NOT_EVALUATED` и не запускать test inference ради заполнения отчёта.

Сохранять и встраивать через относительные Markdown-ссылки минимум: (a) val learning curve / boosting metric curve (или объяснение для deterministic baseline), (b) daily PAI@5% модель vs baseline, (c) распределение paired day-level Δ, (d) calibration plot при вероятностном output, (e) один architecture-specific диагностический график (residual magnitude / gate by history length / feature importance / learned adjacency). Не строить графики из вымышленных данных. Если график неприменим или нет достаточных данных, явно объяснить это в отчёте. Для spatial cold start отдельно показать hidden vs seen, если сравнение определено.

### 8A.4. Автоматическая генерация, проверка и обновление

- Реализовать воспроизводимый entrypoint, например `python -m crime_h3.stshn.reporting --experiment-id <id> --results-root results/stshn_v2`, и `--all` для **всех 19 ID**. Генератор читает сохранённые `run_manifest.json`, `metrics_*.json`, `predictions_*.parquet`, `diagnostics.json`, `train_history.jsonl`, `paired_comparisons.csv` и конфиги; он **не обучает модель повторно** и не вычисляет неизвестные метрики «по памяти».
- Генерировать seed report после каждого законченного run, architecture report после завершения всех seeds, обновлять aggregate `report.md` после каждого семейства и в конце. На этапе validation допустим промежуточный отчёт без test с пометкой `NOT_EVALUATED`; после frozen test обновить тот же файл.
- Создать `report_manifest.json` с `experiment_id`, `status`, `seed_report_paths`, `architecture_report_path`, `ablations`, `figure_paths`, `source_hashes`, `generated_at`, `report_schema_version`. В общем отчёте — индекс ссылок на все 19 индивидуальных отчётов.
- Ввести `validate_reports.py` (или CLI `--validate`), который проверяет: **19/19** architecture reports существуют и непустые; ID/seed/status совпадают с manifest; обязательные заголовки/таблицы есть; пути к графикам и артефактам существуют; показатели численно совпадают с JSON/CSV в заданной tolerance; отсутствуют `TODO`, `TBD`, `placeholder`, `NaN` без пояснения, пустые CI и фиктивные `0`; ссылки относительные; для каждого завершённого seed есть seed report; все применимые ablation reports присутствуют. Отдельно проверять, что test metrics не появились до frozen-test stage.
- Валидатор должен **завершаться с nonzero exit code** при ошибке и выдавать `report_validation.json` с перечнем нарушений. Включить его в CI/финальный pipeline; финальный статус `complete` запрещён до успешной проверки отчётов.
- Автоматические отчёты должны быть подробными, но не генерировать искусственные выводы: если интерпретация не следует из чисел, использовать явную формулировку «данных недостаточно»; добавлять экспертные выводы отдельно и маркировать их как интерпретацию.

### 8A.5. Definition of Done для отчётности

**Невыполнение любого пункта ниже означает, что исследование не завершено:**

- [ ] **19/19** индивидуальных `reports/<experiment_id>/report.md` созданы и содержат все обязательные разделы; не просто статусы.
- [ ] Все фактически выполненные seed runs имеют `seeds/<seed>/report.md`; все применимые абляции имеют отдельные `.md` отчёты.
- [ ] Для каждого успешного эксперимента есть числовые val/test результаты, paired comparison, диагностические графики и воспроизводимые команды; для `blocked/failed` есть полноценный incident report и план повторного запуска.
- [ ] Общий `report.md` содержит таблицу всех 19 ID, гиперссылки на индивидуальные отчёты, сравнения между семействами и объяснение отрицательных результатов.
- [ ] `report_manifest.json` и `report_validation.json` сохранены, `validate_reports.py --all` завершается успешно, а все значения согласованы с machine-readable артефактами.

## 9. Инфраструктура

Следовать существующему Nebius H100 workflow из implementation plan. Пример (проверить фактические CLI arguments):

```bash
python3 setup_cloud.py --setup-remote
python3 setup_cloud.py --run --run-module crime_h3.run --run-args "--stage stshn_tensor stshn_baselines"
# Новый entrypoint/стадию v2 агент добавляет после проверки существующей CLI.
python3 setup_cloud.py --pull --pull-results --results-path data/h3/res8/stshn
```

- Реализовать dry-run, smoke-test и resume после preemption.
- Не перезаписывать legacy metrics/checkpoints; использовать atomic writes.
- Не начинать expensive run без успешных unit tests и baseline identity test.
- Логировать длительность эпох, peak GPU memory, best val epoch, причины early stopping.
- Убедиться, что rsync/pull не перезаписывает результаты другим seed (известная проблема в предыдущих запусках).

## 10. Критерии приёмки PR и итогового исследования

### PR1 — Evaluation + baseline

- [ ] Объяснено расхождение aggregate vs paired Δ; воспроизводимый audit.
- [ ] EWM-30 и offset-only дают корректные предсказания и сохранённые day-level артефакты.
- [ ] Unit tests для leakage, masks, paired bootstrap и top-k ties проходят.

### PR1b — Boosting baselines

- [ ] Реализованы и запущены **все `b1–b3`** на validation и test по общему протоколу.
- [ ] Проверены causal features, train-only fitting, корректный base-margin offset для `b3` и identity при нулевой поправке.
- [ ] `b2/b3` оценены также на spatial holdout без утечки скрытой истории.
- [ ] Сохранены LightGBM models, configs, feature schema, predictions, seed-level metrics, paired CI, latency.

### PR2 — Residual models

- [ ] Реализованы и запущены **все `r0–r5`**, включая `r4/r5`, без gating по метрикам.
- [ ] `residual=0` воспроизводит EWM-30.
- [ ] Сохранены val metrics, configs, checkpoints, predictions, training diagnostics.
- [ ] Есть trained ablations и сравнение с EWM-30.

### PR3 — Cold start

- [ ] Реализованы и запущены **все `c0–c5`**, включая `c2/c4/c5`; необходимые данные подготовлены, history mask корректна.
- [ ] На скрытых ячейках ни одна ветка не использует их историю.
- [ ] Есть paired comparison с A2/A5/static GBM на том же holdout.

### PR4 — Graph architectures

- [ ] Реализованы, обучены и оценены **все `g0–g3`**, включая road и adaptive graph.
- [ ] Подготовлены необходимые road/urban признаки, выполнены graph ablations и контроль leakage.

### PR5 — Research report

- [ ] **Для каждой из 19 архитектур** сохранён подробный `reports/<experiment_id>/report.md` по схеме §8A; отдельно сохранены seed-level и применимые ablation `.md` отчёты.
- [ ] Генерация отчётов автоматизирована, `report_manifest.json` создан, `validate_reports.py --all` проходит; общий отчёт ссылается на все 19 индивидуальных.

- [ ] Для каждого эксперимента есть статус `success / failed / inconclusive / blocked`.
- [ ] Отдельно представлены full test и spatial holdout, 3 seeds, CI, wall time и params.
- [ ] Выводы отделяют observed results от hypotheses; не скрывают отрицательные результаты.
- [ ] Приложены точные команды воспроизведения и список изменений.

## 11. Порядок действий кодового агента

1. Прочитать существующий код, четыре исходных артефакта и релевантные секции `combined.md`; вывести краткую карту модулей и обнаруженные несовпадения с этим планом.
2. Создать отдельную feature branch и выполнить P0, включая unit tests и audit. Не исправлять legacy отчёт без воспроизводимого объяснения.
3. Реализовать reusable causal EWM feature provider и `ResidualRiskModel` с no-op тестом.
4. Реализовать **все `r0–r5`**, провести smoke + полный val sweep, сформировать interim report. Результаты `r2/r3` не влияют на запуск `r4/r5`.
5. Реализовать **все `c0–c5`** и корректный history availability gate; подготовить building/road data и провести spatial holdout evaluation для каждой архитектуры.
6. **Обязательно** реализовать building/road features, SSL и **все `g0–g3`** adaptive/road/multiview graph модели. Отсутствующие данные сначала получить с согласованием, затем завершить эксперименты независимо от промежуточных метрик.
7. Зафиксировать конфиги и seeds **для всех архитектур**, провести 3-seed confirmation и единый test evaluation для полного набора; primary hypothesis определить заранее, остальные сравнения пометить exploratory; выполнить paired bootstrap.
8. Сгенерировать **19 подробных индивидуальных Markdown-отчётов** (плюс seed-level и ablation reports), выполнить `validate_reports.py --all`, затем подготовить сводный `report.md`, воспроизводимые артефакты и краткое решение: что реально улучшилось, что не улучшилось, и что делать дальше.

## 12. Происхождение идей и границы утверждений

**Подтверждено существующим проектом:** сильный EWM-30; слабые признаки полезности temporal/hypergraph ablations; заметная роль offset; выигрыш POI в spatial holdout; отсутствие убедительного улучшения на обычном test.

**Поддержано литературой как семейства методов:** STGCN/Graph WaveNet/MTGNN — temporal/spatial blocks и adaptive graph; ST-HSL/RGSCL — self-supervised spatial representation; HAFusion и multimodal works — fusion urban views; street-network papers — road-based spatial units; building footprint works — morphology features.

**Новые исследовательские гипотезы этого плана, не результаты статей и не доказанные факты:** EWM-30 + residual TCN; hard/learned gate между EWM и urban prior; их комбинация в одну модель; expected PAI gains. Не указывать предполагаемые численные приросты до измерений.

**Сфера применения:** модель оценивает риск *зарегистрированных* событий в географических ячейках, а не индивидуальную преступность людей. Учитывать reporting bias, неполноту геокодирования, временную задержку регистрации и нестабильность прогнозов по малым категориям. Не использовать выводы для индивидуального профилирования или автоматического назначения санкций.
