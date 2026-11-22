# Фактчек статьи 2: несколько архитектур и три протокола

## Источники расширенного архитектурного обзора

Редакция 2026-11-18 расширена по запросу автора. ST-SHN — один технический пример;
численные сравнения остальных моделей остаются внутри своих протоколов.

| Раздел | Источник | Существенное ограничение |
|---|---|---|
| Lima v2 | [Сводка](../../results/stshn_v2/report.md), [аудит](../../results/stshn_v2/evaluation_audit.md) | Различать оценки сидов и ансамбля; не смешивать full и hidden |
| Lima Phase 2 | [Отчёт](../../results/phase2/report.md), [baseline reconciliation](../../results/phase2/baseline_reconciliation.md) | Исходные показатели не являются объединённой оценкой всех фолдов |
| GRU/TCN районов | [Stage A](../../data/chicago/reports/chicago_research/stage_a_baseline.md) | PAI не равен точности количества; статичность выбора проверена в Stage D |
| Графовые районы | [Stage B](../../data/chicago/reports/chicago_research/stage_b_screening.md), [исправленный GWNet](../../data/chicago/reports/chicago_research/stage_b_gwnet_corrected.md) | Старый GWNet невалиден; финал MTGNN — no-mixhop |
| Категориальные районы | [Stage C](../../data/chicago/reports/chicago_research/stage_c_v1.md), [DeepCrime](../../data/chicago/reports/chicago_research/stage_c_deepcrime.md) | В старом отчёте есть устаревшие фразы. Использованы явные таблицы; не перенесён противоречивый вывод о вреде ST-SHN hypergraph |
| Представления районов | [Aggregate](../../data/chicago/reports/chicago_research/stage_d_aggregate.md), [HAFusion](../../data/chicago/reports/chicago_research/stage_d_hafusion_mp.md) | Seed 0, дневные адаптации; full-input GRU не matched zero-context контроль |
| Правило отбора | [Multiview/knapsack](../../data/chicago/reports/chicago_research/stage_d_multiview.md) | Изменение evaluator, а не архитектурный прирост |
| H3 графы | [H1](../../data/chicago/reports/geo_h3_h1/20261118T065533244249Z.md), [H1b](../../data/chicago/reports/geo_h3_h1b/20261118T070618688247Z.md) | Seed 0; learned support отличается от физического H3 |
| H3 категории | [Скрининг](../../data/chicago/reports/geo_h3_categories/20261118T073601642667Z.md), [3 seeds](../../data/chicago/reports/geo_h3_category_seeds/20261118T082233827729Z.md), [граф](../../data/chicago/reports/geo_h3_category_graph/20261118T075324989336Z.md) | Macro по 15 категориям не равен total PAI |
| H3 residual | [Event attention](../../data/chicago/reports/geo_h3_event_attention/h3_event_attention_20261118T142409Z.md), [history](../../data/chicago/reports/geo_h3_residual_history/h3_residual_history_20261118T143658Z.md) | Прирост всей поправки не изолирует вклад taxi/attention; 7-day blocks |

Исходные N01–N13 и их manifest описывают только лимский кейс ST-SHN.
Дополнительные таблицы обзора имеют прямые источники в тексте, без синтетических
графиков и без сравнения абсолютных значений разных evaluator.

## Источники технического кейса ST-SHN и исходных фигур

| Утверждение | Проверяемый источник | Граница вывода |
|---|---|---|
| 302 дня, 2 120 ячеек, пять каналов, 71 715 записей | [Сводка тензора](../../data/lima/h3/res8/stshn/report_tensor.json), [сборщик](../../crime_h3/stshn/build_tensor.py) | Отфильтрованные зарегистрированные события, не оценка всего охвата. |
| Train `[30,212)`, validation `[219,258)`, test `[265,302)` | [`day_splits`](../../crime_h3/common.py), [индекс дат](../../data/lima/h3/res8/stshn/days.parquet), [конфиг](../../crime_h3/config.yaml) | Gap применяется к целям. Окно первого тестового дня `[237,265)` использует даты до цели. |
| Порядок sketch и отличия автора | [`forward`, `hyper`, `hyper_raw`](../../crime_h3/stshn/model.py), [`VARIANTS`](../../crime_h3/stshn/train.py), [архивный план](../../docs/archive/st_shn_implementation_plan.md) и [авторский код](https://github.com/akaxlh/ST-SHN) | Порт не включает автоматический переход на 30 дней или авторский evaluator; сопоставимый Lima test score не подтверждён. |
| Loss, настройки обучения, выбор весов и калибровка | [Код обучения](../../crime_h3/stshn/train.py), [загрузчик](../../crime_h3/stshn/dataset.py), [конфиг](../../crime_h3/config.yaml) | Лимит 40 эпох — настройка, не число реально пройденных эпох. Метрика выбора чекпоинта — сырая validation PAI, калибровка позже. |
| Табличные EWM-30 8,248, A0 8,170, A1 8,130, A5 8,080 | [Исторический отчёт](../../data/lima/h3/res8/stshn/report_stshn.md), [код бейзлайнов](../../crime_h3/stshn/baselines_day.py) | Точечные значения из одного legacy-отчёта; не пересчитанные текущие файлы. |
| Историческая парная Δ A0 − EWM-30: −0,0234 [−0,1383; +0,0870] | [Сохранённый аудит](../../results/stshn_v2/evaluation_audit.json), [его код](../../crime_h3/stshn/v2/audit.py), [evaluator](../../crime_h3/evaluate.py) | Среднее сырых прогнозов A0 против сохранённых калиброванных баллов EWM. Интервал не переносится на −0,078 и не оценивает разброс сидов. |
| Абляции — вмешательство на инференсе; знак `clean − perturbed` | [Историческая таблица](../../data/lima/h3/res8/stshn/report_stshn.md#trained-model-ablations-plan-75), [реализация](../../crime_h3/stshn/ablate.py) | Один checkpoint, точный исторический variant/seed не подтверждён. Близость PAI не доказывает стабильность рангов. |
| Masked-history: 511 ячеек; A1/A2/A5/GBM | [Отчёт](../../data/lima/h3/res8/stshn/report_stshn.md#hidden-history-cells-plan-74), [маска и входы](../../crime_h3/stshn/dataset.py), [валидация](../../crime_h3/stshn/train.py) | Ячейки исключены из train-loss, но не из графа; их validation-метки участвуют в выборе и калибровке ST-SHN. Не строгий пространственный cold start. |
| Лима: вклад OSM при доступной истории | [Парные контрасты против A1](../../data/lima/h3/res8/stshn/report_stshn.md), [настройки вариантов](../../crime_h3/stshn/train.py) | Все пять интервалов включают ноль. Общий тест и masked-history оцениваются на разных множествах ячеек. |
| Лима: покрытие сетки, записей и OSM | [Кандидаты H3](../../data/lima/h3/res8/cells_all.parquet), [статические признаки](../../data/lima/h3/res8/static_features.parquet), [тензор](../../data/lima/h3/res8/stshn/report_tensor.json), [сборщик OSM](../../crime_h3/osm_features.py) | Порядок 2 120 ID в статике совпадает с итоговой сеткой. Для POI преобразовать `poi_*_k0` обратно в целые счётчики через `round(expm1(x))`, затем считать объекты и ячейки с ненулевым счётчиком. Соседние кольца не включены. |
| Чикаго: покрытие сетки, POI и такси | [Манифест H3](../../data/chicago/research_h3/h3_res9_v1/manifest.json), [аудит POI и такси](../../data/chicago/reports/h3_poi_coverage/report.md) | Сетка отобрана по событиям train‑2023; OSM — ретроспективный снимок; такси — число дней с опубликованными районными агрегатами, а не полнота всех OD-пар. |
| Чикаго: районное сравнение ST-SHN, GRU и EWM | [Stage A](../../data/chicago/reports/chicago_research/stage_a_baseline.md), [Stage C](../../data/chicago/reports/chicago_research/stage_c_v1.md) | 77 районов, разведочный тест‑2025. Интервал GRU против EWM не относится к одно-сидовым вариантам ST-SHN. |
| Чикаго H3: POI, такси и поправка к EWM | [POI](../../data/chicago/reports/geo_h3_h2/20261118T071458600634Z.md), [такси](../../data/chicago/reports/geo_h3_h2c_taxi/h2c_taxi_20261118T124237Z.md), [сравнение поправок](../../data/chicago/reports/geo_h3_event_attention/h3_event_attention_20261118T142409Z.md) | Разные контроли внутри отдельных серий. Прирост всей поправки не выделяет вклад такси; разведочный тест не заменяет подтверждение на новом периоде. |

## Что воспроизводит текущий срез

При пересчёте на `X_counts[265:302].sum(-1).astype(float32)`, трёх `pred_test_a0_paper_{0,1,2}.npy` (последняя голова) и `pred_test_ewm_30.npy` получаются:

| Величина | Сохранённый аудит / отчёт | Текущий срез |
|---|---:|---:|
| PAI ансамбля сырых прогнозов A0 | 8,2241 | 8,2054 |
| PAI сохранённой карты EWM-30 | 8,248 (округлено до трёх знаков) | 8,2475 |
| Парная Δ, A0 − EWM-30 | −0,0234 [−0,1383; +0,0870] | −0,0421 [−0,1603; +0,0683] |
| Средний PAI трёх калиброванных сидов A0 | 8,170 (округлено до трёх знаков) | 8,1820 |

Это **два разных расхождения**: (1) внутри исторических материалов опубликованы разные способы оценки, что объяснено аудитом; (2) байты текущих локальных массивов не восстанавливают сохранённые оценочные числа исторической версии. Причина (2) не установлена. Текущий пересчёт не подменяет ни одну историческую цифру. Хэши входов для проверки (2) зафиксированы в записи N08.

## Фигуры и воспроизведение

- [Манифест N01–N13](figures/figure_manifest.json): пути и SHA‑256 источников, split, фильтры, агрегация, файлы и ограничения.
- [Подписи](captions_ru.md) и [alt-текст](alt_text_ru.md) на русском.
- N07: выбран один архивный лог `a0_paper` seed 0, 24 последовательные записи `loss/train` и `val/pai5`, максимум validation `8,0374708` на эпохе 18 (нумерация с 1). Значение совпадает с `best_val_pai5` сохранённого checkpoint с точностью `10⁻⁶`. Другой лог под тем же именем сида имеет другой максимум и не объединяется с этим рядом.
- N08: `BLOCKED` для исторического посуточного сравнения, пока не восстановлены соответствующие аудиту посуточные прогнозы. N13 визуализирует только итог сохранённого аудита и порядок расчёта, без реконструкции дневных данных.
- N10: `BLOCKED`, пока нет подтверждённых посуточных прогнозов до и после вмешательств для одного и того же checkpoint. Один PAI не определяет ранговую стабильность.
- N11: геометрия только из H3-ячеек; фиксированный seed 0 выбирает 16 из 82 родителей, давая 511 дочерних ячеек. Нет координат отдельных событий. Значения нейросети — средние округлённых строк отчёта, подписи до сотых.

Рендер из корня проекта (требуются перечисленные в манифесте локальные исторические артефакты):

```bash
uv run --no-sync python -m articles.02_stshn_training_and_ablations.build_figures
```

Рендер читает данные и логи, не запускает обучение или новый инференс.

## Инфраструктурный бюджет

[Аудит](infrastructure_audit.md), [машиночитаемые значения](infrastructure_audit.json),
[скрипт](audit_infrastructure.py): 446 CUDA-эпох, 33 954 записанные секунды,
9,4317 часа. Это один архив `remote_logs/crime_h3.run.log`, не полный расход
H100-часов и не billing. Полная стоимость и полное время аренды не заявлены.
Не суммировались потенциально перекрывающиеся логи, alias metrics и интервалы
между разрозненными проверками VM. GPU H100 80GB подтверждена логом очереди,
ресурсы VM — параметрами создания в `cloud_setup.log`.

Дополнительные таймеры архитектур: [таблица](architecture_times.md), [CSV](architecture_times.csv), [скрипт](audit_architecture_times.py). Это wall time процессов, не подтверждённый итог H100 billing.

## Концептуальные изображения G01–G03

Добавлены 2026-11-20; не отображают измерения или выученные связи. ImageGen-обложка и две воспроизводимые поясняющие схемы отделены от научных фигур N01–N13. [Происхождение, prompt и SHA-256](figures/editorial_graph_manifest.json).

## Mermaid-архитектуры по первичным статьям

Приложение E содержит 14 упрощённых авторских архитектур. Первичные источники —
локальные тексты статей из `docs/md/`, указанные у каждой схемы. Для ST-HSL явно
сохранён авторский spatial/temporal convolution encoder; GRU относится к нашему адаптеру.
У MiST обозначен авторский LSTM, у DCRNN — encoder/decoder и scheduled sampling;
у DeepCrime — crime/anomaly ветки, отсутствующая anomaly-ветка отмечена как отклонение.
HAFusion разделён на HALearning → ViewFusion → RegionFusion.
Схемы не служат подтверждением полного воспроизведения публикаций.
[Тексты схем, разделы источников и SHA-256](architecture_mermaid_sources.json).

## Источники протоколов

Источники протоколов: [Лима](../../data/lima/h3/res8/stshn/report_tensor.json), [районные бейзлайны](../../data/chicago/reports/chicago_research/stage_a_baseline.md), [H3 manifest](../../data/chicago/research_h3/h3_res9_v1/manifest.json).

## Ревью согласованности текста

[Подробное ревью 2026-11-20](editorial_review_20261120.md): исправлены определения, области метрик, подписи и границы выводов; научные значения таблиц и интервалы сохранены.
