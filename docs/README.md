# Документация проекта

Навигация актуализирована 2026-11-18. Контракты и команды сверяются с кодом;
результаты обучения берутся из manifest и отчёта конкретного запуска.

## Действующие документы

| Документ | Назначение |
|---|---|
| [Chicago dataset](chicago_dataset_plan.md) | Crimes, mobility/OD, OSM, ETL и версии Silver/Gold |
| [Chicago research](chicago_graph_research.md) | Архитектуры, протокол сравнений, статусы этапов и план H3 ↔ район ↔ OD |
| [Toronto implementation plan](toronto_implementation_plan.md) | План TPS → Bronze/Silver/Gold, OSM, районного benchmark и проверки пригодности H3; реализация не начата |
| [Mexico City implementation plan](mexico_city_implementation_plan.md) | План FGJ → Bronze/Silver/Gold, OSM, H3 benchmark и контроля по alcaldías; реализация не начата |
| [Geo events](geo_events.md) | Точечный Gold, H3, привязки районов и границы интерпретации |
| [Покрытие категорий H3](chicago_h3_category_coverage.md) | Train-only правила категориального скрининга |
| [Lima research](lima_research.md) | SIDPOL/OSM, слои, ST-GNN/ST-SHN, диагностика и ограничения |
| [OSM implementation](osm_implementation.md) | Реализованный POI-конвейер Лимы и справка по альтернативам |
| [Nebius CLI](nebius_cli.md) | VM, деплой, замена Gold, получение результатов |
| [Taxi trajectory pipeline](../pipelines/trajectories/README.md) | Porto/T-Drive: ETL, дорожные графы, обучение на VM, офлайн-скоринг; [история прогонов](trajectory_migration.md) |
| [inDrive input](indrive_input.md) | Отдельная проектная постановка для предполагаемых закрытых данных |

Общие правила работы — [AGENTS.md](../AGENTS.md), команды проекта — [README](../README.md).
Сводка количества и наполненности гексов по районам:
[отчёт](../data/chicago/reports/h3_area_coverage/report.md),
[CSV](../data/chicago/reports/h3_area_coverage/year_area.csv).

## Материалы статей

- [Статья 1: редакционные требования и происхождение фигур](../articles/01_lima_boosting/README.md).
- [Статья 2: план ST-SHN и абляций](../articles/02_stshn_training_and_ablations/article_plan.md).
- [Английская версия статьи 1](../articles/01_lima_boosting_eng/README.md).

## Архив спецификаций

Планы сохранены целиком как исторические источники; их CLI, размеры и статусы
не считаются текущим контрактом реализации.

- [Исходный H3/GNN-план](archive/crime_h3_gnn_plan.md).
- [ST-SHN v1](archive/st_shn_implementation_plan.md).
- [ST-SHN v2](archive/STSHN_ARCHITECTURE_EXPERIMENTS.md).
- [Phase 2 / ST-SHN v3](archive/reaseach_phase_2.md).
- [Ревью до консолидации](archive/documentation_review_20261118.md): прежние имена и номера строк.

## Что объединено

| Прежние файлы | Куда перенесена существенная информация |
|---|---|
| `project_description.md`, `data_description.md`, `crime_h3_implementation.md` | `lima_research.md`: разбор моделей, схемы/модули данных и адаптация первоначального плана; устаревшие повторные таблицы результатов удалены |
| `osm_integration.md` | `osm_implementation.md`: альтернативы, работа с CRS и различие POI/дорог/подложки |
| `editors_notes.md` | `articles/01_lima_boosting/README.md`: требования к тексту, фигурам и открытые задачи; прежнее состояние VM исключено |
| `ARTICLE_02_STSHN_NEURAL_ARCHITECTURES_PLAN.md` | `articles/02_stshn_training_and_ablations/article_plan.md` |

`docs/md/` содержит литературу и объединённый `combined.md`. Парные экспорты
различаются по содержимому, поэтому при этой консолидации не удалялись.
Экспериментальные run-каталоги, исторические научные отчёты и сами модели не изменялись.
