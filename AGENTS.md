# AGENTS.md — рабочий цикл проекта

Chicago crime-прогнозирование: `uv run -m pipelines.chicago.etl --stage silver` (также `bronze` и `gold`),
версионированные слои (`pipelines.chicago.versions`), research-трек
(`research/chicago/main.py build|train|check|list`, этапы A–C из
`docs/chicago_graph_research.md`), geo-слой (`research.chicago.geo`, H3 res9).
Тяжёлые расчёты (ST-SHN, Lima-цепочки) идут на облачной VM.

## Базовые правила

- Все команды — через `uv run ...` из корня репозитория; зависимости уже в `pyproject.toml`.
- Перед любым деплоем на VM: `uv run python -m unittest discover -s tests` (весь набор
  должен пройти).
- Никогда не передавай JSON-kwargs через inline ssh-команды — кавычки ломаются на слоях
  ssh/nohup/bash. Всегда создавай скрипт в `research/chicago/configs/*.sh`, `scp` его на VM
  и запускай `nohup bash ...`. Существующие: `stage_b_screening.sh`, `stage_b_finals.sh`,
  `stage_c_screening.sh`, `stage_c_finals.sh`, `stage_c_stshn.sh` (GPU-обязательный).
- Не коммитить, не удалять чужие run-каталоги; runner сам создаёт immutable-каталоги
  `data/chicago/results/<track>/<experiment_id>/<run_id>/` и отказывается перезаписывать
  существующий run (для продолжения — `--resume <run-dir>`).
- Внутри одного эксперимента читать данные только по pinned-версиям
  (`data/chicago/versions/...`), не по mutable-ссылкам `silver/`, `gold/`.

## Цикл: деплой на VM → ожидание → проверка результатов

VM — preemptible H100 (Nebius), IP и SSH-ключ берутся из последней записи `is up: id=`
в `cloud_setup.log`; обычно: `ssh -i ~/.ssh/nebius ubuntu@<ip>`. VM может быть вытеснена в
любой момент (уже случалось 2026-11-17): процессы и диск теряются, результаты — только то,
что успели спулить локально.

### 1. Деплой

```bash
make deploy-code                                          # ~110 МБ, rsync -av, безопасно повторять
make deploy-data DATA_SRC=./data/chicago/ REMOTE_DATA_DEST=project/data/chicago/
# (~1.5 ГБ при смене Bronze; --update пропускает неизменённое; Gold ставится как активная
#  версия versions/gold/<v> + симлинк, старые удалённые Gold-версии заменяются)
# Если на VM пересоздан диск — дополнительно Lima-данные для маркеров resume:
make deploy-data DATA_SRC=./data/lima/h3/ REMOTE_DATA_DEST=project/data/lima/h3/
```

После деплоя сверить md5 критичного файла (один раз словили расхождение):
`md5 -q <file>` локально против `ssh ... md5sum ~/project/<file>`.

### 2. Запуск

```bash
# на VM обязательно экспортировать PATH (uv лежит в ~/.local/bin):
ssh -i ~/.ssh/nebius ubuntu@<ip> 'cd ~/project && export PATH="$HOME/.local/bin:$PATH" && \
    nohup bash research/chicago/configs/<script>.sh <args> > <name>.log 2>&1 & echo LAUNCHED'
```

Затем убедиться, что процесс реально жив, а не умер мгновенно:

```bash
ssh ... 'pgrep -af "main.py train|<script>" ; tail -5 ~/project/<name>.log; \
          nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader'
```

Нюансы:
- Пустой лог ≠ зависло: INFO печатается только по завершении сида; прогресс —
  по mtime `checkpoints/last_seed*.pt` и `%CPU` процесса.
- GPU-обязательные модели (stshn): `nvidia-smi` должен показать 100% / десятки ГБ.
  Если 0% при живом процессе — что-то считается на CPU (один раз runner был примонтирован
  к CPU: графи-тензоры не переносились на device — уже исправлено, но проверяй).
- `pkill -f` может «не убить» — после kill проверяй `pgrep -af` и при необходимости
  `kill -9 <pid>` по номеру; зомби на GPU виден в `nvidia-smi` (держит память при 0%).

### 3. Ожидание

- Локальные расчёты: фоновый процесс + `monitor` с ограничением времени; для длинных —
  `start` и одно `schedule_wakeup`/`cron` с самозачисткой (см. примеры в истории сессии:
  health-check каждые 2 часа, удаление по `QUEUE DONE`).
- Во время Lima-обучения можно параллельно деплоить Chicago-данные: rsync не мешает
  GPU-процессу.

#### Фоновая проверка VM и автоскачивание

1. После запуска записать IP, PID и **уникальное имя лога очереди**; проверить, что
   процесс стартовал. Очередь печатает маркер завершения каждого варианта после
   записи его артефактов (`ARM_DONE <arm>` или `OK <experiment_id>`), а маркер всей
   очереди — отдельной строкой и только при успехе. Обёртка сохраняет exit code
   в `<log>.status`, если завершилась штатно. Пустой лог, `0%` GPU и недоступный
   SSH сами по себе не означают ни успех, ни сбой.
2. Запустить **один локальный фоновый watcher** на конкретный IP и лог: первая
   проверка сразу, затем **каждые 5 минут** для Chicago research / H3, если пользователь
   не задал другой интервал. Для длинных очередей допустим интервал 15–30 минут.
   Ограничить число проверок: штатные Stage D watcher-скрипты ждут около 3 часов.
   Не дублировать watcher ручным циклом `sleep`/`tail` или вторым планировщиком.
3. На каждой проверке скачивать лог в `remote_logs/` и синхронизировать через
   `rsync` только уже завершённые варианты, сохраняя их исходные run-каталоги.
   При временной недоступности VM повторить проверку в следующий интервал.
   При ненулевом exit code сохранить лог и готовые варианты, сообщить о сбое;
   при истечении срока сообщить последний подтверждённый статус. Ни в одном из
   этих случаев не перезапускать обучение и не пересоздавать VM автоматически.
4. По точному финальному маркеру скачать оставшиеся артефакты и проверить их
   локально (§4). Успех сообщать только после скачивания и проверки. Затем
   сохранить сводный отчёт и остановить watcher (для cron — снять только его задачу).

Готовые watcher-скрипты запускаются **локально в фоне**, не по SSH:

```bash
uv run bash research/chicago/configs/watch_stage_d_aggregate.sh \
  ubuntu@<ip> stage_d_aggregate_h100_<UTC>.log <full-input-GRU-run-dir>
uv run bash research/chicago/configs/watch_stage_d_h3_spatial.sh \
  ubuntu@<ip> stage_d_h3_spatial_<UTC>.log
```

Маркеры этих очередей: `STAGE_D_AGGREGATE_DONE` и `H3_SPATIAL_DONE` соответственно.

### 4. Проверка и пулл результатов

```bash
# метрики прямо на VM:
ssh ... 'python3 -c "import json; print(json.load(open(<run>/metrics.json))['full/all']['ensemble'])"'
# пулл — ВАЖНО: rsync с несколькими источниками кладёт их по basename в один каталог
# (один раз отчёты и результаты слились в data/chicago/<name>) — синкронизируй по одному:
for pair in "reports/geo_h3:reports" "results/geo_h3:results" ...; do
  rsync -av -e "ssh -i $HOME/.ssh/nebius" "ubuntu@<ip>:project/data/chicago/${pair%%:*}" \
      "data/chicago/${pair##*:}/"
done
# после пулла — тесты локально и отчёты:
uv run python -m unittest discover -s tests
```

Дальше: собрать сводку (val/test PAI@5%, MAE, парные интервалы на совпадающих днях
и целях). Районные прогоны сверяются с районными GRU (2.447) и EWM-30 (2.076),
H3 — с H3-контролями и pinned geo-слоем; районный и H3 PAI напрямую не сравниваются.
Отчёт сохранить отдельно в `data/chicago/reports/chicago_research/` или
`data/chicago/reports/geo_h3_spatial/` по треку, обновить статус в
`docs/chicago_graph_research.md` и README.md. Формулировки выводов — только по
предобъявленным абляциям; «механизм не установлен», если контроли не разделяют гипотезы
(пример Stage C v1: голова +0.205 PAI, но территориальный выбор статичен все 365 дней).

### 5. VM-очередь (Lima → Chicago-граф → geo)

Историческая очередь, сейчас [`research/chicago/configs/legacy_vm_queue.sh`](research/chicago/configs/legacy_vm_queue.sh), ждёт `lima_all.sh` → доделывает Lima
v1/v2/v3 (idempotent по маркерам) → Chicago-граф (`uv run -m research.chicago.graph --stage all --with-od`)
→ geo-слой (`uv run -m research.chicago.geo --stage all`, секция `<!-- GEO SECTION -->` в финальном
репорте `reports/hetero_graph/report.md`). Логи: `~/project/lima_all.log`,
`chicago_queue.log`, `chicago_graph.log`. Результаты Lima тянутся отдельной сессией
(`uv run -m ops.setup_cloud --pull`, записи в `cloud_setup.log`).

## Известные грабли (проверено на практике)

- Inline-JSON/кавычки через ssh — ломаются; только скрипты-файлы.
- `rsync` нескольких источников в один dest — basename-коллизии; по одному источнику.
- `torch.set_num_threads(2)` + забытый `.to(device)` = GPU простаивает, часы на CPU.
- Val/test predict одним батчем для attention-моделей — десятки ГБ; чанкинг обязателен.
- Preemption VM: перед перезапуском цепочки восстановить маркеры из локальных пуллов
  (`make deploy-data` по нужным поддеревьям), иначе всё пересчитается с нуля.
- Window-семантика: окно строго `[t-L, t)`, warmup = L дней, нормализация и справочники
  только по train; тесты Gate A–C это проверяют — не обходить их.

## Разбор случая: GPU-модель считалась на CPU (2026-11-17, chi_stshn)

Симптомы и ход разбора — полезный шаблон для будущих инцидентов:

1. **Симптом**: прогоны на VM «висят» десятки минут, `nvidia-smi` показывает 0% (позже
   518 MiB занято), процесс жив с ~190% CPU. Локально модель на CPU так же медленна —
   вывод: расчёт реально идёт на CPU, GPU простаивает.
2. **Первичная гипотеза была неверной**: «GPU-тензоры не переносятся на device» —
   починили `.to(device)` для графов, но прогоны продолжали падать. Ошибка диагностики:
   grep-паттерн `"cuda if torch"` не совпал с реальной строкой `"cuda" if torch.cuda...`
   из-за кавычки — файл на VM был актуален, а выглядел «неисправленным». Урок: сверять
   не grep-паттернами, а `md5 -q <file>` локально против `ssh ... md5sum` — совпадение
   хэшей однозначно.
3. **Разделение фаз по артефактам**: `checkpoints/last_seed0.pt` обновляется каждую
   эпоху — если чекпоинт свежий, обучение живо; полный traceback из лога показывает
   точный call-path (`_train_one` → training-фаза vs `train_run → predict_days` →
   predict-фаза). В данном случае обучение проходило, а крашился именно predict:
   `predict_days` строил входы `torch.from_numpy(...)` на CPU при модели на CUDA.
   Фикс: `device = next(model.parameters()).device` и `.to(device)` на все входы
   (общий `models/common.py` + чанкинг в stshn).
4. **Проверка фикса end-to-end**: юнит-тесты локально → `scp` только изменённых файлов
   (быстрее полного `make deploy-code`) → полная зачистка (`pkill -9 -f` по всем
   паттернам цепочки + `rm -rf` run-каталогов и лога — иначе старые зомби-процессы
   держат GPU-память и пишут в удалённые inode) → повторный запуск → контроль
   `nvidia-smi` (100% / ~78 ГБ = обучается) и маркера `STSHN_DONE` в логе.
5. **Зомби-процессы**: `pkill -f` по имени скрипта может не убить отдельные дочерние
   `uv run`/python — всегда проверять `pgrep -af` после kill и добивать по pid;
   держатель GPU-памяти при 0% util виден в `nvidia-smi` по pid.
