"""Audit recorded CUDA epoch timers without inferring billed VM uptime."""
from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[2]
    source = root / 'remote_logs/crime_h3.run.log'
    devices = {}
    records = []
    seen = set()
    for line in source.read_text().splitlines():
        header = re.search(r'stshn (\S+) seed (\d+):.*device (\w+)', line)
        if header:
            devices[header[1], int(header[2])] = header[3]
        epoch = re.search(r'stshn (\S+) seed (\d+): epoch (\d+).*\((\d+)s\)', line)
        if epoch and line not in seen:
            seen.add(line)
            variant, seed, number, seconds = epoch.groups()
            if devices.get((variant, int(seed))) != 'cuda':
                raise ValueError(f'Epoch without a confirmed CUDA header: {line}')
            records.append(dict(variant=variant, seed=int(seed), epoch=int(number), seconds=int(seconds)))
    if not records:
        raise ValueError('No CUDA epochs found')
    grouped = defaultdict(lambda: dict(epochs=0, seconds=0))
    for record in records:
        group = grouped[record['variant']]
        group['epochs'] += 1
        group['seconds'] += record['seconds']
    seconds = sum(r['seconds'] for r in records)
    result = dict(
        scope='Partial wall-clock epoch timers from one archived CUDA log; not total GPU-hours or billed uptime',
        source=str(source.relative_to(root)),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        epochs=len(records), seconds=seconds, hours=seconds / 3600,
        excluded='Other logs/runs, setup, data transfer, inference outside epoch timers, idle time and missing/failed work',
        accounting='No addition of duplicate snapshots, alias metrics or unverified VM lifetime spans',
        by_variant=dict(sorted(grouped.items())),
    )
    dest = Path(__file__).parent
    (dest / 'infrastructure_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    lines = ['# Частичный аудит вычислительного времени', '',
             'Это сумма записанных wall-clock таймеров CUDA-эпох одного архивного лога,',
             '**не** общие GPU-часы, загрузка GPU или оплаченный срок аренды VM.', '',
             f'Источник: `{result["source"]}`.',
             f'SHA-256: `{result["source_sha256"]}`.', '',
             '| Вариант | Записанные эпохи | Секунды | Часы |',
             '|---|---:|---:|---:|']
    for variant, group in sorted(grouped.items()):
        lines.append(f'| {variant} | {group["epochs"]} | {group["seconds"]} | {group["seconds"] / 3600:.3f} |')
    lines += [f'| **Всего** | **{len(records)}** | **{seconds}** | **{seconds / 3600:.3f}** |', '',
              'Каждой эпохе предшествует подтверждение `device cuda` для её variant/seed.',
              'Совпадающие строки исключаются. Таймеры в логе округлены до целых секунд;',
              'они не заменяют измерение GPU utilization. Даты в этом логе неполны, поэтому',
              'его диапазон не суммируется с диапазонами других логов как оплаченный uptime.', '',
              'Не включены остальные Lima/Chicago-прогоны, подготовка среды, передача данных,',
              'отдельные стадии оценки, простой, вытеснения и работа, отсутствующая в архиве.',
              'Для полного H100-бюджета нужны cloud usage/billing и журнал состояний экземпляров.', '',
              'Воспроизведение из корня:', '',
              '```bash',
              'uv run python articles/02_stshn_training_and_ablations/audit_infrastructure.py',
              '```', '']
    (dest / 'infrastructure_audit.md').write_text('\n'.join(lines))
    print(f'{len(records)} CUDA epochs; {seconds} recorded seconds; {seconds / 3600:.3f} hours (partial)')


if __name__ == '__main__':
    main()
