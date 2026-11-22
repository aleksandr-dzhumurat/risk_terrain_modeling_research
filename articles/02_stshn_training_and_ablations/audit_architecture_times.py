"""Collect saved run timers; these are process wall times, not billed H100 hours."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[2]
    rows = []
    for base, track in [('results/stshn_v2/experiments', 'Lima v2'), ('results/phase2/runs', 'Lima Phase 2')]:
        for path in sorted((root / base).rglob('metrics.json')):
            metrics = json.loads(path.read_text())
            manifest_path = path.parent / 'run_manifest.json'
            manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            if manifest.get('alias_of') or manifest.get('legacy_reuse') or manifest.get('smoke'):
                continue
            if 'wall_seconds' in metrics:
                rows.append(dict(track=track, family=path.relative_to(root / base).parts[0],
                                 seconds=float(metrics['wall_seconds']), source=str(path.relative_to(root)),
                                 device='not recorded in metric'))
    for path in sorted((root / 'data/chicago/results').rglob('training.json')):
        metrics = json.loads(path.read_text())
        if 'seconds' not in metrics:
            continue
        rel = path.relative_to(root / 'data/chicago/results')
        rows.append(dict(track='Chicago H3', family=rel.parts[0], seconds=float(metrics['seconds']),
                         source=str(path.relative_to(root)),
                         device='cuda' if metrics.get('peak_cuda_bytes', 0) > 0 else 'not confirmed'))
    # Repeated downloads of the same completion line count once per remote run path.
    completions = {}
    for path in sorted((root / 'remote_logs').rglob('*.log')):
        for match in re.finditer(r'run complete: (/home/ubuntu/\S+/chicago_research/([^/]+)/(\d{8}T\d{12}Z)) \((\d+(?:\.\d+)?)s\)', path.read_text(errors='replace')):
            completions[match[1]] = dict(track='Chicago areas', family=match[2], seconds=float(match[4]),
                                        source=str(path.relative_to(root)) + ' :: ' + match[1], device='remote VM; utilization not measured')
    rows.extend(completions.values())
    dest = Path(__file__).parent
    with (dest / 'architecture_times.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=['track', 'family', 'seconds', 'source', 'device'])
        writer.writeheader()
        writer.writerows(rows)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['track'], row['family']].append(row['seconds'])
    lines = ['# Таймеры остальных архитектур', '',
             'Суммируются сохранённые длительности процессов/обучения. Это не оплаченные',
             'H100-часы: таймеры различаются охватом, могут перекрываться при параллельных',
             'запусках, а часть метрик не фиксирует устройство. Подтверждение CUDA для H3',
             'основано на ненулевом `peak_cuda_bytes`. Aliases/reuse/smoke Lima исключены.', '',
             '| Трек | Семейство / серия | Таймеров | Секунды | Часы |',
             '|---|---|---:|---:|---:|']
    totals = defaultdict(float)
    for (track, family), values in sorted(grouped.items()):
        total = sum(values)
        totals[track] += total
        lines.append(f'| {track} | {family} | {len(values)} | {total:.1f} | {total / 3600:.3f} |')
    lines += ['', '## Итоги по источникам таймеров', '']
    for track, total in sorted(totals.items()):
        lines.append(f'- {track}: {total / 3600:.3f} часа суммарного wall time.')
    lines += ['', 'Построчные источники и подтверждение устройства: [CSV](architecture_times.csv).',
              'Не складывать эти значения с оплаченным uptime или с другими копиями тех же запусков.',
              'Изменение состава локального архива меняет покрытие аудита.', '',
              'Воспроизведение: `uv run python articles/02_stshn_training_and_ablations/audit_architecture_times.py`.', '']
    (dest / 'architecture_times.md').write_text('\n'.join(lines))
    print(json.dumps(dict(totals), ensure_ascii=False))


if __name__ == '__main__':
    main()
