"""Render article figures from archived Lima artifacts; no training or inference."""
from hashlib import sha256
import json
from pathlib import Path

import h3
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
import numpy as np
from PIL import Image
import polars as pl
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import torch

from crime_h3.common import cfg, day_splits
from crime_h3.evaluate import paired_pai_diff

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT/'data/lima/h3/res8'
S = DATA/'stshn'
CODE = ROOT/'crime_h3'
REPORT = S/'report_stshn.md'
AUDIT = ROOT/'results/stshn_v2/evaluation_audit.json'
LOG = DATA/'tb/stshn_a0_paper_0/events.out.tfevents.1794864796.computeinstance-e00x9y080bh6sfj6qc.6569.0'
CKPT = S/'stshn_a0_paper_0.pt'
OUT = HERE/'figures'
BLUE, TEAL, INK, MUTED = '#245aa5', '#007d75', '#172d4a', '#52647b'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.labelcolor': INK,
                     'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'path',
                     'svg.hashsalt': 'lima-article-02'})


def main():
    OUT.mkdir(exist_ok=True)
    manifest = []
    text = REPORT.read_text()
    audit = json.loads(AUDIT.read_text())

    def save(n, fig, sources, caption, alt, *, split, models=(), filters=None, aggregation='', method=None, warnings=()):
        fig_id = f'N{n:02d}'
        files = []
        if fig is not None:
            for ext in ('svg', 'png', 'webp'):
                p = OUT/f'fig_{fig_id}.{ext}'
                if ext == 'webp':
                    with Image.open(p.with_suffix('.png')) as im:
                        im.save(p, lossless=True)
                else:
                    fig.savefig(p, dpi=200, bbox_inches='tight', pad_inches=.18,
                                metadata={'Date': None} if ext == 'svg' else None)
                files.append(str(p.relative_to(HERE)))
            plt.close(fig)
        paths = [str(p.relative_to(ROOT)) for p in sources]
        manifest.append(dict(figure_id=fig_id, status='READY' if fig is not None else 'BLOCKED',
                             source_paths=paths, source_hashes={k: sha256((ROOT/k).read_bytes()).hexdigest() for k in paths},
                             model_ids=list(models), split=split, filters=filters or {}, aggregation=aggregation,
                             uncertainty_method=method, output_files=files, warnings=list(warnings), caption_ru=caption, alt_text_ru=alt))

    def diagram(title, rows):
        fig, ax = plt.subplots(figsize=(9, .5 + .73*len(rows)))
        ax.axis('off')
        ax.set_title(title, loc='left', fontweight='bold', pad=10)
        for i, (label, description) in enumerate(rows):
            y = 1 - (i+.5)/len(rows)
            ax.text(.02,y,label,va='center',color=TEAL,weight='bold',transform=ax.transAxes)
            ax.text(.32,y,description,va='center',transform=ax.transAxes)
            if i+1 < len(rows):
                ax.axhline(y-.5/len(rows),color='#dbe6ef',lw=.8)
        return fig

    def dots(title, labels, values, limits=None, reference=None):
        fig, ax = plt.subplots(figsize=(7.4, 1.05+.39*len(labels)))
        ax.set_title(title,loc='left',weight='bold')
        ax.scatter(values, range(len(labels)), s=46, color=[TEAL]+[BLUE]*(len(labels)-1),zorder=3)
        ax.set_yticks(range(len(labels)),labels)
        ax.invert_yaxis()
        if limits:
            ax.set_xlim(*limits)
        if reference is not None:
            ax.axvline(reference,color=TEAL,ls='--',alpha=.65)
        for v,i in zip(values,range(len(labels))):
            ax.annotate(f'{v:.3f}'.replace('.',','),(v,i), xytext=(8,0),textcoords='offset points',va='center')
        ax.set_xlabel('PAI@5%')
        ax.grid(axis='x',alpha=.22)
        return fig

    def row(table, key):
        return next([x.strip() for x in line.split('|')[1:-1]] for line in table.splitlines()
                    if line.startswith('|') and line.split('|')[1].strip()==key)

    full = {'days': [265,301], 'cells': 2120, 'head': 'any'}
    models = ['ewm_30', 'a0_paper', 'a1_offset', 'a5_all_poi']
    vals = [float(row(text, k if k != 'ewm_30' else 'ewm_30 (baseline)')[2].split('±')[0]) for k in models]
    save(1,dots('Общий тест · 2 120 ячеек',['EWM-30','a0_paper (sketch)','a1_offset','a5_all_poi'],vals,(8.04,8.31)),
         [REPORT],'Точечные оценки PAI@5% на общем тесте.',
         'EWM-30 — 8,248; sketch — 8,170; A1 — 8,130; A5 — 8,080.',split='legacy_test',models=models,
         filters=full,aggregation='Отдельная изотоника по сидам, затем среднее PAI; EWM — одна карта.',
         warnings=['Исторические табличные значения, не пересчёт из текущих массивов.'])

    specs = {
        2: ('Как устроен пример', [('Панель','302 дня × 2 120 ячеек × 5 каналов'),('Вход [D−28, D)','28 × 2 120 × 5 нормализованных счётчиков'),('Цель D','2 120 × 6: пять категорий и отдельный any'),('Оценка D','Сырые счётчики событий для PAI, не бинарные метки')],
            [S/'report_tensor.json',CODE/'stshn/dataset.py'],'Вход и цели разделены по времени.','Окно до D поступает на вход, значения D используются только для цели и оценки.'),
        3: ('Прямой проход ST-SHN sketch', [('1. Эмбеддинг','[B,T,R,C] → [B,T,R,C,16]'),('2. Пространство','Два TypeRouting по H3 + сумма исходного и выходов'),('3. Гиперграф','Остаточный проход R → 128 → R; ось категорий не смешивается'),('4. Время','Семь шагов сообщения t−1 → t с прибавлением'),('5. Две головы','Сумма по T → [B,R,C,16] → [B,R,6] (категории + any)')],
            [CODE/'stshn/model.py',CODE/'config.yaml'],'Реальный порядок операций в sketch.','Гиперграф стоит после пространственного стека и до временного.'),
        5: ('Оригинал, sketch и порт', [('Гиперграф','Внутри слоёв / после стека / внутри слоёв'),('Веса Ψ','Signed / abs + нормировка / signed'),('Время','Замена + mean / прибавление + sum / замена + mean'),('Loss','Sampled negatives / weighted BCE / sampled negatives'),('Окно','30 / 28 / конфиг Lima'),('Итог в Лиме','Не сравнивался / 8,170 / сопоставимый score не подтверждён')],
            [REPORT,CODE/'stshn/model.py',CODE/'stshn/train.py',CODE/'config.yaml'],'Сопоставление оригинала, sketch и порта, в этом порядке.','Порт переносит операции, но использует локальный loader и не имеет подтверждённого итогового test score.'),
        12: ('Что позволяют заключить вмешательства', [('Порядок дней','Shuffle: Δ +0,005 → убедительного падения нет'),('Обычные рёбра','Loops only: Δ +0,066 → роль не установлена этим тестом'),('Гиперграф','Ψ = 0: Δ −0,028 → не аргумент за удаление при обучении'),('Окно ячейки','Чужая история: Δ +0,515 → прогноз чувствителен к подмене'),('Локальный prior','Чужой offset: Δ +4,736 → важна корректная привязка')],
             [REPORT,CODE/'stshn/ablate.py'],'Матрица свидетельств; знак clean − после вмешательства.','Наибольшие падения PAI при подмене offset и окна; три близкие к контролю оценки не доказывают эквивалентность.'),
    }
    for n,(title,rows,files,cap,alt) in specs.items():
        save(n,diagram(title,rows),files,cap,alt,split='legacy_test' if n in (5,12) else 'protocol',
             models=['a0_paper','a0_authors'] if n==5 else (['a0_paper'] if n==3 else []),
             filters=full if n in (5,12) else {},aggregation='Схема по исходникам и историческому отчёту.',
             warnings=['Идентификатор диагностического checkpoint не подтверждён.'] if n==12 else [])

    fig, ax = plt.subplots(figsize=(8,3.1)); ax.axis('off'); ax.set_xlim(0,12); ax.set_ylim(0,5)
    ax.set_title('Два способа передавать сообщения · схема',loc='left',weight='bold')
    for j,(x,y) in enumerate([(1.1,2.5),(2.3,3.5),(3.5,2.5)]):
        if j<2:
            ax.plot([x,x+1.2],[y,3.5 if j==0 else 2.5],color=MUTED)
        ax.scatter(x,y,marker='h',s=390,color=BLUE,zorder=3)
    for x in (6.6,8.8,11):
        ax.annotate('', (x,3.5),(8.8,1.8),arrowprops={'arrowstyle':'<->','color':MUTED})
        ax.scatter(x,3.5,marker='h',s=390,color=BLUE,zorder=3)
    ax.scatter(8.8,1.8,marker='D',s=410,color=TEAL,zorder=3)
    ax.text(2.3,.75,'Рёбра между соседями H3',ha='center')
    ax.text(8.8,.75,'Ячейки ↔ одно гиперребро',ha='center')
    save(4,fig,[CODE/'stshn/model.py'],'Концептуальная схема, не карта Лимы.','Слева попарные рёбра; справа одно гиперребро связывает три ячейки.',
         split='protocol',models=['a0_paper'],aggregation='Схема операций norm_edges и hyper.',warnings=['Не выученная топология.'])

    days = pl.read_parquet(S/'days.parquet')['date']
    splits = day_splits()
    assert splits=={'train':(30,212),'val':(219,258),'test':(265,302)}
    fig,ax = plt.subplots(figsize=(9,2.65))
    ax.set_title('Хронология целевых дней · 2026',loc='left',weight='bold')
    for (label,(a,b)),color in zip(splits.items(),[BLUE,'#527ba8',TEAL]):
        ax.barh(1,b-a,left=a,color=color,height=.30)
        ax.text((a+b)/2,1.27,label,ha='center',weight='bold')
        ax.text((a+b)/2,.69,f'{days[a]:%d.%m}–{days[b-1]:%d.%m}',ha='center',fontsize=9)
    ax.barh(.29,28,left=237,height=.10,color='#527ba8')
    ax.scatter([265],[.29],marker='D',color=TEAL,s=25)
    ax.annotate('Окно первого прогноза: [237, 265)',(237,.29),xytext=(-7,0),textcoords='offset points',ha='right',va='center')
    ax.set(xlim=(0,302),ylim=(0,1.62),yticks=[],xlabel='Индекс дня; между целевыми сплитами — по 7 дней')
    ax.spines['left'].set_visible(False)
    save(6,fig,[S/'days.parquet',CODE/'common.py',CODE/'config.yaml'],'Два семидневных gap для целей, не для входной истории.',
         'Train 31.01–31.07, validation 08.08–15.09, test 23.09–29.10; первое тестовое окно заканчивается до цели.',
         split='train_val_test',models=['a0_paper'],aggregation='day_splits + отображение индексов в date.')

    log = EventAccumulator(str(LOG),size_guidance={'scalars':0}).Reload()
    loss,pai = [log.Scalars(k) for k in ('loss/train','val/pai5')]
    assert [x.step for x in loss]==[x.step for x in pai]==list(range(24))
    best = max(pai,key=lambda v:v.value)
    ck = torch.load(CKPT,map_location='cpu',weights_only=True)
    assert abs(best.value-ck['best_val_pai5'])<1e-6 and best.step==17
    fig,axs = plt.subplots(1,2,figsize=(9,3.1),layout='constrained')
    for ax,series,label in zip(axs,[loss,pai],['Train · weighted BCE','Validation · raw PAI@5%']):
        ax.plot([v.step+1 for v in series],[v.value for v in series],marker='.',color=BLUE)
        ax.axvline(best.step+1,ls='--',color=TEAL)
        ax.set(title=label,xlabel='Эпоха'); ax.grid(alpha=.20)
    fig.suptitle('Сохранённый лог a0_paper · seed 0',weight='bold')
    save(7,fig,[LOG,CKPT,CODE/'stshn/train.py'],'24 эпохи из одного лога; пунктир — лучшая validation-эпоха.',
         'Train loss и validation PAI для seed 0; лучший PAI на 18-й эпохе.',split='train_val',models=['a0_paper'],
         filters={'seed':0,'epoch_count':24},aggregation='loss/train и val/pai5 напрямую из TensorBoard; max сверён с checkpoint.',
         warnings=['Не смешивать с другим логом под тем же variant/seed.'])

    preds = [S/f'pred_test_a0_paper_{i}.npy' for i in range(3)]
    ewm = S/'pred_test_ewm_30.npy'; tensor = S/'X_counts.npy'
    y = np.load(tensor)[265:302].sum(-1).astype(np.float32)
    a = np.mean([np.load(p)[:,:,-1] for p in preds],axis=0)
    d = paired_pai_diff(a,np.load(ewm),y)
    save(8,None,[REPORT,AUDIT,*preds,ewm,tensor,CODE/'evaluate.py'],
         'Посуточное историческое парное сравнение: не опубликовано.',
         'Нет графика: текущие массивы не воспроизводят историческое сравнение.',split='legacy_test',models=models[:2],
         filters=full,aggregation='Сравнение среднего raw score трёх сидов и сохранённого EWM.',
         method='10 000 парных повторов по дням.',warnings=[f'Текущие файлы дают {d}; исторический аудит: {audit["a0_vs_ewm30_paired"]}.'])

    ablations = ['clean','shuffle_time','loops_only','psi_zero','zero_input','other_cell_window','offset_swap']
    vals = [float(row(text,k)[2]) for k in ablations]
    fig = dots('Абляции при инференсе · один checkpoint',ablations,vals,(3.05,8.85),vals[0])
    ax = fig.axes[0]
    for i,(v,k) in enumerate(zip(vals[1:],ablations[1:]),1):
        ax.plot([v,vals[0]],[i,i],color='#a3b4c9',zorder=1)
        ax.annotate(f'Δ {row(text,k)[3].split()[0]}'.replace('.',','),(0.40,i),xycoords=ax.get_yaxis_transform(),va='center')
    save(9,fig,[REPORT,CODE/'stshn/ablate.py'],'Абсолютный PAI и Δ = clean − после вмешательства; веса не переобучались.',
         'Clean: 8,189; порядок: 8,184; самосвязи: 8,124; Ψ = 0: 8,217; обнуление: 7,988; чужое окно: 7,674; чужой offset: 3,453.',
         split='legacy_test_diagnostic',filters=full,aggregation='Исторические абсолютные PAI и парные Δ по одному чекпоинту.',
         warnings=['Точные variant и seed исторического checkpoint не подтверждены.'])
    save(10,None,[REPORT,CODE/'stshn/ablate.py'],'Ранговая стабильность: не опубликована.',
         'Нет графика: исторические оценки PAI не определяют пересечение ранговых списков.',split='legacy_test_diagnostic',
         filters=full,aggregation='Потребовались бы парные прогнозы по дням и ячейкам.',warnings=['Нет подтверждённых per-cell прогнозов после вмешательств.'])

    cells = pl.read_parquet(DATA/'cells.parquet')
    parents = cells['parent'].unique().sort().to_numpy()
    selected = np.random.default_rng(cfg()['seed']).choice(parents,round(cfg()['stshn_holdout_frac']*len(parents)),replace=False)
    hidden = np.isin(cells['parent'].to_numpy(),selected)
    metrics = json.loads((S/'metrics_baselines_day.json').read_text())['spatial_holdout']
    assert hidden.sum()==metrics['hidden_cells']==511
    hmodels = ['a1_offset_holdout','a2_poi_node_holdout','a5_all_poi_holdout','gbm_static_hidden_cells']
    vals = [np.mean([float(row(text,f'{m} seed {s}')[1]) for s in range(3)]) for m in hmodels[:3]]
    vals.append(float(row(text,hmodels[-1])[1]))
    fig,(ax,bx) = plt.subplots(1,2,figsize=(9.2,4.25),layout='constrained')
    polys = [[(lon,lat) for lat,lon in h3.cell_to_boundary(c)] for c in cells['cell']]
    ax.add_collection(PolyCollection(polys,facecolors=np.where(hidden,TEAL,'#c4d2e1'),edgecolors='none'))
    ax.autoscale(); ax.set_aspect('equal'); ax.axis('off'); ax.set_title('Маска H3 · скрытые ячейки выделены',fontsize=10)
    bx.barh(range(4),vals,color=[BLUE,TEAL,TEAL,MUTED]); bx.set_xlim(0,8.6)
    bx.set_yticks(range(4),['A1','A2','A5','Static GBM']); bx.invert_yaxis(); bx.set_xlabel('PAI@5% только на 511 ячейках')
    for i,v in enumerate(vals): bx.text(v+.1,i,f'{v:.2f}'.replace('.',','),va='center')
    fig.suptitle('Диагностика скрытой локальной истории',weight='bold')
    save(11,fig,[REPORT,DATA/'cells.parquet',S/'metrics_baselines_day.json',CODE/'stshn/dataset.py',CODE/'config.yaml'],
         'Маска без точек событий и оценки на скрытой части, не общий тест.',
         'Выделены 511 ячеек; A1 — 4,05, A2 — 7,11, A5 — 7,26, Static GBM — 6,91.',split='legacy_hidden',models=hmodels,
         filters={'days':[265,301],'cells':511,'parent_resolution':6,'seed_mask':int(cfg()['seed'])},aggregation='Среднее трёх seed PAI из отчёта; GBM — одна оценка.')

    paired = audit['a0_vs_ewm30_paired']
    save(13,diagram('Два порядка вычислений · исторический аудит',[
        ('Таблица','Калибровка → top‑5% каждого сида → среднее PAI'),('Табличная Δ','8,170 − 8,248 = −0,078 (из округлённых значений)'),
        ('Парное сравнение','Средний raw score → одно top‑5% против EWM‑30'),
        ('Парная Δ',f'{paired["diff"]:.4f} [{paired["lo"]:.4f}; +{paired["hi"]:.4f}]'.replace('-', '−').replace('.',',')),
        ('Ограничение','Текущие прогнозы не дают ту же историческую точку')]),
        [REPORT,AUDIT,CODE/'evaluate.py',CODE/'stshn/v2/audit.py'],
        'Две оценки отвечают на разные вопросы; интервал относится только к парной.',
        'Табличные минус 0,078 и парные минус 0,0234 получаются в разном порядке вычислений.',split='legacy_test',models=models[:2],
        filters=full,aggregation='Сводка сохранённого аудита, не восстановление посуточных данных.',
        method='Парный bootstrap по отдельным дням, 10 000 повторов.',warnings=['Текущий архив не воспроизводит историческое значение; см. N08.'])

    manifest.sort(key=lambda d:d['figure_id'])
    (OUT/'figure_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    for filename,field,title in [('captions_ru.md','caption_ru','Подписи к фигурам'),('alt_text_ru.md','alt_text_ru','Альтернативный текст')]:
        lines = [f'# {title}','']+[f'- **{d["figure_id"]} · {d["status"]}:** {d[field]}' for d in manifest]
        (HERE/filename).write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
