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
ROOT = HERE.parents[2]
DATA = ROOT / 'data/lima/h3/res8'
S = DATA / 'stshn'
CODE = ROOT / 'crime_h3'
REPORT = S / 'report_stshn.md'
AUDIT = ROOT / 'results/stshn_v2/evaluation_audit.json'
LOG = DATA / 'tb/stshn_a0_paper_0/events.out.tfevents.1794864796.computeinstance-e00x9y080bh6sfj6qc.6569.0'
CKPT = S / 'stshn_a0_paper_0.pt'
OUT = HERE / 'figures'
BLUE, TEAL, INK, MUTED = ('#245aa5', '#007d75', '#172d4a', '#52647b')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK, 'axes.labelcolor': INK, 'axes.spines.top': False, 'axes.spines.right': False, 'svg.fonttype': 'path', 'svg.hashsalt': 'lima-article-02'})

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
                p = OUT / f'fig_{fig_id}.{ext}'
                if ext == 'webp':
                    with Image.open(p.with_suffix('.png')) as im:
                        im.save(p, lossless=True)
                else:
                    fig.savefig(p, dpi=200, bbox_inches='tight', pad_inches=0.18, metadata={'Date': None} if ext == 'svg' else None)
                files.append(str(p.relative_to(HERE)))
            plt.close(fig)
        paths = [str(p.relative_to(ROOT)) for p in sources]
        manifest.append(dict(figure_id=fig_id, status='READY' if fig is not None else 'BLOCKED', source_paths=paths, source_hashes={k: sha256((ROOT / k).read_bytes()).hexdigest() for k in paths}, model_ids=list(models), split=split, filters=filters or {}, aggregation=aggregation, uncertainty_method=method, output_files=files, warnings=list(warnings), caption_en=caption, alt_text_en=alt))

    def diagram(title, rows):
        fig, ax = plt.subplots(figsize=(12, 0.5 + 0.95 * len(rows)))
        ax.axis('off')
        ax.set_title(title, loc='left', fontweight='bold', pad=10)
        for i, (label, description) in enumerate(rows):
            y = 1 - (i + 0.5) / len(rows)
            ax.text(0.02, y, label, va='center', color=TEAL, weight='bold', transform=ax.transAxes)
            ax.text(0.29, y, __import__('textwrap').fill(description, 75), va='center', transform=ax.transAxes)
            if i + 1 < len(rows):
                ax.axhline(y - 0.5 / len(rows), color='#dbe6ef', lw=0.8)
        return fig

    def dots(title, labels, values, limits=None, reference=None):
        fig, ax = plt.subplots(figsize=(7.4, 1.05 + 0.39 * len(labels)))
        ax.set_title(title, loc='left', weight='bold')
        ax.scatter(values, range(len(labels)), s=46, color=[TEAL] + [BLUE] * (len(labels) - 1), zorder=3)
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        if limits:
            ax.set_xlim(*limits)
        if reference is not None:
            ax.axvline(reference, color=TEAL, ls='--', alpha=0.65)
        for v, i in zip(values, range(len(labels))):
            ax.annotate(f'{v:.3f}'.replace('.', '.'), (v, i), xytext=(8, 0), textcoords='offset points', va='center')
        ax.set_xlabel('PAI@5%')
        ax.grid(axis='x', alpha=0.22)
        return fig

    def row(table, key):
        return next(([x.strip() for x in line.split('|')[1:-1]] for line in table.splitlines() if line.startswith('|') and line.split('|')[1].strip() == key))
    full = {'days': [265, 301], 'cells': 2120, 'head': 'any'}
    models = ['ewm_30', 'a0_paper', 'a1_offset', 'a5_all_poi']
    vals = [float(row(text, k if k != 'ewm_30' else 'ewm_30 (baseline)')[2].split('±')[0]) for k in models]
    save(1, dots('Full test · 2,120 cells', ['EWM-30', 'a0_paper (sketch)', 'a1_offset', 'a5_all_poi'], vals, (8.04, 8.31)), [REPORT], 'Point estimates of PAI@5% on the full test.', 'EWM-30 — 8,248; sketch — 8,170; A1 — 8,130; A5 — 8,080.', split='legacy_test', models=models, filters=full, aggregation='Separate isotonic calibration per seed, then mean PAI; EWM uses one map.', warnings=['Historical table values, not recomputed from current arrays.'])
    specs = {2: ("An example's structure", [('Panel', '302 days × 2,120 cells × 5 channels'), ('Input [D−28, D)', '28 × 2,120 × 5 normalized counts'), ('Target D', '2,120 × 6: five categories and separate any'), ('Evaluation D', 'Raw event counts for PAI, not binary labels')], [S / 'report_tensor.json', CODE / 'stshn/dataset.py'], 'Inputs and targets are separated in time.', 'The window before D is the input; values at D are used only for targets and evaluation.'), 3: ('ST-SHN sketch forward pass', [('1. Embedding', '[B,T,R,C] → [B,T,R,C,16]'), ('2. Space', 'Two H3 TypeRouting layers + sum of input and outputs'), ('3. Hypergraph', 'Residual R → 128 → R; category axis preserved'), ('4. Time', 'Seven additive message steps t−1 → t'), ('5. Two heads', 'Sum over T → [B,R,C,16] → [B,R,6] (categories + any)')], [CODE / 'stshn/model.py', CODE / 'config.yaml'], 'Actual operation order in the sketch.', 'The hypergraph follows the spatial stack and precedes the temporal stack.'), 5: ('Original, sketch, and port', [('Hypergraph', 'Inside layers / after stack / inside layers'), ('Weights Ψ', 'Signed / abs + normalization / signed'), ('Time', 'Replace + mean / add + sum / replace + mean'), ('Loss', 'Sampled negatives / weighted BCE / sampled negatives'), ('Window', '30 / 28 / Lima configuration'), ('Lima result', 'Not compared / 8.170 / comparable score unconfirmed')], [REPORT, CODE / 'stshn/model.py', CODE / 'stshn/train.py', CODE / 'config.yaml'], 'Original, sketch, and port, in that order.', 'The port transfers operations but uses the local loader and has no confirmed final comparable test score.'), 12: ('What the interventions support', [('Day order', 'Shuffle: Δ +0.005 → no convincing drop'), ('Ordinary edges', 'Loops only: Δ +0.066 → role not established'), ('Hypergraph', 'Ψ = 0: Δ −0.028 → no case for removing it during training'), ('Cell window', 'Other history: Δ +0.515 → sensitive to substitution'), ('Local prior', 'Other offset: Δ +4.736 → correct assignment matters')], [REPORT, CODE / 'stshn/ablate.py'], 'Evidence matrix; sign is clean − perturbed.', 'The largest PAI drops follow offset and window substitution; three near-control estimates do not establish equivalence.')}
    for n, (title, rows, files, cap, alt) in specs.items():
        save(n, diagram(title, rows), files, cap, alt, split='legacy_test' if n in (5, 12) else 'protocol', models=['a0_paper', 'a0_authors'] if n == 5 else ['a0_paper'] if n == 3 else [], filters=full if n in (5, 12) else {}, aggregation='Diagram based on source code and historical report.', warnings=['Diagnostic checkpoint identity is unconfirmed.'] if n == 12 else [])
    fig, ax = plt.subplots(figsize=(8, 3.1))
    ax.axis('off')
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.set_title('Two ways to pass messages · conceptual diagram', loc='left', weight='bold')
    for j, (x, y) in enumerate([(1.1, 2.5), (2.3, 3.5), (3.5, 2.5)]):
        if j < 2:
            ax.plot([x, x + 1.2], [y, 3.5 if j == 0 else 2.5], color=MUTED)
        ax.scatter(x, y, marker='h', s=390, color=BLUE, zorder=3)
    for x in (6.6, 8.8, 11):
        ax.annotate('', (x, 3.5), (8.8, 1.8), arrowprops={'arrowstyle': '<->', 'color': MUTED})
        ax.scatter(x, 3.5, marker='h', s=390, color=BLUE, zorder=3)
    ax.scatter(8.8, 1.8, marker='D', s=410, color=TEAL, zorder=3)
    ax.text(2.3, 0.75, 'Edges between H3 neighbors', ha='center')
    ax.text(8.8, 0.75, 'Cells ↔ one hyperedge', ha='center')
    save(4, fig, [CODE / 'stshn/model.py'], 'Conceptual diagram, not a map of Lima.', 'Pairwise edges on the left; one hyperedge connects three cells on the right.', split='protocol', models=['a0_paper'], aggregation='Diagram of norm_edges and hyper operations.', warnings=['Not a learned topology.'])
    days = pl.read_parquet(S / 'days.parquet')['date']
    splits = day_splits()
    assert splits == {'train': (30, 212), 'val': (219, 258), 'test': (265, 302)}
    fig, ax = plt.subplots(figsize=(9, 2.65))
    ax.set_title('Target-day timeline · 2026', loc='left', weight='bold')
    for (label, (a, b)), color in zip(splits.items(), [BLUE, '#527ba8', TEAL]):
        ax.barh(1, b - a, left=a, color=color, height=0.3)
        ax.text((a + b) / 2, 1.27, label, ha='center', weight='bold')
        ax.text((a + b) / 2, 0.69, f'{days[a]:%d.%m}–{days[b - 1]:%d.%m}', ha='center', fontsize=9)
    ax.barh(0.29, 28, left=237, height=0.1, color='#527ba8')
    ax.scatter([265], [0.29], marker='D', color=TEAL, s=25)
    ax.annotate('First forecast window: [237, 265)', (237, 0.29), xytext=(-7, 0), textcoords='offset points', ha='right', va='center')
    ax.set(xlim=(0, 302), ylim=(0, 1.62), yticks=[], xlabel='Day index; seven-day gaps between target splits')
    ax.spines['left'].set_visible(False)
    save(6, fig, [S / 'days.parquet', CODE / 'common.py', CODE / 'config.yaml'], 'Two seven-day target gaps, not gaps in input history.', 'Train Jan 31–Jul 31, validation Aug 8–Sep 15, test Sep 23–Oct 29; the first test window ends before its target.', split='train_val_test', models=['a0_paper'], aggregation='Day splits with indices mapped to dates.')
    log = EventAccumulator(str(LOG), size_guidance={'scalars': 0}).Reload()
    loss, pai = [log.Scalars(k) for k in ('loss/train', 'val/pai5')]
    assert [x.step for x in loss] == [x.step for x in pai] == list(range(24))
    best = max(pai, key=lambda v: v.value)
    ck = torch.load(CKPT, map_location='cpu', weights_only=True)
    assert abs(best.value - ck['best_val_pai5']) < 1e-06 and best.step == 17
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.1), layout='constrained')
    for ax, series, label in zip(axs, [loss, pai], ['Train · weighted BCE', 'Validation · raw PAI@5%']):
        ax.plot([v.step + 1 for v in series], [v.value for v in series], marker='.', color=BLUE)
        ax.axvline(best.step + 1, ls='--', color=TEAL)
        ax.set(title=label, xlabel='Epoch')
        ax.grid(alpha=0.2)
    fig.suptitle('Archived a0_paper log · seed 0', weight='bold')
    save(7, fig, [LOG, CKPT, CODE / 'stshn/train.py'], '24 epochs from one log; the dashed line marks the best validation epoch.', 'Training loss and validation PAI for seed 0; best PAI at epoch 18.', split='train_val', models=['a0_paper'], filters={'seed': 0, 'epoch_count': 24}, aggregation='loss/train and val/pai5 directly from TensorBoard; maximum checked against the checkpoint.', warnings=['Do not mix with another log sharing the same variant/seed.'])
    preds = [S / f'pred_test_a0_paper_{i}.npy' for i in range(3)]
    ewm = S / 'pred_test_ewm_30.npy'
    tensor = S / 'X_counts.npy'
    y = np.load(tensor)[265:302].sum(-1).astype(np.float32)
    a = np.mean([np.load(p)[:, :, -1] for p in preds], axis=0)
    d = paired_pai_diff(a, np.load(ewm), y)
    save(8, None, [REPORT, AUDIT, *preds, ewm, tensor, CODE / 'evaluate.py'], 'Historical daily paired comparison: not published.', 'No chart: current arrays do not reproduce the historical comparison.', split='legacy_test', models=models[:2], filters=full, aggregation='Mean raw score over three seeds versus saved EWM.', method='10,000 paired repeats over individual days.', warnings=[f"Current files yield {d}; historical audit: {audit['a0_vs_ewm30_paired']}."])
    ablations = ['clean', 'shuffle_time', 'loops_only', 'psi_zero', 'zero_input', 'other_cell_window', 'offset_swap']
    vals = [float(row(text, k)[2]) for k in ablations]
    fig = dots('Inference interventions · one checkpoint', ablations, vals, (3.05, 8.85), vals[0])
    ax = fig.axes[0]
    for i, (v, k) in enumerate(zip(vals[1:], ablations[1:]), 1):
        ax.plot([v, vals[0]], [i, i], color='#a3b4c9', zorder=1)
        ax.annotate(f'Δ {row(text, k)[3].split()[0]}'.replace('.', '.'), (0.4, i), xycoords=ax.get_yaxis_transform(), va='center')
    save(9, fig, [REPORT, CODE / 'stshn/ablate.py'], 'Absolute PAI and Δ = clean − perturbed; weights were not retrained.', 'Clean: 8.189; shuffled days: 8.184; self-loops: 8.124; Ψ = 0: 8.217; zero input: 7.988; other window: 7.674; other offset: 3.453.', split='legacy_test_diagnostic', filters=full, aggregation='Historical absolute PAI and paired differences for one checkpoint.', warnings=["The historical checkpoint's exact variant and seed are unconfirmed."])
    save(10, None, [REPORT, CODE / 'stshn/ablate.py'], 'Ranking stability: not published.', 'No chart: historical PAI values do not determine ranked-list overlap.', split='legacy_test_diagnostic', filters=full, aggregation='Would require paired predictions by day and cell.', warnings=['No confirmed per-cell predictions after interventions.'])
    cells = pl.read_parquet(DATA / 'cells.parquet')
    parents = cells['parent'].unique().sort().to_numpy()
    selected = np.random.default_rng(cfg()['seed']).choice(parents, round(cfg()['stshn_holdout_frac'] * len(parents)), replace=False)
    hidden = np.isin(cells['parent'].to_numpy(), selected)
    metrics = json.loads((S / 'metrics_baselines_day.json').read_text())['spatial_holdout']
    assert hidden.sum() == metrics['hidden_cells'] == 511
    hmodels = ['a1_offset_holdout', 'a2_poi_node_holdout', 'a5_all_poi_holdout', 'gbm_static_hidden_cells']
    vals = [np.mean([float(row(text, f'{m} seed {s}')[1]) for s in range(3)]) for m in hmodels[:3]]
    vals.append(float(row(text, hmodels[-1])[1]))
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(9.2, 4.25), layout='constrained')
    polys = [[(lon, lat) for lat, lon in h3.cell_to_boundary(c)] for c in cells['cell']]
    ax.add_collection(PolyCollection(polys, facecolors=np.where(hidden, TEAL, '#c4d2e1'), edgecolors='none'))
    ax.autoscale()
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('H3 mask · hidden cells highlighted', fontsize=10)
    bx.barh(range(4), vals, color=[BLUE, TEAL, TEAL, MUTED])
    bx.set_xlim(0, 8.6)
    bx.set_yticks(range(4), ['A1', 'A2', 'A5', 'Static GBM'])
    bx.invert_yaxis()
    bx.set_xlabel('PAI@5% on the 511 cells only')
    for i, v in enumerate(vals):
        bx.text(v + 0.1, i, f'{v:.2f}'.replace('.', '.'), va='center')
    fig.suptitle('Hidden-local-history diagnostics', weight='bold')
    save(11, fig, [REPORT, DATA / 'cells.parquet', S / 'metrics_baselines_day.json', CODE / 'stshn/dataset.py', CODE / 'config.yaml'], 'Mask without event points; evaluation on hidden cells, not the full test.', '511 cells highlighted; A1: 4.05, A2: 7.11, A5: 7.26, Static GBM: 6.91.', split='legacy_hidden', models=hmodels, filters={'days': [265, 301], 'cells': 511, 'parent_resolution': 6, 'seed_mask': int(cfg()['seed'])}, aggregation='Mean PAI over three seeds from the report; GBM is one estimate.')
    paired = audit['a0_vs_ewm30_paired']
    save(13, diagram('Two calculation orders · historical audit', [('Table', 'Calibration → top 5% per seed → mean PAI'), ('Table Δ', '8.170 − 8.248 = −0.078 (rounded values)'), ('Paired comparison', 'Mean raw score → one top 5% versus EWM-30'), ('Paired Δ', f"{paired['diff']:.4f} [{paired['lo']:.4f}; +{paired['hi']:.4f}]".replace('-', '−').replace('.', '.')), ('Limitation', 'Current predictions do not reproduce the historical estimate')]), [REPORT, AUDIT, CODE / 'evaluate.py', CODE / 'stshn/v2/audit.py'], 'The estimates answer different questions; the interval applies only to the paired estimate.', 'Table difference −0.078 and paired difference −0.0234 use different calculation orders.', split='legacy_test', models=models[:2], filters=full, aggregation='Summary of the saved audit, not reconstructed daily data.', method='Paired bootstrap over individual days, 10,000 repeats.', warnings=['Current archive does not reproduce the historical value; see N08.'])
    manifest.sort(key=lambda d: d['figure_id'])
    (OUT / 'figure_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    for filename, field, title in [('captions_en.md', 'caption_en', 'Figure captions'), ('alt_text_en.md', 'alt_text_en', 'Alternative text')]:
        lines = [f'# {title}', ''] + [f"- **{d['figure_id']} · {d['status']}:** {d[field]}" for d in manifest]
        (HERE / filename).write_text('\n'.join(lines) + '\n')
if __name__ == '__main__':
    main()
