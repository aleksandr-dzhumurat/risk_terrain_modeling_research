"""Render the article's simple Mermaid DAGs as publication images for Habr."""
from pathlib import Path
import json
import re
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

def render(code, dest):
    nodes, edges = ({}, [])
    node_pattern = '([A-Za-z][A-Za-z0-9_]*)\\[(?:"([^"]*)"|([^\\]]*))\\]'
    for line in code.splitlines():
        for m in re.finditer(node_pattern, line):
            nodes[m[1]] = m[2] if m[2] is not None else m[3]
        line = re.sub(node_pattern, lambda m: m[1], line).strip()
        if '-->' not in line and '-.->' not in line:
            continue
        parts = re.split('\\s*(-->|-\\.->)(?:\\s*\\|"?([^|]*?)"?\\|)?\\s*', line)
        current = parts[0].strip()
        for i in range(1, len(parts), 3):
            arrow, label, target = parts[i:i + 3]
            target = target.strip()
            edges.append((current, target, arrow == '-.->', (label or '').strip('"')))
            nodes.setdefault(current, current)
            nodes.setdefault(target, target)
            current = target
    graph = nx.DiGraph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(((a, b) for a, b, _, _ in edges))
    generations = list(nx.topological_generations(graph))
    cols = max(map(len, generations))
    width = max(7.5, cols * 3.7 + 2)
    height = len(generations) * 1.8 + 1.5
    fig, ax = plt.subplots(figsize=(width, height), facecolor='#fbf7ef')
    ax.set(xlim=(-width / 2, width / 2), ylim=(-len(generations) * 1.8 - 0.4, 1))
    ax.axis('off')
    pos = {}
    boxheight = {}
    labels = {}
    depth = {}
    for level, generation in enumerate(generations):
        for j, node in enumerate(generation):
            labels[node] = '\n'.join(textwrap.wrap(nodes[node], 24, break_long_words=False))
            boxheight[node] = max(0.72, 0.23 * (labels[node].count('\n') + 1) + 0.25)
            pos[node] = ((j - (len(generation) - 1) / 2) * 3.7, -level * 1.8)
            depth[node] = level
    from matplotlib.path import Path as MPath
    for edgeindex, (a, b, dashed, label) in enumerate(edges):
        x, y = pos[a]
        xx, yy = pos[b]
        start = (x, y - boxheight[a] / 2 - 0.04)
        end = (xx, yy + boxheight[b] / 2 + 0.04)
        kw = {}
        if depth[b] - depth[a] > 1:
            outer = width / 2 - 0.35 - edgeindex % 3 * 0.15
            path = MPath([start, (outer, start[1] - 0.5), (outer, end[1] + 0.5), end], [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4])
            kw['path'] = path
        else:
            kw.update(posA=start, posB=end, connectionstyle='arc3,rad=0')
        ax.add_patch(FancyArrowPatch(**kw, arrowstyle='-|>', mutation_scale=13, lw=1.4, color='#678583', linestyle='--' if dashed else '-', zorder=1))
        if label:
            ax.text((x + xx) / 2 + 0.15, (y + yy) / 2, '\n'.join(textwrap.wrap(label, 20)), fontsize=9, ha='left', color='#526967', bbox=dict(facecolor='#fbf7ef', edgecolor='none', pad=2))
    for node, (x, y) in pos.items():
        h = boxheight[node]
        ax.add_patch(FancyBboxPatch((x - 1.4, y - h / 2), 2.8, h, boxstyle='round,pad=0.06,rounding_size=.09', facecolor='#e6f0e9', edgecolor='#287f79', lw=1.5, zorder=3))
        ax.text(x, y, labels[node], ha='center', va='center', fontsize=10, color='#253d42', zorder=4)
    fig.text(0.04, 0.025, 'Solid arrow: data / states\nDashed arrow: training relationship', fontsize=9, color='#73878a')
    fig.savefig(dest, dpi=130, bbox_inches='tight', facecolor='#fbf7ef')
    plt.close(fig)
    return (len(nodes), len(edges))

def main():
    folder = Path(__file__).parent
    out = folder / 'habr_export'
    out.mkdir(exist_ok=True)
    stage = Path('/private/tmp/habr-article-english-diagrams')
    stage.mkdir(exist_ok=True)
    text = (folder / 'article_draft.md').read_text()
    counts = []

    def diagram(m):
        name = f'architecture_{len(counts) + 1:02d}_v2.png'
        n, e = render(m[1], out / name)
        import shutil
        shutil.copy2(out / name, stage / name)
        counts.append(dict(file=name, nodes=n, edges=e, source=m[1]))
        return f'![Architecture diagram: block flow]({name})'
    text = re.sub('```mermaid\\n(.*?)\\n```', diagram, text, flags=re.S)
    text = re.sub('(?<!!)\\[([^\\]\\n]+)\\]\\((?!https?://|#)([^)\\n]+)\\)', '\\1', text)
    text = re.sub('(\\!\\[[^\\]]*\\]\\(figures/[^)]+)\\.svg\\)', '\\1.png)', text)
    (out / 'article_habr.md').write_text(text)
    (out / 'diagram_manifest.json').write_text(json.dumps(counts, ensure_ascii=False, indent=2) + '\n')
    print('Rendered', len(counts), 'DAGs; publication Markdown prepared')
if __name__ == '__main__':
    main()
