"""Draw conceptual graph illustrations; no measured or learned city topology."""
from pathlib import Path
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, RegularPolygon
DEST = Path(__file__).parent / 'figures'
BG, INK, TEAL, CORAL, MUTED = ('#fbf7ef', '#253d42', '#227f79', '#df825e', '#73878a')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'text.color': INK, 'svg.fonttype': 'none'})

def canvas():
    fig, ax = plt.subplots(figsize=(15, 7.5), facecolor=BG)
    ax.set(xlim=(0, 15), ylim=(0, 7.5), aspect='equal')
    ax.set_facecolor(BG)
    ax.axis('off')
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    return (fig, ax)

def txt(ax, x, y, text, size=12, color=INK, **kw):
    ax.text(x, y, text, fontsize=size, color=color, va='center', **kw)

def save(fig, name):
    for ext in ('svg', 'png'):
        fig.savefig(DEST / f'{name}.{ext}', dpi=160, facecolor=BG)
    plt.close(fig)

def graph_types():
    fig, ax = canvas()
    txt(ax, 0.65, 6.88, 'Different connections, different hypotheses', 25, weight='bold')
    txt(ax, 0.65, 6.35, 'The same territories can be connected in several ways.', 13, MUTED)
    pts = [(x + 0.5 * (j % 2), j * 0.69) for j in range(3) for x in range(3)]
    for k, title in enumerate(['Physical adjacency', 'Learned connections', 'Hypergraph']):
        x0 = 0.55 + k * 4.9
        ax.add_patch(FancyBboxPatch((x0, 1.55), 4.55, 4.25, boxstyle='round,pad=0.02,rounding_size=0.18', facecolor='white', edgecolor='#e4e8df', lw=1))
        txt(ax, x0 + 0.25, 5.35, f'0{k + 1}', 12, TEAL, weight='bold')
        txt(ax, x0 + 0.25, 4.91, title, 15, weight='bold')
        p = [(x0 + 0.85 + x, 2.55 + y) for x, y in pts]
        if k == 0:
            edges = [(i, j) for i in range(9) for j in range(i + 1, 9) if math.dist(p[i], p[j]) < 1.05]
        elif k == 1:
            edges = [(0, 4), (0, 8), (1, 6), (2, 4), (2, 7), (3, 8), (4, 6), (5, 7), (6, 8)]
        else:
            edges = []
            ax.add_patch(Ellipse((x0 + 1.7, 3.43), 2.1, 1.9, angle=25, facecolor=TEAL, alpha=0.13, edgecolor=TEAL, lw=2))
            ax.add_patch(Ellipse((x0 + 2.65, 3.0), 2.2, 1.6, angle=-24, facecolor=CORAL, alpha=0.18, edgecolor=CORAL, lw=2))
        for i, j in edges:
            ax.plot([p[i][0], p[j][0]], [p[i][1], p[j][1]], color=TEAL if k == 0 else CORAL, lw=1.7, alpha=0.65)
        for i, (x, y) in enumerate(p):
            ax.scatter([x], [y], s=110, color=CORAL if i in (4, 8) else TEAL, edgecolors='white', linewidths=2, zorder=4)
        captions = ['Who is nearby?', 'Which links help prediction?', 'Which groups share a representation?']
        txt(ax, x0 + 0.25, 1.97, captions[k], 11, MUTED, linespacing=1.5)
    txt(ax, 0.65, 0.86, 'An edge specifies how information moves. Its presence alone does not establish a performance gain.', 12)
    txt(ax, 0.65, 0.4, 'CONCEPTUAL DIAGRAM · Illustrative nodes and links, not training results.', 10, MUTED)
    save(fig, 'graph_types_editorial_v1')

def hierarchy():
    fig, ax = canvas()
    txt(ax, 0.65, 6.9, 'Hexagons and areas: two scales of one graph', 24, weight='bold')
    txt(ax, 0.65, 6.34, 'Mobility retains its source resolution: OD is observed between areas.', 13, MUTED)
    left = [(2.0, 2.0), (3.0, 2.0), (4.0, 2.0), (2.5, 2.87), (3.5, 2.87)]
    right = [(10.6, 2.0), (11.6, 2.0), (12.6, 2.0), (11.1, 2.87), (12.1, 2.87)]
    for center, cells, label in [(3, left, 'Area A'), (11.6, right, 'Area B')]:
        for x, y in cells:
            ax.plot([center, x], [4.42, y], color=MUTED, alpha=0.5, lw=1.3, linestyle=(0, (3, 4)))
            ax.add_patch(RegularPolygon((x, y), 6, radius=0.53, orientation=math.pi / 6, facecolor='#e1eee7', edgecolor=TEAL, lw=1.6, zorder=3))
            ax.scatter([x], [y], s=45, c=TEAL, zorder=4)
        ax.add_patch(FancyBboxPatch((center - 1, 4.36), 2, 0.75, boxstyle='round,pad=0.04,rounding_size=.15', facecolor=TEAL, edgecolor=TEAL))
        txt(ax, center, 4.75, label, 15, 'white', ha='center', weight='bold')
    ax.add_patch(FancyArrowPatch((4.1, 4.82), (10.5, 4.82), connectionstyle='arc3,rad=-.15', arrowstyle='-|>', mutation_scale=22, color=CORAL, lw=3))
    txt(ax, 7.3, 5.5, 'OBSERVED AREA-LEVEL OD', 12, CORAL, ha='center', weight='bold')
    txt(ax, 7.3, 4.55, 'past trip history only', 11, MUTED, ha='center')
    txt(ax, 7.3, 3.4, 'Hexagon ↔ area', 14, weight='bold', ha='center')
    txt(ax, 7.3, 2.9, 'membership edge', 11, MUTED, ha='center')
    txt(ax, 7.3, 1.35, 'Forecasts on hexagons. Context exchanged through area nodes.', 13, ha='center')
    txt(ax, 0.65, 0.75, 'The path hexagon → area → area → hexagon is not a measured hexagon-to-hexagon flow.', 12)
    txt(ax, 0.65, 0.3, 'CONCEPTUAL DIAGRAM · Geometry, node count, and flow direction are illustrative.', 10, MUTED)
    save(fig, 'graph_hierarchy_editorial_v1')
if __name__ == '__main__':
    DEST.mkdir(exist_ok=True)
    graph_types()
    hierarchy()
