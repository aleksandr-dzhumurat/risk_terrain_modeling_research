"""Translate the frozen F13 SVG without recomputing any plotted results."""
from pathlib import Path
import re
import os
import subprocess
import xml.etree.ElementTree as ET

from matplotlib.textpath import TextPath
from matplotlib.path import Path as MplPath

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / '01_lima_boosting/figures/fig_F13_v2_matrix.svg'
SVG = 'http://www.w3.org/2000/svg'
LABELS = {
    '(a) точка = сид, кружок = среднее': '(a) Dot = seed; circle = mean',
    '(b) все сиды значимо хуже нуля': '(b) All seeds significantly below zero',
    '(c) качество вероятностей': '(c) Probability performance',
    '(d) стоимость: время и число деревьев': '(d) Training time and tree count',
    'Δ PAI@5% к EWM-30 (paired, 95% CI)': 'Δ PAI@5% vs. EWM-30 (paired, 95% CI)',
    'обучение, с': 'Training time, s',
}

def localize():
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    tree = ET.parse(SOURCE, parser=parser)
    root = tree.getroot()
    ET.register_namespace('', SVG)
    ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')
    for group in list(root.iter(f'{{{SVG}}}g')):
        if not group.get('id', '').startswith('text_'):
            continue
        comment = next((c for c in group if c.tag is ET.Comment), None)
        if comment is None or not re.search('[А-Яа-яЁё]', comment.text or ''):
            continue
        old = comment.text.strip()
        if old.startswith('v2-эксперименты'):
            new = 'v2 LightGBM vs. EWM-30 on the fixed test set (Sep 23–Oct 29, 2026): all paired CIs below zero'
        elif re.fullmatch(r'\d+ д\.', old):
            new = old.split()[0]
        else:
            new = LABELS[old]
        content = next(c for c in group if c.tag == f'{{{SVG}}}g')
        old_path = TextPath((0, 0), old, size=100)
        new_path = TextPath((0, 0), new, size=100)
        old_width = old_path.get_extents().width
        new_width = new_path.get_extents().width
        scale = min(1, old_width / new_width)
        offset = (old_width - new_width * scale) / 2
        commands = []
        names = {MplPath.MOVETO: 'M', MplPath.LINETO: 'L', MplPath.CURVE3: 'Q', MplPath.CURVE4: 'C'}
        for vertices, code in new_path.iter_segments(curves=True, simplify=False):
            if code == MplPath.CLOSEPOLY:
                commands.append('Z')
            else:
                commands.append(names[code] + ' ' + ' '.join(f'{v:.6f}' for v in vertices))
        for child in list(content):
            if child.tag != f'{{{SVG}}}defs':
                content.remove(child)
        ET.SubElement(content, f'{{{SVG}}}path', {
            'd': ' '.join(commands),
            'transform': f'translate({offset:.6f} 0) scale({scale:.6f})',
        })
        comment.text = ' ' + new + ' '
    out = HERE / 'figures/fig_F13_v2_matrix.svg'
    tree.write(out, encoding='utf-8', xml_declaration=True)
    sharp_module = os.environ.get('SHARP_MODULE', 'sharp')
    bundled = Path.home() / '.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules/sharp'
    if sharp_module == 'sharp' and bundled.exists():
        sharp_module = str(bundled)
    subprocess.run([
        'node', '-e',
        'const sharp=require(process.argv[1]); sharp(process.argv[2],{density:200})'
        '.resize({width:2603}).png().toFile(process.argv[3]).catch(e=>{console.error(e);process.exit(1)});',
        sharp_module, str(out), str(out.with_suffix('.png')),
    ], check=True)
    return out

if __name__ == '__main__':
    print(localize())
