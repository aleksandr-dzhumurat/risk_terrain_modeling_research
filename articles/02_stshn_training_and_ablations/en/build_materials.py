"""Build English article figures from the same archived data as the Russian edition.
No training, inference, or modifications to research artifacts.
"""
import ast
import json
from pathlib import Path
import runpy
import shutil
import sys

HERE = Path(__file__).resolve().parent
ORIGINAL = HERE.parent
ROOT = HERE.parents[2]


def main():
    translations = json.loads((HERE / 'render_translations.json').read_text())
    class Localize(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, str):
                node.value = translations.get(node.value, node.value)
                node.value = node.value.replace('caption_ru', 'caption_en').replace('alt_text_ru', 'alt_text_en')
                node.value = node.value.replace('captions_ru.md', 'captions_en.md').replace('alt_text_ru.md', 'alt_text_en.md')
            return node
    sys.path.insert(0, str(ROOT))
    for name in ('build_figures.py', 'build_graph_illustrations.py', 'build_habr_export.py'):
        tree = Localize().visit(ast.parse((ORIGINAL / name).read_text()))
        text = ast.unparse(ast.fix_missing_locations(tree))
        text = text.replace('caption_ru=', 'caption_en=').replace('alt_text_ru=', 'alt_text_en=')
        text = text.replace('ROOT = HERE.parents[1]', 'ROOT = HERE.parents[2]')
        text = text.replace(".replace('.', ',')", ".replace('.', '.')")
        text = text.replace('/private/tmp/habr-article-1110522-diagrams-v2', '/private/tmp/habr-article-english-diagrams')
        # Wider English diagram rows and wrapped descriptions prevent clipping.
        text = text.replace('figsize=(9, 0.5 + 0.73 * len(rows))', 'figsize=(12, 0.5 + 0.95 * len(rows))')
        text = text.replace("ax.text(0.32, y, description,", "ax.text(0.29, y, __import__('textwrap').fill(description, 75),")
        dest = HERE / name
        dest.write_text(text + '\n')
        runpy.run_path(str(dest), run_name='__main__')
    shutil.copy2(ORIGINAL / 'figures/graph_city_hero_editorial_v1.png', HERE / 'figures/graph_city_hero_editorial_v1.png')
    for name in ('captions_en.md', 'alt_text_en.md'):
        with (HERE / name).open('a') as stream:
            stream.write('\n## Conceptual illustrations\n\n- **G01:** Illustrative urban graph on an H3-like grid. ImageGen; not a data map.\n- **G02:** Physical edges, learned connections, and overlapping hyperedges on illustrative nodes.\n- **G03:** Hexagons connect to their areas through membership edges; observed OD connects area nodes only.\n')
    # The hero has no text; it is intentionally shared unchanged.
    print('English numerical figures, conceptual illustrations, and architecture diagrams built.')


if __name__ == '__main__':
    main()
