# English article package

- [Article, including appendices A–E and 16 Mermaid diagrams](article_draft.md)
- [Figure captions](captions_en.md) and [alternative text](alt_text_en.md)
- [Source index](sources.md)
- [Compute audit](infrastructure_audit.md) and [other-architecture timers](architecture_times.md)
- `figures/`: English PNG/SVG/WebP numerical figures and conceptual diagrams. The text-free hero illustration is shared unchanged.
- `habr_export/`: publication Markdown and PNG architecture diagrams.

All article prose, tables, captions, alternative text, Mermaid labels, and figure labels are English. Model identifiers, dataset category names, source paths, and formulas are retained. The Russian original is preserved. Internal editorial plans/reviews and original research reports remain archival material, outside the translated publication package.

Rebuild visual materials from the repository root:

```bash
MPLCONFIGDIR=/private/tmp/crime-mpl-cache uv run python articles/02_stshn_training_and_ablations/en/build_materials.py
```

The build reads the same archived results as the Russian figures; it does not train models or modify research artifacts. Numerical charts retain their original data and uncertainty limitations.

Habr English draft (not published): https://habr.com/ru/articles/1110554/
