# Article 1: English Edition

English translation of `../01_lima_boosting/article_draft.md`, including its current
calibration, temporal-split and OSM-snapshot caveats. The Russian source is unchanged.

## Contents

- `article_draft.md`: full English article, including English Mermaid diagrams.
- `captions_en.md`: figure captions and pending-asset status.
- `alt_text_en.md`: accessible figure descriptions.
- `data_checks.md`: translated source check log, with obsolete notes identified.
- `figures/`: English-labelled PNG and SVG figures; animated GIF, MP4 and poster.
- `figure_manifest.json`: generated figure provenance and source-data hashes.
- `cover_780x440.jpg`: English editorial cover, 780 x 440 pixels, below 1 MB.
- `make_figures.py` and `make_animation.py`: English-localized generators.

The cover is a generated conceptual illustration, not an empirical risk map.
The analytical figures use the same frozen project data as the Russian edition.
The figure generators only localize presentation; they do not retrain any model.

## Regenerate

Run from the repository root using its existing environment:

```sh
uv run python articles/01_lima_boosting_eng/make_figures.py
uv run python articles/01_lima_boosting_eng/make_animation.py
```

Run these sequentially because both update `figure_manifest.json`.
The animation generator requires ffmpeg for MP4 export.
F13 localization requires Node.js and the `sharp` package. The bundled Codex copy is
detected when present; elsewhere install `sharp` or set `SHARP_MODULE` to its module path.

F02 reuses the two basemap rasters extracted from the original Russian SVG and saved
as `figures/basemap_0.png` and `figures/basemap_1.png`; no new map requests or API keys
are needed. Existing map attribution is retained. Place names printed in the original
basemap tiles are retained as map content.

F09 (SHAP) and F10 (difference maps) remain pending/deferred, exactly as in the source
experiment. They are not missing translations. The two flowcharts in the article are
separate Mermaid diagrams, not F09 or F10.

This edition preserves the source article's conclusions. Translation and figure
localization do not constitute a new methodological or statistical audit.

F13 is localized directly from the original SVG because the current v2 metric files
have changed since that figure was saved. Its plotted marks and numbers are preserved;
only text labels are replaced. The manifest records the source SVG and its hash rather
than claiming that the current metric files reproduce the original chart.
