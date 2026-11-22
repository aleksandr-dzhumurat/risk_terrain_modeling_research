# /// script
# requires-python = ">=3.12"
# dependencies = ["docling", "pypdf"]
# ///
"""
PDF → Markdown with extracted figures/tables (docling).

Adapted from mindbase_layer/src/mindbase_layer/utils/pdf_to_md.py (docling path only).

For docs/paper.pdf it writes:
    docs/paper/                 figure-N.png, table-N.png (+ the raw per-dir .md)
    docs/paper.md               main file, image links point into docs/paper/

Usage (self-contained deps via PEP 723, nothing added to pyproject.toml):
    uv run tools/pdf_to_md.py docs/paper.pdf
    uv run tools/pdf_to_md.py docs/paper.pdf --start-page 5  # numbering offset for page headers
"""
from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from urllib.parse import quote

def convert(pdf_path: Path, start_page: int = 1) -> Path:
    """Convert a PDF page by page with docling, saving figures/tables as PNGs. Returns the output dir."""
    import pypdf
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption
    from docling.exceptions import ConversionError
    from docling_core.types.doc import ImageRefMode, PictureItem, TableItem

    pdf_path = Path(pdf_path).resolve()
    output_dir = pdf_path.with_suffix("")
    output_dir.mkdir(parents=True, exist_ok=True)
    num_pages = len(pypdf.PdfReader(pdf_path).pages)
    stem = pdf_path.stem

    opts = PdfPipelineOptions()
    opts.images_scale = 2.0
    opts.generate_picture_images = True
    opts.generate_table_images = True
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})

    pages: list[str] = []
    pic_counter = tbl_counter = 0
    for i in range(1, num_pages + 1):
        page_no = start_page + i - 1
        logging.info("Processing page %d (%d/%d)...", page_no, i, num_pages)
        try:
            doc = converter.convert(pdf_path, page_range=(i, i)).document
        except ConversionError as e:
            logging.warning("Skipping page %d: %s", page_no, e)
            pages.append(f"## Page {page_no}\n\n*(page could not be converted)*")
            continue

        # Save figures and tables as PNGs, in document order, to fill the <!-- image --> placeholders
        refs: list[str] = []
        for element, _level in doc.iterate_items():
            if isinstance(element, PictureItem) and element.image:
                pic_counter += 1
                name, alt = f"{stem}-figure-{pic_counter}.png", "Figure"
            elif isinstance(element, TableItem) and element.image:
                tbl_counter += 1
                name, alt = f"{stem}-table-{tbl_counter}.png", "Table"
            else:
                continue
            element.image.pil_image.save(output_dir / name, format="PNG")
            logging.info("Saved %s: %s", alt.lower(), name)
            if alt == "Figure":       # tables are already rendered as markdown tables
                refs.append(f"![{alt}]({name})")

        page_md = doc.export_to_markdown(image_mode=ImageRefMode.PLACEHOLDER)
        page_md = re.sub(r"<!-- image -->", lambda m: refs.pop(0) if refs else m.group(0), page_md)
        pages.append(f"## Page {page_no}\n\n{page_md}")

    md_path = output_dir / f"{stem}.md"
    md_path.write_text("\n\n---\n\n".join(pages), encoding="utf-8")
    logging.info("Saved %s  (figures: %d, tables: %d)", md_path, pic_counter, tbl_counter)
    return output_dir


def reformat_image_links(output_dir: Path) -> Path:
    """Copy <dir>/<stem>.md next to <dir> and prefix bare image paths with the dir name (URL-encoded,
    so names with spaces still render)."""
    md_file = output_dir / f"{output_dir.name}.md"
    content = md_file.read_text(encoding="utf-8")
    prefix = quote(output_dir.name)
    content = re.sub(
        r"!\[([^\]]*)\]\(([^/)][^)]*)\)",                      # bare filenames only
        lambda m: f"![{m.group(1)}]({prefix}/{quote(m.group(2))})",
        content,
    )
    dest = output_dir.parent / md_file.name
    dest.write_text(content, encoding="utf-8")
    logging.info("Created %s (image links: %d)", dest, content.count("!["))
    return dest


def main() -> None:
    p = argparse.ArgumentParser(description="Convert a PDF to Markdown, keeping figures as PNGs.")
    p.add_argument("pdf", type=Path)
    p.add_argument("--start-page", type=int, default=1, help="number of the first page in headers")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    if not args.pdf.is_file():
        raise SystemExit(f"Not found: {args.pdf}")
    dest = reformat_image_links(convert(args.pdf, args.start_page))
    print(f"→ {dest}")


if __name__ == "__main__":
    main()
