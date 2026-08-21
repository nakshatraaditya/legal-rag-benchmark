"""
PDF parser using pdfplumber.

Extracts:
  - Regular text page-by-page (tables excluded from prose flow)
  - Tables separately, formatted as markdown and tagged with [TABLE] markers

This prevents table cell noise (e.g. "Oracle HDFS_Avro Vertica") from polluting
prose chunks and being mistaken for tool recommendations.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

try:
    import pdfplumber
except ImportError as e:
    raise ImportError("pdfplumber required: pip install pdfplumber") from e

# Marker used to tag table content in the full text stream
_TABLE_MARKER = "[TABLE]"
_TABLE_END_MARKER = "[/TABLE]"


def _format_table(table: list[list]) -> str:
    """Convert a pdfplumber table (list of rows) to a markdown-style table string."""
    if not table:
        return ""
    rows = []
    for row in table:
        cells = [str(c).strip() if c else "" for c in row]
        rows.append(" | ".join(cells))
    if not any(r.strip() for r in rows):
        return ""
    return "\n".join(rows)


def _get_table_bboxes(page) -> list[tuple]:
    """Return bounding boxes of all tables on a page."""
    try:
        return [t.bbox for t in page.find_tables()]
    except Exception:
        return []


def _extract_page_text_no_tables(page) -> str:
    """Extract prose text from a page, cropping out table regions."""
    bboxes = _get_table_bboxes(page)
    if not bboxes:
        raw = page.extract_text(x_tolerance=3, y_tolerance=3)
        return raw.strip() if raw else ""

    # Crop the page to exclude table bounding boxes
    # We do this by extracting words that don't fall inside any table bbox
    words = page.extract_words(x_tolerance=3, y_tolerance=3)
    prose_words = []
    for w in words:
        wx0, wy0, wx1, wy1 = w["x0"], w["top"], w["x1"], w["bottom"]
        in_table = any(
            bx0 <= wx0 and wy0 >= by0 and wx1 <= bx1 and wy1 <= by1
            for bx0, by0, bx1, by1 in bboxes
        )
        if not in_table:
            prose_words.append(w["text"])
    return " ".join(prose_words).strip()


@dataclass
class PageContent:
    page_num: int
    prose: str           # non-table text
    tables: list[str]    # list of formatted table strings
    source: str


def extract_pages(pdf_path: str | Path) -> Iterator[PageContent]:
    """Yield PageContent for each page, with prose and tables separated."""
    path = Path(pdf_path)
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages, start=1):
            prose = _extract_page_text_no_tables(page)

            tables = []
            try:
                for tbl in page.extract_tables():
                    formatted = _format_table(tbl)
                    if formatted.strip():
                        tables.append(formatted)
            except Exception:
                pass

            if prose or tables:
                yield PageContent(
                    page_num=i,
                    prose=prose,
                    tables=tables,
                    source=str(path),
                )


def extract_full_text(pdf_path: str | Path) -> str:
    """
    Return the full text of a PDF.
    Tables are wrapped in [TABLE]...[/TABLE] markers so the chunker can tag them.
    """
    parts = []
    for page in extract_pages(pdf_path):
        if page.prose:
            parts.append(page.prose)
        for table in page.tables:
            parts.append(f"{_TABLE_MARKER}\n{table}\n{_TABLE_END_MARKER}")
    return "\n\n".join(parts)


def extract_with_metadata(pdf_path: str | Path) -> dict:
    """Return dict with text, page_count, and source path."""
    path = Path(pdf_path)
    pages = list(extract_pages(path))

    full_parts = []
    for p in pages:
        if p.prose:
            full_parts.append(p.prose)
        for table in p.tables:
            full_parts.append(f"{_TABLE_MARKER}\n{table}\n{_TABLE_END_MARKER}")

    return {
        "source": str(path),
        "filename": path.name,
        "page_count": len(pages),
        "pages": [{"page": p.page_num, "prose": p.prose, "tables": p.tables} for p in pages],
        "full_text": "\n\n".join(full_parts),
    }
